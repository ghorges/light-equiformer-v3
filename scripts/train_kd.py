"""Training and multi-order equivariant knowledge distillation driver for LightEquiformerV3."""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3 import (
    EquiformerV3Teacher,
    EquivariantFeatureProjector,
    KDLossConfig,
    LightEquiformerV3,
    PRESETS,
    PhysicsInformedKDLoss,
    default_mptrj_dir,
)
from light_eqv3.data import (
    collate_crystal_batch,
    iter_atom_budget_batches,
    load_parquet_subset_to_memory,
)
from light_eqv3.gpu_power_guard import PowerTelemetryMonitor, assert_gpu_power_cap


class ModelEMA:
    """Exponential moving average of floating-point model weights with step warmup."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        sd = model.state_dict()
        for k, s in self.shadow.items():
            s.mul_(d).add_(sd[k].detach(), alpha=1.0 - d)

    def apply_to(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        model.load_state_dict(self.shadow, strict=False)
        return backup

    def state_dict(self) -> Dict[str, object]:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state.get("num_updates", 0))
        for k, v in state["shadow"].items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=self.shadow[k].dtype))


def atomic_save(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class TeacherCacheStore:
    """Loader for pre-cached teacher E/F/S and l = 0, 1, 2 equivariant features."""

    def __init__(self, cache_dir: Path, load_features: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.info = torch.load(self.cache_dir / "teacher_info.pt", map_location="cpu", weights_only=False)
        self.meta = json.loads((self.cache_dir / "manifest_meta.json").read_text(encoding="utf-8"))
        self.chunk_paths = sorted(self.cache_dir.glob("chunk_*.pt"))
        if not self.chunk_paths:
            raise FileNotFoundError(f"No chunk_*.pt files found in {self.cache_dir}")

        self.load_features = bool(load_features) and bool(self.meta.get("save_features", False))
        e_list, s_list, f_list, feat_list = [], [], [], []
        self.atom_starts: List[int] = []
        self.atom_ends: List[int] = []
        self.mp_ids: List[str] = []
        atom_cursor = 0
        for cp in self.chunk_paths:
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            e_list.append(ck["t_energy"].float())
            s_list.append(ck["t_stress"].float())
            f_list.append(ck["t_forces_fp16"])
            if self.load_features and "t_feat_fp16" in ck:
                feat_list.append(ck["t_feat_fp16"])
            ptr = ck["atom_ptr"].numpy()
            for j in range(len(ptr) - 1):
                self.atom_starts.append(atom_cursor + int(ptr[j]))
                self.atom_ends.append(atom_cursor + int(ptr[j + 1]))
            atom_cursor += int(ptr[-1])
            self.mp_ids.extend(ck["mp_ids"])

        self.t_energy = torch.cat(e_list, dim=0)
        self.t_stress = torch.cat(s_list, dim=0)
        self.t_forces_fp16 = torch.cat(f_list, dim=0)
        self.t_feat_fp16 = torch.cat(feat_list, dim=0) if (self.load_features and feat_list) else None
        self.num_records = len(self.mp_ids)

    def fetch_batch(
        self,
        batch_recs: List[Dict[str, object]],
        device: str,
        feat_lmax: int = 2,
    ) -> Dict[str, torch.Tensor]:
        e_list, s_list, f_list, feat_list = [], [], [], []
        feat_atom_mask_list = []
        has_any_feat = self.t_feat_fp16 is not None
        n_comp = (feat_lmax + 1) ** 2
        t_ch = int(self.t_feat_fp16.shape[-1]) if has_any_feat else 128

        for r in batch_recs:
            c_idx = r.get("_cache_idx")
            n_at = int(r["num_atoms"])
            if c_idx is not None:
                e_list.append(self.t_energy[c_idx].unsqueeze(0))
                s_list.append(self.t_stress[c_idx].unsqueeze(0))
                a0, a1 = self.atom_starts[c_idx], self.atom_ends[c_idx]
                f_list.append(self.t_forces_fp16[a0:a1].float())
                if has_any_feat:
                    feat_list.append(self.t_feat_fp16[a0:a1, :n_comp, :].float())
                    feat_atom_mask_list.append(torch.ones(n_at, dtype=torch.bool))
            else:
                e_list.append(torch.tensor([float(r["energy"])], dtype=torch.float32))
                s_list.append(torch.as_tensor(r["stress"], dtype=torch.float32).view(1, 3, 3))
                f_list.append(torch.as_tensor(r["forces"], dtype=torch.float32))
                if has_any_feat:
                    feat_list.append(torch.zeros((n_at, n_comp, t_ch), dtype=torch.float32))
                    feat_atom_mask_list.append(torch.zeros(n_at, dtype=torch.bool))

        out: Dict[str, torch.Tensor] = {
            "energy": torch.cat(e_list, dim=0).to(device, non_blocking=True),
            "forces": torch.cat(f_list, dim=0).to(device, non_blocking=True),
            "stress": torch.cat(s_list, dim=0).to(device, non_blocking=True),
        }
        if has_any_feat and feat_list:
            fmask = torch.cat(feat_atom_mask_list, dim=0)
            if bool(fmask.any()):
                out["equivariant_features"] = torch.cat(feat_list, dim=0).to(device, non_blocking=True)
                out["feat_atom_mask"] = fmask.to(device, non_blocking=True)
        return out


def evaluate_model(
    model: LightEquiformerV3,
    records: List[Dict[str, object]],
    device: str,
    max_atoms_per_batch: int = 256,
) -> Dict[str, float]:
    was_cg = model.use_cudagraph_eval
    model.use_cudagraph_eval = False
    model.eval()
    e_pred, e_true = [], []
    f_abs_sum, f_sq_sum, f_t_sum, f_t_sq, f_count = 0.0, 0.0, 0.0, 0.0, 0
    s_abs_sum, s_sq_sum, s_t_sum, s_t_sq, s_count = 0.0, 0.0, 0.0, 0.0, 0

    for batch_recs in iter_atom_budget_batches(records, max_atoms_per_batch=max_atoms_per_batch, max_graphs_per_batch=16, shuffle=False):
        b = collate_crystal_batch(batch_recs, device=device)
        pred = model(b, compute_forces=True, compute_stress=True, create_graph=False)
        nat = b["natoms"].float()
        e_pred.extend((pred["energy"].detach().float() / nat).cpu().tolist())
        e_true.extend((b["energy"].float() / nat).cpu().tolist())

        fp = pred["forces"].detach().float()
        ft = b["forces"].float()
        df = fp - ft
        f_abs_sum += float(df.abs().sum().item())
        f_sq_sum += float(df.square().sum().item())
        f_t_sum += float(ft.sum().item())
        f_t_sq += float(ft.square().sum().item())
        f_count += int(df.numel())

        sp = pred["stress"].detach().float().reshape(-1, 3, 3)
        st = b["stress"].float().reshape(-1, 3, 3)
        ds = sp - st
        s_abs_sum += float(ds.abs().sum().item())
        s_sq_sum += float(ds.square().sum().item())
        s_t_sum += float(st.sum().item())
        s_t_sq += float(st.square().sum().item())
        s_count += int(ds.numel())

    model.use_cudagraph_eval = was_cg
    ep_a = np.asarray(e_pred, dtype=np.float64)
    et_a = np.asarray(e_true, dtype=np.float64)
    de_a = ep_a - et_a
    e_r2 = 1.0 - float(np.sum(de_a ** 2)) / max(float(np.sum((et_a - np.mean(et_a)) ** 2)), 1e-12)
    f_r2 = 1.0 - f_sq_sum / max(f_t_sq - f_count * ((f_t_sum / max(1, f_count)) ** 2), 1e-12)
    s_r2 = 1.0 - s_sq_sum / max(s_t_sq - s_count * ((s_t_sum / max(1, s_count)) ** 2), 1e-12)

    return {
        "num_frames": len(records),
        "e_mae_meV_atom": float(np.mean(np.abs(de_a)) * 1000.0),
        "e_rmse_meV_atom": float(math.sqrt(np.mean(de_a ** 2)) * 1000.0),
        "e_r2_exact": float(e_r2),
        "f_mae_meV_A": (f_abs_sum / max(1, f_count)) * 1000.0,
        "f_rmse_meV_A": math.sqrt(f_sq_sum / max(1, f_count)) * 1000.0,
        "f_r2_exact": float(f_r2),
        "s_mae_GPa": (s_abs_sum / max(1, s_count)) * 160.21766,
        "s_rmse_GPa": math.sqrt(s_sq_sum / max(1, s_count)) * 160.21766,
        "s_r2_exact": float(s_r2),
    }


def compute_directional_curvature_loss(
    student: LightEquiformerV3,
    teacher: EquiformerV3Teacher,
    batch: Dict[str, torch.Tensor],
    eps: float = 0.01,
    use_bf16: bool = False,
) -> torch.Tensor:
    pos = batch["pos"].detach()
    batch_idx = batch["batch"]
    n_graphs = int(batch["natoms"].shape[0])
    v = torch.randn_like(pos)
    mean_v = torch.zeros((n_graphs, 3), device=pos.device, dtype=pos.dtype)
    mean_v.index_add_(0, batch_idx, v)
    mean_v = mean_v / batch["natoms"].to(dtype=pos.dtype).unsqueeze(-1)
    v = v - mean_v[batch_idx]
    norm_sq = torch.zeros(n_graphs, device=pos.device, dtype=pos.dtype)
    norm_sq.index_add_(0, batch_idx, v.square().sum(dim=-1))
    v = v / torch.sqrt(norm_sq.clamp_min(1e-12))[batch_idx].unsqueeze(-1)

    b_plus = {**batch, "pos": pos + eps * v}
    b_minus = {**batch, "pos": pos - eps * v}
    with torch.no_grad():
        tf_p = teacher(b_plus, compute_forces=True, compute_stress=False, use_amp_fp16=True)["forces"]
        tf_m = teacher(b_minus, compute_forces=True, compute_stress=False, use_amp_fp16=True)["forces"]
        t_curv = (tf_p - tf_m) / (2.0 * eps)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        sf_p = student(b_plus, compute_forces=True, compute_stress=False, create_graph=True)["forces"]
        sf_m = student(b_minus, compute_forces=True, compute_stress=False, create_graph=True)["forces"]
    s_curv = (sf_p - sf_m) / (2.0 * eps)
    denom = t_curv.square().mean().clamp_min(1e-2)
    return (s_curv - t_curv).square().mean() / denom


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightEquiformerV3 with multi-order knowledge distillation.")
    parser.add_argument("--mptrj-dir", type=str, default=str(default_mptrj_dir()))
    parser.add_argument("--preset", type=str, default="small", choices=list(PRESETS.keys()))
    parser.add_argument("--mode", type=str, default="kd_full", choices=["scratch", "kd_output", "kd_full"])
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--teacher", type=str, default="mptrj", choices=["mptrj", "oam"])
    parser.add_argument("--teacher-cache-dir", type=str, default="")
    parser.add_argument("--train-index", type=str, default=str(REPO_ROOT / "manifests" / "mptrj_strat20k.npz"))
    parser.add_argument("--val-index", type=str, default=str(REPO_ROOT / "manifests" / "mptrj_val1k.npz"))
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--max-atoms-batch", type=int, default=384)
    parser.add_argument("--max-graphs-batch", type=int, default=18)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--w-energy", type=float, default=10.0)
    parser.add_argument("--w-force", type=float, default=30.0)
    parser.add_argument("--w-stress", type=float, default=100.0)
    parser.add_argument("--kd-alpha", type=float, default=0.5)
    parser.add_argument("--w-feat", type=float, default=0.5)
    parser.add_argument("--w-curvature", type=float, default=0.0)
    parser.add_argument("--curvature-every", type=int, default=24)
    parser.add_argument("--w-path-l1", type=float, default=0.05)
    parser.add_argument("--prune-threshold", type=float, default=0.25)
    parser.add_argument("--max-train-force", type=float, default=20.0)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--max-power-w", type=float, default=200.0)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--init-checkpoint", type=str, default="")
    parser.add_argument("--init-resume-projector", type=str, default="")
    parser.add_argument("--extra-active-pt", type=str, default="")
    parser.add_argument("--broad-replay-count", type=int, default=0)
    parser.add_argument("--eval-full-val", action="store_true", default=False)
    parser.add_argument("--huber-tail-weight", type=float, default=0.0)
    args = parser.parse_args()

    st = assert_gpu_power_cap(max_watts=args.max_power_w)
    device = "cuda:0"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    mptrj_dir = Path(args.mptrj_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    power_mon = PowerTelemetryMonitor(target_max_w=args.max_power_w)

    npz_tr = np.load(args.train_index)
    sel_tr = {k: npz_tr[k] for k in npz_tr.files}
    train_files = sorted(glob.glob(str(mptrj_dir / "train-*.parquet")))
    train_recs = load_parquet_subset_to_memory(train_files, selected_indices=sel_tr, max_atoms=96, energy_col="energy")

    cache_store: Optional[TeacherCacheStore] = None
    if args.mode in ("kd_output", "kd_full") and args.teacher_cache_dir:
        cache_store = TeacherCacheStore(Path(args.teacher_cache_dir), load_features=(args.mode == "kd_full" and args.w_feat > 0.0))
        assert cache_store.num_records == len(train_recs)
        for i, r in enumerate(train_recs):
            assert r["mp_id"] == cache_store.mp_ids[i]
            r["_cache_idx"] = i

    if args.extra_active_pt:
        for p_str in [s.strip() for s in args.extra_active_pt.split(",") if s.strip()]:
            p_act = Path(p_str)
            if p_act.exists():
                extra_recs = torch.load(p_act, map_location="cpu", weights_only=False)
                for r in extra_recs:
                    r["_cache_idx"] = None
                train_recs.extend(extra_recs)

    if args.broad_replay_count > 0:
        import pyarrow.parquet as pq

        forb_mp = set()
        for pat_v in ("val-*.parquet", "test-*.parquet"):
            for fp_v in sorted(glob.glob(str(mptrj_dir / pat_v))):
                forb_mp.update(pq.read_table(fp_v, columns=["mp_id"])["mp_id"].to_pylist())
        rng_br = np.random.RandomState(args.seed + 77)
        per_sh = max(200, (args.broad_replay_count + len(train_files)) // max(1, len(train_files)))
        sel_br: Dict[str, np.ndarray] = {}
        for fp_t in train_files:
            fn_t = Path(fp_t).name
            tb_m = pq.read_table(fp_t, columns=["mp_id", "num_atoms"])
            mids_t = tb_m["mp_id"].to_pylist()
            nats_t = tb_m["num_atoms"].to_numpy(zero_copy_only=False)
            excl_s = set(sel_tr[fn_t].tolist()) if fn_t in sel_tr else set()
            valid_t = [idx_t for idx_t in range(len(mids_t)) if (0 < nats_t[idx_t] <= 112 and idx_t not in excl_s and mids_t[idx_t] not in forb_mp)]
            if valid_t:
                ch_t = rng_br.choice(valid_t, size=min(per_sh, len(valid_t)), replace=False)
                sel_br[fn_t] = np.sort(ch_t).astype(np.int64)
        broad_recs = load_parquet_subset_to_memory(train_files, selected_indices=sel_br, max_atoms=112, energy_col="energy", limit=args.broad_replay_count)
        for rb in broad_recs:
            rb["_cache_idx"] = None
        train_recs.extend(broad_recs)

    if args.max_train_force > 0.0:
        train_recs = [r for r in train_recs if float(np.linalg.norm(r["forces"], axis=-1).max()) <= args.max_train_force]

    npz_val = np.load(args.val_index)
    sel_val = {k: npz_val[k] for k in npz_val.files}
    val_file = mptrj_dir / "val-00000-of-00001.parquet"
    val_recs = load_parquet_subset_to_memory([val_file], selected_indices=sel_val, max_atoms=96, energy_col="energy")

    cfg = copy.deepcopy(PRESETS[args.preset])
    model = LightEquiformerV3(cfg).to(device)

    teacher: Optional[EquiformerV3Teacher] = None
    need_live_teacher = (args.mode in ("kd_output", "kd_full") and cache_store is None) or (
        args.mode == "kd_full" and args.w_curvature > 0.0
    )
    if need_live_teacher:
        teacher = EquiformerV3Teacher(
            checkpoint_path=(args.teacher_ckpt or None),
            teacher_name=args.teacher,
            use_ema=True,
            device=device,
        )

    if cache_store is not None:
        model.set_element_refs(cache_store.info["element_refs"])
        teacher_channels = int(cache_store.info["num_channels"])
    elif teacher is not None:
        model.set_element_refs(teacher.element_refs)
        teacher_channels = int(teacher.num_channels)
    else:
        teacher_channels = 128
        refs_json = REPO_ROOT / "manifests" / "element_energy_references.json"
        if refs_json.exists():
            refs_data = json.loads(refs_json.read_text(encoding="utf-8"))
            model.set_element_refs(torch.tensor(refs_data["energy_eV"], dtype=torch.float32))

    projector: Optional[EquivariantFeatureProjector] = None
    if args.mode == "kd_full" and args.w_feat > 0.0 and (
        (cache_store is not None and cache_store.t_feat_fp16 is not None) or teacher is not None
    ):
        projector = EquivariantFeatureProjector(
            student_channels=cfg.num_channels,
            teacher_channels=teacher_channels,
            lmax=min(cfg.lmax, 2),
        ).to(device)

    if args.init_checkpoint and Path(args.init_checkpoint).exists():
        init_ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
    if projector is not None and args.init_resume_projector and Path(args.init_resume_projector).exists():
        proj_ckpt = torch.load(args.init_resume_projector, map_location=device, weights_only=False)
        if proj_ckpt.get("projector_state_dict") is not None:
            projector.load_state_dict(proj_ckpt["projector_state_dict"], strict=True)

    loss_cfg = KDLossConfig(
        w_energy=args.w_energy,
        w_force=args.w_force,
        w_stress=args.w_stress,
        huber_tail_weight=args.huber_tail_weight,
        kd_output_alpha=(args.kd_alpha if args.mode in ("kd_output", "kd_full") else 0.0),
        w_feat=(args.w_feat if (args.mode == "kd_full" and projector is not None) else 0.0),
        w_curvature=(args.w_curvature if (args.mode == "kd_full" and teacher is not None) else 0.0),
        w_path_l1=(args.w_path_l1 if cfg.use_path_gates else 0.0),
    )
    loss_fn = PhysicsInformedKDLoss(loss_cfg)

    decay_params, no_decay_params = [], []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "embedding" in nm or "norm" in nm or "bias" in nm or "path_gates" in nm:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    if projector is not None:
        for nm, p in projector.named_parameters():
            if p.requires_grad:
                (no_decay_params if (p.ndim <= 1 or "bias" in nm) else decay_params).append(p)
    params = decay_params + no_decay_params
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    def _lr_lambda(ep_idx: int) -> float:
        if args.warmup_epochs > 0 and ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / float(args.warmup_epochs + 1)
        prog = float(ep_idx - args.warmup_epochs) / max(1.0, float(args.epochs - args.warmup_epochs))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    ema = ModelEMA(model, decay=0.995)

    start_epoch = 1
    best_score = float("inf")
    history: List[Dict[str, object]] = []
    resume_path = out_dir / "resume.pt"
    if resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        if projector is not None and ck.get("projector_state_dict") is not None:
            projector.load_state_dict(ck["projector_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        ema.load_state_dict(ck["ema_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_score = float(ck["best_score"])
        history = list(ck.get("history", []))

    rng = np.random.RandomState(args.seed)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        if projector is not None:
            projector.train()

        ep_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        running = {"total": 0.0, "e": 0.0, "f": 0.0, "s": 0.0, "feat": 0.0}
        micro_step = 0

        for batch_recs in iter_atom_budget_batches(
            train_recs,
            max_atoms_per_batch=args.max_atoms_batch,
            max_graphs_per_batch=args.max_graphs_batch,
            shuffle=True,
            rng=rng,
        ):
            b = collate_crystal_batch(batch_recs, device=device)

            t_pred = None
            if cache_store is not None:
                t_pred = cache_store.fetch_batch(batch_recs, device=device, feat_lmax=(projector.lmax if projector is not None else 2))
            elif teacher is not None and args.mode in ("kd_output", "kd_full"):
                t_pred = teacher(
                    b,
                    compute_forces=True,
                    compute_stress=True,
                    return_equivariant_features=(projector is not None),
                    feature_lmax=(projector.lmax if projector is not None else 2),
                    use_amp_fp16=True,
                )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                s_pred = model(
                    b,
                    compute_forces=True,
                    compute_stress=True,
                    create_graph=True,
                    return_equivariant_features=(projector is not None),
                )

            curv_loss = None
            if teacher is not None and loss_cfg.w_curvature > 0.0 and (micro_step % max(1, args.curvature_every) == 0):
                b_curv = collate_crystal_batch(batch_recs[:1], device=device)
                curv_loss = compute_directional_curvature_loss(model, teacher, b_curv, eps=loss_cfg.curvature_eps, use_bf16=args.bf16)

            path_l1 = model.path_l1_penalty() if loss_cfg.w_path_l1 > 0.0 else None
            with torch.amp.autocast("cuda", enabled=False):
                losses = loss_fn(
                    student_pred=s_pred,
                    batch=b,
                    teacher_pred=t_pred,
                    feature_projector=(projector if (t_pred is not None and "equivariant_features" in t_pred) else None),
                    path_l1=path_l1,
                    curvature_loss=curv_loss,
                )

            loss_scaled = losses["total_loss"] / float(args.grad_accum)
            if not torch.isfinite(loss_scaled):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss_scaled.backward()
            micro_step += 1

            running["total"] += float(losses["total_loss"].detach().item())
            running["e"] += float(losses["loss_energy"].detach().item())
            running["f"] += float(losses["loss_force"].detach().item())
            running["s"] += float(losses["loss_stress"].detach().item())
            if "loss_feat" in losses:
                running["feat"] += float(losses["loss_feat"].detach().item())

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=50.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                power_mon.maybe_sample()

        if micro_step % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(params, max_norm=50.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)

        scheduler.step()
        train_s = time.perf_counter() - ep_t0

        backup = ema.apply_to(model)
        val_metrics = evaluate_model(model, val_recs, device=device)
        rmse_term = (0.002 * val_metrics["f_rmse_meV_A"]) if args.huber_tail_weight > 0.0 else 0.0
        score = val_metrics["e_mae_meV_atom"] / 20.0 + val_metrics["f_mae_meV_A"] / 50.0 + val_metrics["s_mae_GPa"] / 0.5 + rmse_term
        is_best = score < best_score
        if is_best:
            best_score = score
            atomic_save(
                out_dir / "best.pt",
                {
                    "epoch": epoch,
                    "model_config": cfg.to_dict(),
                    "model_state_dict": copy.deepcopy(model.state_dict()),
                    "val_metrics": val_metrics,
                    "score": score,
                },
            )
        model.load_state_dict(backup, strict=False)

        denom = max(1, micro_step)
        ep_row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_seconds": round(train_s, 1),
            "train_loss": running["total"] / denom,
            "val": val_metrics,
            "score": score,
            "is_best": is_best,
        }
        history.append(ep_row)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({train_s:5.1f}s) | "
            f"Val E={val_metrics['e_mae_meV_atom']:5.1f} meV/at, "
            f"F={val_metrics['f_mae_meV_A']:5.1f} meV/A, S={val_metrics['s_mae_GPa']:.3f} GPa",
            flush=True,
        )
        atomic_save(
            resume_path,
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "projector_state_dict": (projector.state_dict() if projector is not None else None),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "best_score": best_score,
                "history": history,
            },
        )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    summary = {
        "preset": args.preset,
        "mode": args.mode,
        "gpu": (st.name if st is not None else None),
        "best_score": best_score,
        "best_epoch": next((h["epoch"] for h in reversed(history) if h["is_best"]), None),
        "best_val": next((h["val"] for h in reversed(history) if h["is_best"]), None),
        "power_telemetry": power_mon.summary(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
