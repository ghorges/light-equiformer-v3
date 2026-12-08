"""Full-scale MPtrj shard-streaming trainer with interleaved multi-order equivariant feature distillation."""
from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3 import (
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
from train_kd import ModelEMA, TeacherCacheStore


def load_shard_filtered(
    shard_path: Path,
    shard_idx: int,
    mp_shards: Dict[str, List[int]],
    forbidden_mp_ids: set,
    epoch: int = 1,
    rng: Optional[np.random.RandomState] = None,
    max_atoms: int = 160,
    max_force: float = 80.0,
) -> List[Dict[str, object]]:
    import pyarrow.parquet as pq

    cols = ["mp_id", "numbers", "positions", "forces", "cell", "pbc", "energy", "stress", "num_atoms"]
    table = pq.read_table(shard_path, columns=cols)
    mp_ids = table["mp_id"].to_pylist()
    numbers = table["numbers"].to_pylist()
    positions = table["positions"].to_pylist()
    forces = table["forces"].to_pylist()
    cells = table["cell"].to_pylist()
    pbcs = table["pbc"].to_pylist()
    energies = table["energy"].to_numpy(zero_copy_only=False)
    stresses = table["stress"].to_pylist()
    natoms_arr = table["num_atoms"].to_numpy(zero_copy_only=False)

    by_mp: Dict[str, List[tuple]] = {}
    ep_shift = max(0, epoch - 1)
    for i in range(len(mp_ids)):
        n = int(natoms_arr[i])
        mid = mp_ids[i]
        if n <= 0 or n > max_atoms or mid in forbidden_mp_ids:
            continue
        sh_list = mp_shards.get(mid)
        if not sh_list:
            continue
        assigned = sh_list[(zlib.crc32(mid.encode("utf-8")) + ep_shift) % len(sh_list)]
        if assigned != shard_idx:
            continue
        pos = np.asarray(positions[i], dtype=np.float32)
        frc = np.asarray(forces[i], dtype=np.float32)
        cell = np.asarray(cells[i], dtype=np.float32).reshape(3, 3)
        stress = np.asarray(stresses[i], dtype=np.float32).reshape(3, 3)
        e_val = float(energies[i])
        if not (
            np.isfinite(e_val)
            and np.isfinite(pos).all()
            and np.isfinite(frc).all()
            and np.isfinite(cell).all()
            and np.isfinite(stress).all()
            and abs(np.linalg.det(cell)) > 1e-3
        ):
            continue
        fmax = float(np.linalg.norm(frc, axis=-1).max())
        if max_force > 0.0 and fmax > max_force:
            continue
        rec = {
            "mp_id": mid,
            "atomic_numbers": np.asarray(numbers[i], dtype=np.int64),
            "pos": pos,
            "forces": frc,
            "cell": cell,
            "pbc": np.asarray(pbcs[i], dtype=bool),
            "energy": e_val,
            "stress": stress,
            "num_atoms": n,
        }
        by_mp.setdefault(mid, []).append((fmax, rec))

    recs: List[Dict[str, object]] = []
    local_rng = rng if rng is not None else np.random.RandomState(2026 + epoch)
    for _, items in by_mp.items():
        if len(items) <= 2:
            for _, r in items:
                recs.append(r)
        else:
            items.sort(key=lambda x: x[0])
            recs.append(items[0][1])
            if epoch == 1:
                recs.append(items[-1][1])
            else:
                pick_idx = int(local_rng.randint(1, len(items)))
                recs.append(items[pick_idx][1])
    return recs


def eval_split_with_r2(
    model: LightEquiformerV3,
    records: List[Dict[str, object]],
    device: str,
    max_atoms_batch: int = 320,
    bf16: bool = True,
) -> Dict[str, float]:
    was_cg = model.use_cudagraph_eval
    model.use_cudagraph_eval = False
    model.eval()
    e_pred, e_true = [], []
    f_abs, f_sq, f_sum, f_t_sq, f_cnt = 0.0, 0.0, 0.0, 0.0, 0
    s_abs, s_sq, s_sum, s_t_sq, s_cnt = 0.0, 0.0, 0.0, 0.0, 0

    for batch_recs in iter_atom_budget_batches(records, max_atoms_per_batch=max_atoms_batch, max_graphs_per_batch=16, shuffle=False):
        b = collate_crystal_batch(batch_recs, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            pred = model(b, compute_forces=True, compute_stress=True, create_graph=False)
        nat = b["natoms"].float()
        e_pred.extend((pred["energy"].detach().float() / nat).cpu().tolist())
        e_true.extend((b["energy"].float() / nat).cpu().tolist())

        fp = pred["forces"].detach().float()
        ft = b["forces"].float()
        df = fp - ft
        f_abs += float(df.abs().sum().item())
        f_sq += float(df.square().sum().item())
        f_sum += float(ft.sum().item())
        f_t_sq += float(ft.square().sum().item())
        f_cnt += int(ft.numel())

        sp = pred["stress"].detach().float().reshape(-1, 3, 3)
        st = b["stress"].float().reshape(-1, 3, 3)
        ds = sp - st
        s_abs += float(ds.abs().sum().item())
        s_sq += float(ds.square().sum().item())
        s_sum += float(st.sum().item())
        s_t_sq += float(st.square().sum().item())
        s_cnt += int(st.numel())

    model.use_cudagraph_eval = was_cg
    ep_a = np.asarray(e_pred, dtype=np.float64)
    et_a = np.asarray(e_true, dtype=np.float64)
    e_r2 = 1.0 - float(np.sum((ep_a - et_a) ** 2)) / max(float(np.sum((et_a - np.mean(et_a)) ** 2)), 1e-12)
    f_r2 = 1.0 - f_sq / max(f_t_sq - f_cnt * ((f_sum / max(1, f_cnt)) ** 2), 1e-12)
    s_r2 = 1.0 - s_sq / max(s_t_sq - s_cnt * ((s_sum / max(1, s_cnt)) ** 2), 1e-12)
    return {
        "num_frames": len(records),
        "e_mae_meV_atom": float(np.mean(np.abs(ep_a - et_a)) * 1000.0),
        "e_rmse_meV_atom": float(math.sqrt(np.mean((ep_a - et_a) ** 2)) * 1000.0),
        "e_r2_exact": float(e_r2),
        "f_mae_meV_A": (f_abs / max(1, f_cnt)) * 1000.0,
        "f_rmse_meV_A": math.sqrt(f_sq / max(1, f_cnt)) * 1000.0,
        "f_r2_exact": float(f_r2),
        "s_mae_GPa": (s_abs / max(1, s_cnt)) * 160.21766,
        "s_rmse_GPa": math.sqrt(s_sq / max(1, s_cnt)) * 160.21766,
        "s_r2_exact": float(s_r2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream full MPtrj training shards with interleaved equivariant feature KD.")
    parser.add_argument("--mptrj-dir", type=str, default=str(default_mptrj_dir()))
    parser.add_argument("--preset", type=str, default="small_opt")
    parser.add_argument("--init-checkpoint", type=str, required=True)
    parser.add_argument("--init-resume-for-projector", type=str, default="")
    parser.add_argument("--teacher-cache-dir", type=str, required=True)
    parser.add_argument("--kd-index", type=str, default=str(REPO_ROOT / "manifests" / "mptrj_strat20k.npz"))
    parser.add_argument("--val-index", type=str, default=str(REPO_ROOT / "manifests" / "mptrj_val1k.npz"))
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--min-lr", type=float, default=2.5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--max-atoms", type=int, default=160)
    parser.add_argument("--max-atoms-batch", type=int, default=448)
    parser.add_argument("--max-graphs-batch", type=int, default=22)
    parser.add_argument("--max-train-force", type=float, default=80.0)
    parser.add_argument("--kd-replay-every", type=int, default=8)
    parser.add_argument("--w-energy", type=float, default=12.0)
    parser.add_argument("--w-force", type=float, default=38.0)
    parser.add_argument("--w-stress", type=float, default=100.0)
    parser.add_argument("--w-feat", type=float, default=0.5)
    parser.add_argument("--max-power-w", type=float, default=200.0)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    assert_gpu_power_cap(max_watts=args.max_power_w)
    mptrj_dir = Path(args.mptrj_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    power_mon = PowerTelemetryMonitor(target_max_w=args.max_power_w)

    forbidden_mp = set()
    for pat in ("val-*.parquet", "test-*.parquet"):
        for fp in sorted(glob.glob(str(mptrj_dir / pat))):
            forbidden_mp.update(pq.read_table(fp, columns=["mp_id"])["mp_id"].to_pylist())

    cache_store = TeacherCacheStore(Path(args.teacher_cache_dir), load_features=True)
    npz_kd = np.load(args.kd_index)
    sel_kd = {k: npz_kd[k] for k in npz_kd.files}
    train_files = sorted(glob.glob(str(mptrj_dir / "train-*.parquet")))
    mp_shards: Dict[str, List[int]] = {}
    for s_idx, fp_s in enumerate(train_files):
        tb_s = pq.read_table(fp_s, columns=["mp_id", "num_atoms"])
        for mid_s, na_s in zip(tb_s["mp_id"].to_pylist(), tb_s["num_atoms"].to_pylist()):
            if 0 < na_s <= args.max_atoms and mid_s not in forbidden_mp:
                lst_s = mp_shards.setdefault(mid_s, [])
                if not lst_s or lst_s[-1] != s_idx:
                    lst_s.append(s_idx)

    kd_recs = load_parquet_subset_to_memory(train_files, selected_indices=sel_kd, max_atoms=96, energy_col="energy")
    assert len(kd_recs) == cache_store.num_records
    for idx_i, r in enumerate(kd_recs):
        r["_cache_idx"] = idx_i

    npz_val = np.load(args.val_index)
    sel_val = {k: npz_val[k] for k in npz_val.files}
    val_file = mptrj_dir / "val-00000-of-00001.parquet"
    val1k_recs = load_parquet_subset_to_memory([val_file], selected_indices=sel_val, max_atoms=96, energy_col="energy")
    full_val_recs = load_parquet_subset_to_memory([val_file], max_atoms=256, energy_col="energy")

    cfg = copy.deepcopy(PRESETS[args.preset])
    model = LightEquiformerV3(cfg).to(device)
    model.set_element_refs(cache_store.info["element_refs"])
    projector = EquivariantFeatureProjector(
        student_channels=cfg.num_channels,
        teacher_channels=int(cache_store.info["num_channels"]),
        lmax=min(cfg.lmax, 2),
    ).to(device)

    init_ck = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(init_ck["model_state_dict"], strict=True)
    if args.init_resume_for_projector and Path(args.init_resume_for_projector).exists():
        res_proj = torch.load(args.init_resume_for_projector, map_location=device, weights_only=False)
        if res_proj.get("projector_state_dict") is not None:
            projector.load_state_dict(res_proj["projector_state_dict"], strict=True)

    kd_loss_fn = PhysicsInformedKDLoss(
        KDLossConfig(
            w_energy=args.w_energy,
            w_force=args.w_force,
            w_stress=args.w_stress,
            kd_output_alpha=0.5,
            w_feat=args.w_feat,
        )
    )

    decay_params, no_decay_params = [], []
    for nm, p in list(model.named_parameters()) + list(projector.named_parameters()):
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "embedding" in nm or "norm" in nm or "bias" in nm or "path_gates" in nm:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    all_params = decay_params + no_decay_params
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    est_steps_per_shard = 3200
    est_total_steps = max(1, args.epochs * len(train_files) * est_steps_per_shard)
    warmup_steps = 250
    ema = ModelEMA(model, decay=0.999)

    start_ep, start_shard, global_step = 1, 0, 0
    best_score = float("inf")
    history: List[Dict[str, object]] = []
    resume_path = out_dir / "resume_stream.pt"
    if resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        projector.load_state_dict(ck["projector_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        ema.load_state_dict(ck["ema_state_dict"])
        start_ep = int(ck["epoch"])
        start_shard = int(ck["next_shard"])
        global_step = int(ck.get("global_step", 0))
        if start_shard >= len(train_files):
            start_ep += 1
            start_shard = 0
        best_score = float(ck["best_score"])
        history = list(ck.get("history", []))
    else:
        v0 = eval_split_with_r2(model, val1k_recs, device=device, bf16=True)
        best_score = 0.025 * v0["e_mae_meV_atom"] + 0.025 * v0["f_mae_meV_A"] + 0.002 * v0["f_rmse_meV_A"] + 0.8 * v0["s_mae_GPa"]
        torch.save(
            {
                "epoch": 0,
                "shard": 0,
                "preset": args.preset,
                "model_config": cfg.to_dict(),
                "model_state_dict": model.state_dict(),
                "val1k_metrics": v0,
            },
            out_dir / "best.pt",
        )

    rng = np.random.RandomState(args.seed)
    kd_iter_list: List[List[Dict[str, object]]] = []
    kd_ptr = 0

    def _next_kd_batch() -> List[Dict[str, object]]:
        nonlocal kd_iter_list, kd_ptr
        if kd_ptr >= len(kd_iter_list):
            kd_iter_list = list(
                iter_atom_budget_batches(kd_recs, max_atoms_per_batch=240, max_graphs_per_batch=12, shuffle=True, rng=rng)
            )
            kd_ptr = 0
        b_out = kd_iter_list[kd_ptr]
        kd_ptr += 1
        return b_out

    for epoch in range(start_ep, args.epochs + 1):
        shard_rng = np.random.RandomState(args.seed + epoch * 101)
        shard_order = shard_rng.permutation(len(train_files)).tolist()

        for s_pos in range(start_shard if epoch == start_ep else 0, len(train_files)):
            raw_s_idx = int(shard_order[s_pos])
            shard_file = Path(train_files[raw_s_idx])
            t_sh = time.perf_counter()
            shard_recs = load_shard_filtered(
                shard_file,
                shard_idx=raw_s_idx,
                mp_shards=mp_shards,
                forbidden_mp_ids=forbidden_mp,
                epoch=epoch,
                rng=shard_rng,
                max_atoms=args.max_atoms,
                max_force=args.max_train_force,
            )

            model.train()
            projector.train()
            loss_sum, n_steps = 0.0, 0
            cur_lr = float(optimizer.param_groups[0]["lr"])

            for step_i, batch_recs in enumerate(
                iter_atom_budget_batches(
                    shard_recs,
                    max_atoms_per_batch=args.max_atoms_batch,
                    max_graphs_per_batch=args.max_graphs_batch,
                    shuffle=True,
                    rng=shard_rng,
                )
            ):
                if global_step < warmup_steps:
                    cur_lr = args.min_lr + (args.lr - args.min_lr) * (float(global_step + 1) / float(warmup_steps))
                else:
                    prog = min(1.0, float(global_step - warmup_steps) / float(max(1, est_total_steps - warmup_steps)))
                    cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.zero_grad(set_to_none=True)
                do_kd = args.kd_replay_every > 0 and (step_i + 1) % args.kd_replay_every == 0
                w_main = 0.75 if do_kd else 1.0

                b = collate_crystal_batch(batch_recs, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_out = model(b, compute_forces=True, compute_stress=True, create_graph=True)

                nat = b["natoms"].float().clamp_min(1.0)
                ep = s_out["energy"].float() / nat
                et = b["energy"].float() / nat
                l_e = 0.9 * F.smooth_l1_loss(ep, et, beta=0.01) + 0.1 * F.smooth_l1_loss(ep, et, beta=0.25)

                fp = s_out["forces"].float()
                ft = b["forces"].float()
                l_f = 0.88 * F.smooth_l1_loss(fp, ft, beta=0.02) + 0.12 * F.smooth_l1_loss(fp, ft, beta=1.0)

                sp = s_out["stress"].float().reshape(-1, 3, 3)
                st_gt = b["stress"].float().reshape(-1, 3, 3)
                l_s = 0.9 * F.smooth_l1_loss(sp, st_gt, beta=0.002) + 0.1 * F.smooth_l1_loss(sp, st_gt, beta=0.05)

                loss_main = w_main * (args.w_energy * l_e + args.w_force * l_f + args.w_stress * l_s)
                if not torch.isfinite(loss_main):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                step_loss_val = float(loss_main.detach().item())
                loss_main.backward()
                del s_out, b, ep, et, fp, ft, sp, st_gt, l_e, l_f, l_s, loss_main

                if do_kd:
                    kd_b_recs = _next_kd_batch()
                    kb = collate_crystal_batch(kd_b_recs, device=device)
                    t_out = cache_store.fetch_batch(kd_b_recs, device=device, feat_lmax=min(cfg.lmax, 2))
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ks_out = model(kb, compute_forces=True, compute_stress=True, create_graph=True, return_equivariant_features=True)
                    kd_losses = kd_loss_fn(student_pred=ks_out, batch=kb, teacher_pred=t_out, feature_projector=projector)
                    loss_kd = 0.25 * kd_losses["total_loss"]
                    if torch.isfinite(loss_kd):
                        step_loss_val += float(loss_kd.detach().item())
                        loss_kd.backward()
                    del ks_out, kb, t_out, kd_losses, loss_kd

                torch.nn.utils.clip_grad_norm_(all_params, max_norm=3.0)
                optimizer.step()
                ema.update(model)

                loss_sum += step_loss_val
                n_steps += 1
                global_step += 1
                if n_steps % 400 == 0:
                    power_mon.maybe_sample()

            del shard_recs
            gc.collect()
            torch.cuda.empty_cache()

            is_eval_point = ((s_pos + 1) % 2 == 0) or (s_pos + 1 == len(train_files))
            val_metrics = None
            if is_eval_point:
                backup_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                ema.apply_to(model)
                v1k = eval_split_with_r2(model, val1k_recs, device=device, bf16=True)
                score = 0.025 * v1k["e_mae_meV_atom"] + 0.025 * v1k["f_mae_meV_A"] + 0.002 * v1k["f_rmse_meV_A"] + 0.8 * v1k["s_mae_GPa"]
                is_best = score < best_score
                if is_best:
                    best_score = score
                    torch.save(
                        {
                            "epoch": epoch,
                            "shard": s_pos + 1,
                            "preset": args.preset,
                            "model_config": cfg.to_dict(),
                            "model_state_dict": model.state_dict(),
                            "val1k_metrics": v1k,
                        },
                        out_dir / "best.pt",
                    )
                full_v = eval_split_with_r2(model, full_val_recs, device=device, bf16=True) if (s_pos + 1 == len(train_files)) else None
                model.load_state_dict(backup_sd, strict=True)
                val_metrics = {"val1k": v1k, "full_val": full_v, "is_best": is_best}
                print(
                    f"[Epoch {epoch}/{args.epochs} Shard {s_pos+1}/{len(train_files)}] "
                    f"Val-1k E={v1k['e_mae_meV_atom']:.2f} meV/at | F={v1k['f_mae_meV_A']:.2f} meV/A | S={v1k['s_mae_GPa']:.3f} GPa",
                    flush=True,
                )

            history.append({
                "epoch": epoch,
                "shard": s_pos + 1,
                "lr": cur_lr,
                "shard_seconds": round(time.perf_counter() - t_sh, 1),
                "mean_loss": loss_sum / max(1, n_steps),
                "val": val_metrics,
            })
            torch.save(
                {
                    "epoch": epoch,
                    "next_shard": s_pos + 1,
                    "global_step": global_step,
                    "best_score": best_score,
                    "model_state_dict": model.state_dict(),
                    "projector_state_dict": projector.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "ema_state_dict": ema.state_dict(),
                    "history": history,
                },
                resume_path,
            )

    best_ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"], strict=True)
    final_full_val = eval_split_with_r2(model, full_val_recs, device=device, bf16=True)
    summary = {
        "preset": args.preset,
        "epochs": args.epochs,
        "best_val1k": best_ck["val1k_metrics"],
        "best_full_val": final_full_val,
        "history": history,
        "power_telemetry": power_mon.summary(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
