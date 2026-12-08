"""Active hard-material scanning, non-equilibrium rattle/strain perturbation, and teacher relabeling."""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3 import EquiformerV3Teacher, default_mptrj_dir, load_checkpoint
from light_eqv3.data import (
    collate_crystal_batch,
    iter_atom_budget_batches,
    load_parquet_subset_to_memory,
)
from light_eqv3.gpu_power_guard import PowerTelemetryMonitor, assert_gpu_power_cap


def _perturb_record(
    rec: Dict[str, object],
    sigma_pos: float,
    strain_std: float,
    rng: np.random.RandomState,
    tag: str,
    iso_bias: float = 0.0,
) -> Dict[str, object]:
    pos = np.asarray(rec["pos"], dtype=np.float64).copy()
    cell = np.asarray(rec["cell"], dtype=np.float64).copy()
    raw_s = rng.normal(iso_bias, strain_std, size=(3, 3))
    sym_s = 0.5 * (raw_s + raw_s.T)
    deform = np.eye(3) + np.clip(sym_s, -0.055, 0.055)
    cell_new = cell @ deform
    pos_new = pos @ deform
    rattle = rng.normal(0.0, sigma_pos, size=pos.shape)
    rattle -= rattle.mean(axis=0, keepdims=True)
    pos_new = pos_new + rattle
    return {
        "mp_id": f"{rec['mp_id']}_al_{tag}",
        "atomic_numbers": np.asarray(rec["atomic_numbers"], dtype=np.int64).copy(),
        "pos": pos_new.astype(np.float32),
        "cell": cell_new.astype(np.float32),
        "pbc": np.asarray(rec["pbc"], dtype=bool).copy(),
        "num_atoms": int(rec["num_atoms"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate active teacher-labeled non-equilibrium frames.")
    parser.add_argument("--mptrj-dir", type=str, default=str(default_mptrj_dir()))
    parser.add_argument("--student-ckpt", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--teacher", type=str, default="mptrj", choices=["mptrj", "oam"])
    parser.add_argument("--candidate-index", type=str, default="")
    parser.add_argument("--exclude-index", type=str, default="")
    parser.add_argument("--prev-active-pts", type=str, default="")
    parser.add_argument("--out-pt", type=str, required=True)
    parser.add_argument("--scan-limit", type=int, default=35000)
    parser.add_argument("--top-k-materials", type=int, default=2600)
    parser.add_argument("--max-label-force", type=float, default=65.0)
    parser.add_argument("--max-power-w", type=float, default=200.0)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    assert_gpu_power_cap(max_watts=args.max_power_w)
    device = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    power_mon = PowerTelemetryMonitor(target_max_w=args.max_power_w)
    rng = np.random.RandomState(args.seed)
    mptrj_dir = Path(args.mptrj_dir)

    forbidden_mp = set()
    for pat in ("val-*.parquet", "test-*.parquet"):
        for fp in sorted(glob.glob(str(mptrj_dir / pat))):
            forbidden_mp.update(pq.read_table(fp, columns=["mp_id"])["mp_id"].to_pylist())

    if args.prev_active_pts:
        for p_str in [s.strip() for s in args.prev_active_pts.split(",") if s.strip()]:
            p_prev = Path(p_str)
            if p_prev.exists():
                for rec_p in torch.load(p_prev, map_location="cpu", weights_only=False):
                    base_mid = str(rec_p["mp_id"]).split("_al_")[0]
                    forbidden_mp.add(base_mid)

    train_files = sorted(glob.glob(str(mptrj_dir / "train-*.parquet")))
    npz_excl = np.load(args.exclude_index) if (args.exclude_index and Path(args.exclude_index).exists()) else None
    sel: Dict[str, np.ndarray] = {}

    if args.candidate_index and Path(args.candidate_index).exists():
        npz_cand = np.load(args.candidate_index)
        for k in npz_cand.files:
            cand_idx = npz_cand[k]
            if npz_excl is not None and k in npz_excl.files:
                cand_idx = np.setdiff1d(cand_idx, npz_excl[k], assume_unique=True)
            sel[k] = cand_idx
    else:
        per_shard = max(500, (args.scan_limit * 2) // max(1, len(train_files)))
        for fp in train_files:
            fname = Path(fp).name
            t_meta = pq.read_table(fp, columns=["mp_id", "num_atoms"])
            mids = t_meta["mp_id"].to_pylist()
            nats = t_meta["num_atoms"].to_numpy(zero_copy_only=False)
            excl_set = set(npz_excl[fname].tolist()) if (npz_excl is not None and fname in npz_excl.files) else set()
            valid = [i for i in range(len(mids)) if (0 < nats[i] <= 80 and i not in excl_set and mids[i] not in forbidden_mp)]
            if valid:
                chosen = rng.choice(valid, size=min(per_shard, len(valid)), replace=False)
                sel[fname] = np.sort(chosen).astype(np.int64)

    cands = load_parquet_subset_to_memory(train_files, selected_indices=sel, max_atoms=80, energy_col="energy", limit=args.scan_limit)
    for i, c in enumerate(cands):
        c["_cand_idx"] = i

    student = load_checkpoint(args.student_ckpt, device=device)
    student.use_cudagraph_eval = False

    scored = []
    t0 = time.perf_counter()
    for batch_recs in iter_atom_budget_batches(cands, max_atoms_per_batch=384, max_graphs_per_batch=18, shuffle=False):
        b = collate_crystal_batch(batch_recs, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = student(b, compute_forces=True, compute_stress=True, create_graph=False)
        df_vec = pred["forces"].detach().float() - b["forces"].float()
        f_err_atom = torch.linalg.vector_norm(df_vec, dim=-1).cpu().numpy()
        e_err_pa = ((pred["energy"].detach().float() - b["energy"].float()).abs() / b["natoms"].float()).cpu().numpy()
        s_err_all = (pred["stress"].detach().float().reshape(-1, 3, 3) - b["stress"].float().reshape(-1, 3, 3)).abs().mean(dim=(1, 2)).cpu().numpy()
        atom_off = 0
        for g_i, rec in enumerate(batch_recs):
            n_at = int(rec["num_atoms"])
            sub_f = f_err_atom[atom_off : atom_off + n_at]
            f_mae = float(sub_f.mean())
            f_max = float(sub_f.max())
            s_mae = float(s_err_all[g_i])
            e_pa = float(e_err_pa[g_i])
            score = 0.45 * f_mae + 0.30 * min(f_max, 25.0) + 0.50 * s_mae + 2.0 * e_pa
            scored.append((score, int(rec["_cand_idx"]), f_mae, s_mae))
            atom_off += n_at
        power_mon.maybe_sample()

    del student
    torch.cuda.empty_cache()

    scored.sort(key=lambda x: x[0], reverse=True)
    picked = []
    seen_mp = set()
    for sc, idx, f_mae, s_mae in scored:
        rec = cands[idx]
        if rec["mp_id"] in seen_mp:
            continue
        seen_mp.add(rec["mp_id"])
        picked.append((rec, sc, f_mae, s_mae))
        if len(picked) >= args.top_k_materials:
            break

    variants: List[Dict[str, object]] = []
    for rec, _, _, _ in picked:
        variants.append({
            "mp_id": f"{rec['mp_id']}_al_orig",
            "atomic_numbers": np.asarray(rec["atomic_numbers"], dtype=np.int64).copy(),
            "pos": np.asarray(rec["pos"], dtype=np.float32).copy(),
            "cell": np.asarray(rec["cell"], dtype=np.float32).copy(),
            "pbc": np.asarray(rec["pbc"], dtype=bool).copy(),
            "num_atoms": int(rec["num_atoms"]),
        })
        variants.append(_perturb_record(rec, sigma_pos=0.06, strain_std=0.015, rng=rng, tag="mild"))
        variants.append(_perturb_record(rec, sigma_pos=0.15, strain_std=0.032, rng=rng, tag="repulsive", iso_bias=-0.018))

    teacher = EquiformerV3Teacher(
        checkpoint_path=(args.teacher_ckpt or None),
        teacher_name=args.teacher,
        use_ema=True,
        device=device,
    )
    labeled: List[Dict[str, object]] = []
    for batch_recs in iter_atom_budget_batches(variants, max_atoms_per_batch=96, max_graphs_per_batch=10, shuffle=False):
        b = collate_crystal_batch(batch_recs, device=device)
        tp = teacher(b, compute_forces=True, compute_stress=True, use_amp_fp16=True)
        e_arr = tp["energy"].detach().float().cpu().numpy()
        f_arr = tp["forces"].detach().float().cpu().numpy()
        s_arr = tp["stress"].detach().float().cpu().numpy().reshape(-1, 3, 3)

        atom_off = 0
        for g_i, v in enumerate(batch_recs):
            n_at = int(v["num_atoms"])
            e_t = float(e_arr[g_i])
            f_t = f_arr[atom_off : atom_off + n_at].astype(np.float32)
            s_t = s_arr[g_i].astype(np.float32)
            atom_off += n_at
            if not (np.isfinite(e_t) and np.isfinite(f_t).all() and np.isfinite(s_t).all()):
                continue
            if float(np.linalg.norm(f_t, axis=-1).max()) > args.max_label_force:
                continue
            v["energy"] = e_t
            v["forces"] = f_t
            v["stress"] = s_t
            labeled.append(v)
        power_mon.maybe_sample()

    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(labeled, out_pt)
    meta = {
        "teacher": args.teacher,
        "scanned_candidates": len(cands),
        "picked_materials": len(picked),
        "labeled_frames": len(labeled),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "power_telemetry": power_mon.summary(),
    }
    out_pt.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[ActiveAL] Saved {len(labeled)} teacher-labeled frames to {out_pt}")


if __name__ == "__main__":
    main()
