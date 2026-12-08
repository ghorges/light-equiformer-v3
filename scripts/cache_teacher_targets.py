"""Pre-cache frozen EquiformerV3 teacher outputs (E, F, S) and multi-order equivariant features (l = 0, 1, 2)."""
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

from light_eqv3 import EquiformerV3Teacher, default_mptrj_dir
from light_eqv3.data import (
    collate_crystal_batch,
    iter_atom_budget_batches,
    load_parquet_subset_to_memory,
)
from light_eqv3.gpu_power_guard import PowerTelemetryMonitor, assert_gpu_power_cap


def build_sub_index(src_npz: Path, dst_npz: Path, target_n: int, seed: int = 20261128) -> Path:
    """Create a deterministic stratified sub-index from an existing split npz."""
    if dst_npz.exists():
        return dst_npz
    npz = np.load(src_npz)
    pairs = []
    for k in sorted(npz.files):
        for r in npz[k].tolist():
            pairs.append((k, int(r)))
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(pairs))[: min(target_n, len(pairs))]
    by_file: Dict[str, List[int]] = {}
    for idx in order:
        k, r = pairs[int(idx)]
        by_file.setdefault(k, []).append(r)
    out = {k: np.array(sorted(v), dtype=np.int64) for k, v in sorted(by_file.items())}
    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst_npz, **out)
    return dst_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache EquiformerV3 teacher E/F/S and l=0,1,2 features.")
    parser.add_argument("--mptrj-dir", type=str, default=str(default_mptrj_dir()))
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--teacher", type=str, default="mptrj", choices=["mptrj", "oam"])
    parser.add_argument("--index-npz", type=str, default=str(REPO_ROOT / "manifests" / "mptrj_strat20k.npz"))
    parser.add_argument("--create-sub-from", type=str, default="")
    parser.add_argument("--sub-n", type=int, default=20000)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--max-atoms-batch", type=int, default=160)
    parser.add_argument("--max-graphs-batch", type=int, default=12)
    parser.add_argument("--save-features", action="store_true", default=True)
    parser.add_argument("--no-features", action="store_true", default=False)
    parser.add_argument("--feature-lmax", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=2500)
    parser.add_argument("--max-power-w", type=float, default=200.0)
    args = parser.parse_args()

    save_feats = bool(args.save_features) and not bool(args.no_features)
    assert_gpu_power_cap(max_watts=args.max_power_w)

    idx_path = Path(args.index_npz)
    if args.create_sub_from and not idx_path.exists():
        build_sub_index(Path(args.create_sub_from), idx_path, target_n=args.sub_n)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    power_mon = PowerTelemetryMonitor(target_max_w=args.max_power_w)

    npz = np.load(idx_path)
    sel = {k: npz[k] for k in npz.files}
    train_files = sorted(glob.glob(str(Path(args.mptrj_dir) / "train-*.parquet")))
    records = load_parquet_subset_to_memory(train_files, selected_indices=sel, max_atoms=96, energy_col="energy")
    n_total = len(records)

    (out_dir / "manifest_meta.json").write_text(
        json.dumps(
            {
                "index_name": idx_path.name,
                "teacher": args.teacher,
                "num_records": n_total,
                "save_features": save_feats,
                "feature_lmax": args.feature_lmax,
                "chunk_size": args.chunk_size,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    teacher = EquiformerV3Teacher(
        checkpoint_path=(args.teacher_ckpt or None),
        teacher_name=args.teacher,
        use_ema=True,
        device=device,
    )
    torch.save(
        {
            "teacher": args.teacher,
            "num_channels": teacher.num_channels,
            "element_refs": teacher.element_refs.detach().cpu(),
            "energy_rmsd": teacher.energy_rmsd,
            "ema_applied": teacher.ema_applied,
        },
        out_dir / "teacher_info.pt",
    )

    n_chunks = (n_total + args.chunk_size - 1) // args.chunk_size
    all_e_err, all_f_err, all_s_err = [], [], []
    t_start = time.perf_counter()
    processed_total = 0

    for c_idx in range(n_chunks):
        chunk_path = out_dir / f"chunk_{c_idx:04d}.pt"
        start = c_idx * args.chunk_size
        end = min(n_total, start + args.chunk_size)
        if chunk_path.exists():
            processed_total += end - start
            continue

        chunk_recs = records[start:end]
        indexed_recs = [{**r, "_local_idx": j} for j, r in enumerate(chunk_recs)]
        chunk_n = len(chunk_recs)

        t_energies = np.zeros(chunk_n, dtype=np.float32)
        t_stresses = np.zeros((chunk_n, 3, 3), dtype=np.float32)
        t_forces_list: List[torch.Tensor | None] = [None] * chunk_n
        t_feats_list: List[torch.Tensor | None] = [None] * chunk_n

        for batch_recs in iter_atom_budget_batches(
            indexed_recs,
            max_atoms_per_batch=args.max_atoms_batch,
            max_graphs_per_batch=args.max_graphs_batch,
            shuffle=False,
        ):
            b = collate_crystal_batch(batch_recs, device=device)
            pred = teacher(
                b,
                compute_forces=True,
                compute_stress=True,
                return_equivariant_features=save_feats,
                feature_lmax=args.feature_lmax,
                use_amp_fp16=True,
            )
            e_cpu = pred["energy"].detach().float().cpu().numpy()
            s_cpu = pred["stress"].detach().float().cpu().numpy()
            f_cpu = pred["forces"].detach().float().cpu()
            feat_cpu = pred["equivariant_features"].detach().to(torch.float16).cpu() if save_feats else None

            atom_off = 0
            for g_i, rec in enumerate(batch_recs):
                loc_i = int(rec["_local_idx"])
                n_at = int(rec["num_atoms"])
                t_energies[loc_i] = e_cpu[g_i]
                t_stresses[loc_i] = s_cpu[g_i]
                f_slice = f_cpu[atom_off : atom_off + n_at]
                t_forces_list[loc_i] = f_slice.to(torch.float16)
                if save_feats and feat_cpu is not None:
                    t_feats_list[loc_i] = feat_cpu[atom_off : atom_off + n_at].contiguous()

                all_e_err.append(abs(float(e_cpu[g_i]) - float(rec["energy"])) / n_at)
                all_f_err.append(float(np.abs(f_slice.numpy() - rec["forces"]).mean()))
                all_s_err.append(float(np.abs(s_cpu[g_i] - rec["stress"]).mean()))
                atom_off += n_at

            power_mon.maybe_sample()

        atom_ptr = np.zeros(chunk_n + 1, dtype=np.int64)
        for j, r in enumerate(chunk_recs):
            atom_ptr[j + 1] = atom_ptr[j] + int(r["num_atoms"])

        payload = {
            "start": start,
            "end": end,
            "mp_ids": [r["mp_id"] for r in chunk_recs],
            "atom_ptr": torch.from_numpy(atom_ptr),
            "t_energy": torch.from_numpy(t_energies),
            "t_stress": torch.from_numpy(t_stresses),
            "t_forces_fp16": torch.cat(t_forces_list, dim=0).contiguous(),
        }
        if save_feats:
            payload["t_feat_fp16"] = torch.cat(t_feats_list, dim=0).contiguous()

        tmp = chunk_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(chunk_path)
        processed_total += chunk_n
        print(f"  [Chunk {c_idx+1:02d}/{n_chunks:02d}] Cached {processed_total}/{n_total} frames", flush=True)

    summary = {
        "index_name": idx_path.name,
        "teacher": args.teacher,
        "num_records": n_total,
        "save_features": save_feats,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "teacher_vs_dft_e_mae_meV_atom": (float(np.mean(all_e_err) * 1000.0) if all_e_err else None),
        "teacher_vs_dft_f_mae_meV_A": (float(np.mean(all_f_err) * 1000.0) if all_f_err else None),
        "teacher_vs_dft_s_mae_GPa": (float(np.mean(all_s_err) * 160.21766) if all_s_err else None),
        "power_telemetry": power_mon.summary(),
    }
    (out_dir / "cache_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Cache] Saved summary to {out_dir / 'cache_summary.json'}")


if __name__ == "__main__":
    main()
