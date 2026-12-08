"""Evaluate checkpoints on the 10,273-frame MPtrj test split and 64-atom Si microcanonical NVE MD."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

SI_MASS_AMU = 28.085
EV_TO_AMU_A2_FS2 = 0.009648533212331002
KB_EV_PER_K = 8.617333262e-5


def eval_mptrj_split_exact(
    model: torch.nn.Module,
    records: List[Dict[str, object]],
    device: str,
    max_atoms_batch: int = 256,
    is_teacher: bool = False,
    power_mon: Optional[PowerTelemetryMonitor] = None,
) -> Dict[str, object]:
    e_pred_pa, e_true_pa = [], []
    f_abs_sum, f_sq_sum, f_sum, f_t_sq_sum, f_count = 0.0, 0.0, 0.0, 0.0, 0
    hf_abs_sum, hf_sq_sum, hf_count, hf_frames = 0.0, 0.0, 0, 0
    s_abs_sum, s_sq_sum, s_sum, s_t_sq_sum, s_count = 0.0, 0.0, 0.0, 0.0, 0
    total_atoms = 0

    t0 = time.perf_counter()
    max_graphs = 8 if is_teacher else 16
    for step_i, batch_recs in enumerate(
        iter_atom_budget_batches(records, max_atoms_per_batch=max_atoms_batch, max_graphs_per_batch=max_graphs, shuffle=False)
    ):
        b = collate_crystal_batch(batch_recs, device=device)
        if is_teacher:
            pred = model(b, compute_forces=True, compute_stress=True, use_amp_fp16=True)
        else:
            pred = model(b, compute_forces=True, compute_stress=True, create_graph=False)

        nat = b["natoms"].float()
        total_atoms += int(b["pos"].shape[0])
        ep = (pred["energy"].detach().float() / nat).cpu().numpy()
        et = (b["energy"].float() / nat).cpu().numpy()
        e_pred_pa.extend(ep.tolist())
        e_true_pa.extend(et.tolist())

        fp = pred["forces"].detach().float()
        ft = b["forces"].float()
        df = fp - ft
        f_abs_sum += float(df.abs().sum().item())
        f_sq_sum += float(df.square().sum().item())
        f_sum += float(ft.sum().item())
        f_t_sq_sum += float(ft.square().sum().item())
        f_count += int(ft.numel())

        ft_norms = torch.linalg.vector_norm(ft, dim=-1)
        offset_at = 0
        for n_i in b["natoms"].cpu().tolist():
            n_int = int(n_i)
            if n_int > 0 and float(ft_norms[offset_at : offset_at + n_int].max().item()) > 0.5:
                sub_df = df[offset_at : offset_at + n_int]
                hf_abs_sum += float(sub_df.abs().sum().item())
                hf_sq_sum += float(sub_df.square().sum().item())
                hf_count += int(sub_df.numel())
                hf_frames += 1
            offset_at += n_int

        sp = pred["stress"].detach().float().reshape(-1, 3, 3)
        st = b["stress"].float().reshape(-1, 3, 3)
        ds = sp - st
        s_abs_sum += float(ds.abs().sum().item())
        s_sq_sum += float(ds.square().sum().item())
        s_sum += float(st.sum().item())
        s_t_sq_sum += float(st.square().sum().item())
        s_count += int(st.numel())

        if power_mon is not None and step_i % 20 == 0:
            power_mon.maybe_sample()

    dt = time.perf_counter() - t0
    ep_arr = np.asarray(e_pred_pa, dtype=np.float64)
    et_arr = np.asarray(e_true_pa, dtype=np.float64)
    e_r2 = 1.0 - float(np.sum((ep_arr - et_arr) ** 2)) / max(float(np.sum((et_arr - np.mean(et_arr)) ** 2)), 1e-12)
    f_r2 = 1.0 - f_sq_sum / max(1e-12, f_t_sq_sum - f_count * ((f_sum / max(1, f_count)) ** 2))
    s_r2 = 1.0 - s_sq_sum / max(1e-12, s_t_sq_sum - s_count * ((s_sum / max(1, s_count)) ** 2))

    return {
        "num_frames": len(records),
        "total_atoms": total_atoms,
        "elapsed_seconds": round(dt, 2),
        "ms_per_crystal_batched": round((dt / max(1, len(records))) * 1000.0, 3),
        "throughput_atoms_per_s": round(total_atoms / max(dt, 1e-6), 1),
        "e_mae_meV_atom": float(np.mean(np.abs(ep_arr - et_arr)) * 1000.0),
        "e_rmse_meV_atom": float(math.sqrt(np.mean((ep_arr - et_arr) ** 2)) * 1000.0),
        "e_r2_exact": float(e_r2),
        "f_mae_meV_A": (f_abs_sum / max(1, f_count)) * 1000.0,
        "f_rmse_meV_A": math.sqrt(f_sq_sum / max(1, f_count)) * 1000.0,
        "f_r2_exact": float(f_r2),
        "high_force_frames_gt_0p5": hf_frames,
        "high_force_f_mae_meV_A": (hf_abs_sum / max(1, hf_count)) * 1000.0 if hf_count > 0 else None,
        "high_force_f_rmse_meV_A": math.sqrt(hf_sq_sum / max(1, hf_count)) * 1000.0 if hf_count > 0 else None,
        "s_mae_GPa": (s_abs_sum / max(1, s_count)) * 160.21766,
        "s_rmse_GPa": math.sqrt(s_sq_sum / max(1, s_count)) * 160.21766,
        "s_r2_exact": float(s_r2),
    }


def _make_si_64() -> Dict[str, np.ndarray]:
    a = 5.431
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.25, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
            [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    )
    coords = np.concatenate([(basis + np.array([ix, iy, iz])) * a for ix in range(2) for iy in range(2) for iz in range(2)], axis=0)
    rng = np.random.RandomState(2026)
    coords = coords + rng.normal(0.0, 0.02, size=coords.shape)
    return {
        "atomic_numbers": np.full(64, 14, dtype=np.int64),
        "pos": coords,
        "cell": np.diag([2.0 * a, 2.0 * a, 2.0 * a]),
    }


def run_nve_md(
    model: torch.nn.Module,
    device: str,
    steps: int = 10000,
    dt_fs: float = 1.0,
    temp_k: float = 300.0,
    is_teacher: bool = False,
) -> Dict[str, object]:
    si = _make_si_64()
    n = len(si["atomic_numbers"])
    masses = np.full(n, SI_MASS_AMU, dtype=np.float64)
    rng = np.random.RandomState(20261128)
    vel_std = np.sqrt(KB_EV_PER_K * temp_k * EV_TO_AMU_A2_FS2 / masses)
    vel = rng.normal(0.0, 1.0, size=(n, 3)) * vel_std[:, None]
    vel -= vel.mean(axis=0, keepdims=True)
    ke_init = 0.5 * np.sum(masses[:, None] * (vel ** 2)) / EV_TO_AMU_A2_FS2
    t_curr = (2.0 * ke_init) / (3.0 * (n - 1) * KB_EV_PER_K)
    vel *= math.sqrt(temp_k / max(t_curr, 1e-6))

    pos = si["pos"].copy()
    cell = si["cell"].copy()
    z_t = torch.tensor(si["atomic_numbers"], dtype=torch.long, device=device)
    cell_t = torch.tensor(cell[None, :, :], dtype=torch.float32, device=device)
    nat_t = torch.tensor([n], dtype=torch.long, device=device)
    batch_t = torch.zeros(n, dtype=torch.long, device=device)
    pbc_t = torch.tensor([[True, True, True]], dtype=torch.bool, device=device)

    def eval_ef(p_np: np.ndarray) -> Tuple[float, np.ndarray]:
        b = {"pos": torch.tensor(p_np, dtype=torch.float32, device=device), "atomic_numbers": z_t, "cell": cell_t, "natoms": nat_t, "batch": batch_t, "pbc": pbc_t}
        if is_teacher:
            out = model(b, compute_forces=True, compute_stress=False, use_amp_fp16=True)
        else:
            out = model(b, compute_forces=True, compute_stress=False, create_graph=False)
        return float(out["energy"].detach().item()), out["forces"].detach().float().cpu().numpy().astype(np.float64)

    pe, forces = eval_ef(pos)
    acc = (forces / masses[:, None]) * EV_TO_AMU_A2_FS2
    e_tot_hist, temp_hist = [], []

    t0 = time.perf_counter()
    for step in range(steps):
        vel_half = vel + 0.5 * dt_fs * acc
        pos = pos + dt_fs * vel_half
        pe, forces = eval_ef(pos)
        acc = (forces / masses[:, None]) * EV_TO_AMU_A2_FS2
        vel = vel_half + 0.5 * dt_fs * acc

        ke = 0.5 * float(np.sum(masses[:, None] * (vel ** 2))) / EV_TO_AMU_A2_FS2
        e_tot = pe + ke
        t_inst = (2.0 * ke) / (3.0 * (n - 1) * KB_EV_PER_K)
        if step % 10 == 0:
            e_tot_hist.append(e_tot / n)
            temp_hist.append(t_inst)

    elapsed = time.perf_counter() - t0
    e_arr = np.asarray(e_tot_hist, dtype=np.float64)
    times_ps = np.arange(len(e_arr)) * (10.0 * dt_fs / 1000.0)
    slope_ev_per_ps = float(np.polyfit(times_ps, e_arr, 1)[0]) if len(e_arr) > 2 else 0.0

    return {
        "steps": steps,
        "total_ps": steps * dt_fs / 1000.0,
        "wall_seconds": round(elapsed, 2),
        "ms_per_md_step": (elapsed / steps) * 1000.0,
        "e_drift_meV_atom_per_ps": abs(slope_ev_per_ps) * 1000.0,
        "e_std_meV_atom": float(np.std(e_arr) * 1000.0),
        "mean_temp_K": float(np.mean(temp_hist)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate checkpoints on the 10,273-frame MPtrj test split.")
    parser.add_argument("--mptrj-dir", type=str, default=str(default_mptrj_dir()))
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[f"small_opt_route_a={REPO_ROOT / 'checkpoints' / 'light_eqv3_small_opt_route_a.pt'}"],
    )
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--include-teacher", action="store_true", default=False)
    parser.add_argument("--nve-steps", type=int, default=0)
    parser.add_argument("--device", type=str, default=("cuda:0" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--out-json", type=str, default=str(REPO_ROOT / "results" / "mptrj_test_eval.json"))
    parser.add_argument("--max-power-w", type=float, default=200.0)
    args = parser.parse_args()

    device = args.device
    st = assert_gpu_power_cap(max_watts=args.max_power_w) if device.startswith("cuda") else None
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    power_mon = PowerTelemetryMonitor(target_max_w=args.max_power_w)

    test_parquet = Path(args.mptrj_dir) / "test-00000-of-00001.parquet"
    test_recs = load_parquet_subset_to_memory([test_parquet], max_atoms=256, energy_col="energy")

    report: Dict[str, object] = {
        "device": device,
        "gpu": (st.name if st is not None else None),
        "mptrj_test_frames": len(test_recs),
        "mptrj_test": {},
        "nve_md": {},
    }

    for item in args.ckpts:
        lbl, pth = item.split("=", 1)
        lbl = lbl.strip()
        model = load_checkpoint(Path(pth.strip()), device=device)
        model.use_cudagraph_eval = False
        print(f"[{lbl}] Evaluating {len(test_recs)} MPtrj test frames...", flush=True)
        res = eval_mptrj_split_exact(model, test_recs, device=device, max_atoms_batch=320, power_mon=power_mon)
        res["num_params"] = model.num_params
        report["mptrj_test"][lbl] = res
        print(
            f"  E={res['e_mae_meV_atom']:.2f} meV/at (R2={res['e_r2_exact']:.4f}) | "
            f"F={res['f_mae_meV_A']:.2f} meV/A (R2={res['f_r2_exact']:.4f}) | "
            f"S={res['s_mae_GPa']:.3f} GPa (R2={res['s_r2_exact']:.4f})",
            flush=True,
        )
        if args.nve_steps > 0:
            model.use_cudagraph_eval = device.startswith("cuda")
            report["nve_md"][lbl] = run_nve_md(model, device=device, steps=args.nve_steps)
        model.clear_cudagraph_cache()
        del model
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if args.include_teacher:
        teacher = EquiformerV3Teacher(checkpoint_path=(args.teacher_ckpt or None), teacher_name="mptrj", use_ema=True, device=device)
        report["mptrj_test"]["equiformer_v3_teacher"] = eval_mptrj_split_exact(
            teacher, test_recs, device=device, max_atoms_batch=128, is_teacher=True, power_mon=power_mon
        )

    report["power_telemetry"] = power_mon.summary()
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[MPtrjTest] Saved report to {out_p}")


if __name__ == "__main__":
    main()
