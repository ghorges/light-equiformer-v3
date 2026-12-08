"""Single-crystal latency (Eager vs CUDAGraph), B=16 batched throughput, and Si supercell scaling benchmark."""
from __future__ import annotations

import argparse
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

from light_eqv3 import PRESETS, LightEquiformerV3, default_mptrj_dir
from light_eqv3.data import (
    collate_crystal_batch,
    iter_atom_budget_batches,
    load_parquet_subset_to_memory,
)
from light_eqv3.gpu_power_guard import PowerTelemetryMonitor, assert_gpu_power_cap


def _make_si_supercell(rep: int) -> Dict[str, object]:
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
        dtype=np.float32,
    )
    coords = np.concatenate(
        [(basis + np.array([ix, iy, iz], dtype=np.float32)) * a for ix in range(rep) for iy in range(rep) for iz in range(rep)],
        axis=0,
    )
    rng = np.random.RandomState(42 + rep)
    pos = coords + rng.normal(0.0, 0.03, size=coords.shape).astype(np.float32)
    n = len(pos)
    return {
        "mp_id": f"si_{n}",
        "atomic_numbers": np.full(n, 14, dtype=np.int64),
        "pos": pos,
        "cell": np.diag([a * rep] * 3).astype(np.float32),
        "pbc": np.array([True, True, True], dtype=bool),
        "num_atoms": n,
    }


def _time_batches(
    model: LightEquiformerV3,
    batches: List[Dict[str, torch.Tensor]],
    warmup_all: bool = True,
    repeats: int = 64,
    bf16: bool = False,
    power_mon: PowerTelemetryMonitor | None = None,
) -> Dict[str, float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    n_warm = len(batches) if warmup_all else min(5, len(batches))
    for i in range(n_warm):
        b = batches[i % len(batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            _ = model(b, compute_forces=True, compute_stress=True, create_graph=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    total_atoms = 0
    total_crystals = 0
    t0 = time.perf_counter()
    for i in range(repeats):
        b = batches[i % len(batches)]
        b_run = {**b, "pos": b["pos"] + (1e-4 * ((i % 5) - 2))}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            _ = model(b_run, compute_forces=True, compute_stress=True, create_graph=False)
        total_atoms += int(b["pos"].shape[0])
        total_crystals += int(b["natoms"].shape[0])
        if power_mon is not None and i % 16 == 0:
            power_mon.maybe_sample()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {
        "latency_ms_per_call": (dt / repeats) * 1000.0,
        "ms_per_crystal": (dt / max(1, total_crystals)) * 1000.0,
        "throughput_atom_steps_per_s": total_atoms / max(dt, 1e-9),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark single-GPU latency, VRAM, and supercell scaling.")
    parser.add_argument("--mptrj-dir", type=str, default=str(default_mptrj_dir()))
    parser.add_argument("--presets", nargs="+", default=["tiny", "small_gate", "small", "small_opt", "base"])
    parser.add_argument("--out-json", type=str, default=str(REPO_ROOT / "results" / "speed_benchmark.json"))
    parser.add_argument("--max-power-w", type=float, default=200.0)
    args = parser.parse_args()

    st = assert_gpu_power_cap(max_watts=args.max_power_w)
    device = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    power_mon = PowerTelemetryMonitor(target_max_w=args.max_power_w)

    val_path = Path(args.mptrj_dir) / "val-00000-of-00001.parquet"
    if val_path.exists():
        val_recs = load_parquet_subset_to_memory([val_path], max_atoms=64, energy_col="energy", limit=128)
    else:
        samples = json.loads((REPO_ROOT / "benchmarks" / "sample_crystals.json").read_text(encoding="utf-8"))["crystals"]
        val_recs = [
            {
                "mp_id": s["mp_id"],
                "atomic_numbers": np.asarray(s["atomic_numbers"], dtype=np.int64),
                "pos": np.asarray(s["pos"], dtype=np.float32),
                "cell": np.asarray(s["cell"], dtype=np.float32),
                "pbc": np.asarray(s["pbc"], dtype=bool),
                "num_atoms": len(s["atomic_numbers"]),
            }
            for s in samples
        ] * 8

    b1_batches = [collate_crystal_batch([r], device=device) for r in val_recs[:32]]
    b16_batches = [
        collate_crystal_batch(recs_b, device=device)
        for recs_b in iter_atom_budget_batches(val_recs, max_atoms_per_batch=256, max_graphs_per_batch=16, shuffle=False)
    ]

    out: Dict[str, object] = {
        "gpu": (st.name if st is not None else torch.cuda.get_device_name(0)),
        "power_limit_w": (st.power_limit_w if st is not None else None),
        "light_presets": {},
        "supercell_scaling_fp32": {},
        "supercell_scaling_bf16": {},
    }

    for name in args.presets:
        print(f"[SpeedBench] Profiling LightEquiformerV3-{name}...", flush=True)
        m = LightEquiformerV3(PRESETS[name]).to(device).eval()

        m.use_cudagraph_eval = False
        b1_eager = _time_batches(m, b1_batches, warmup_all=False, repeats=32, bf16=False, power_mon=power_mon)

        m.use_cudagraph_eval = True
        b1_cg_fp32 = _time_batches(m, b1_batches, warmup_all=True, repeats=64, bf16=False, power_mon=power_mon)
        b1_cg_bf16 = _time_batches(m, b1_batches, warmup_all=True, repeats=64, bf16=True, power_mon=power_mon)
        m.clear_cudagraph_cache()

        b16_fp32 = _time_batches(m, b16_batches, warmup_all=False, repeats=24, bf16=False, power_mon=power_mon)
        b16_bf16 = _time_batches(m, b16_batches, warmup_all=False, repeats=24, bf16=True, power_mon=power_mon)

        out["light_presets"][name] = {
            "num_params": m.num_params,
            "latency_b1_eager_fp32_ms": b1_eager["latency_ms_per_call"],
            "latency_b1_cg_fp32_ms": b1_cg_fp32["latency_ms_per_call"],
            "latency_b1_cg_bf16_ms": b1_cg_bf16["latency_ms_per_call"],
            "batched_b16_fp32_ms_per_crystal": b16_fp32["ms_per_crystal"],
            "batched_b16_bf16_ms_per_crystal": b16_bf16["ms_per_crystal"],
            "batched_b16_atoms_per_s": b16_fp32["throughput_atom_steps_per_s"],
            "peak_vram_mb": b1_eager["peak_vram_mb"],
            "peak_vram_cg_mb": b1_cg_fp32["peak_vram_mb"],
            "throughput_atom_steps_per_s": b1_cg_fp32["throughput_atom_steps_per_s"],
        }
        print(
            f"  {name:10s} | B=1 Eager={b1_eager['latency_ms_per_call']:5.2f} ms | "
            f"B=1 CG FP32={b1_cg_fp32['latency_ms_per_call']:5.2f} ms | "
            f"B=1 CG BF16={b1_cg_bf16['latency_ms_per_call']:5.2f} ms | "
            f"B=16 FP32={b16_fp32['ms_per_crystal']:4.2f} ms/crystal"
        )

        sc_fp32, sc_bf16 = {}, {}
        for rep in (2, 3, 4, 5):
            rec_sc = _make_si_supercell(rep)
            n_at = rec_sc["num_atoms"]
            b_sc = [collate_crystal_batch([rec_sc], device=device)]
            for is_bf16, target_dict in ((False, sc_fp32), (True, sc_bf16)):
                m.clear_cudagraph_cache()
                r_sc = _time_batches(m, b_sc, warmup_all=True, repeats=12, bf16=is_bf16, power_mon=power_mon)
                target_dict[str(n_at)] = {
                    "latency_ms_per_step": r_sc["latency_ms_per_call"],
                    "throughput_atom_steps_per_s": r_sc["throughput_atom_steps_per_s"],
                    "peak_vram_mb": r_sc["peak_vram_mb"],
                }
        out["supercell_scaling_fp32"][f"light_eqv3_{name}"] = sc_fp32
        out["supercell_scaling_bf16"][f"light_eqv3_{name}"] = sc_bf16
        del m
        torch.cuda.empty_cache()

    out["power_telemetry"] = power_mon.summary()
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[SpeedBench] Saved results to {out_p}")


if __name__ == "__main__":
    main()
