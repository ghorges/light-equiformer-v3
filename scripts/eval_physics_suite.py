"""Evaluate solid-state physical properties: harmonic phonons, 12-crystal EOS, WBM-1,000 FIRE, and 50 ps superionic MD."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3 import (
    EquiformerV3Teacher,
    LightEquiformerV3,
    default_mptrj_dir,
    default_wbm_parquet_path,
    load_checkpoint,
)
from light_eqv3.gpu_power_guard import PowerTelemetryMonitor, assert_gpu_power_cap
from light_eqv3.physics_benchmarks import (
    EvalEFFn,
    build_or_load_wbm_1000_manifest,
    load_superionic_electrolyte,
    run_eos_benchmark,
    run_phonon_benchmark,
    run_superionic_md_benchmark,
    run_wbm_1000_benchmark,
)

THZ_TO_CM_INV = 33.3564095


def make_student_ef_fn(
    model: LightEquiformerV3,
    device: str,
    power_mon: PowerTelemetryMonitor,
    use_cudagraph: bool = True,
) -> EvalEFFn:
    model.eval()
    model.use_cudagraph_eval = use_cudagraph and device.startswith("cuda")
    step_counter = [0]
    pbc_t = torch.tensor([[True, True, True]], dtype=torch.bool, device=device)

    def _ef(pos: np.ndarray, cell: np.ndarray, z: np.ndarray):
        n = len(z)
        b = {
            "pos": torch.as_tensor(pos, dtype=torch.float32, device=device),
            "atomic_numbers": torch.as_tensor(z, dtype=torch.long, device=device),
            "cell": torch.as_tensor(cell, dtype=torch.float32, device=device).unsqueeze(0),
            "natoms": torch.tensor([n], dtype=torch.long, device=device),
            "batch": torch.zeros(n, dtype=torch.long, device=device),
            "pbc": pbc_t,
        }
        out = model(b, compute_forces=True, compute_stress=False, create_graph=False)
        step_counter[0] += 1
        if step_counter[0] % 200 == 0:
            power_mon.maybe_sample()
        return (
            float(out["energy"].detach().float().item()),
            out["forces"].detach().float().cpu().numpy().astype(np.float64),
        )

    return _ef


def make_teacher_ef_fn(
    teacher: EquiformerV3Teacher,
    device: str,
    power_mon: PowerTelemetryMonitor,
    use_amp_fp16: bool = False,
) -> EvalEFFn:
    step_counter = [0]
    pbc_t = torch.tensor([[True, True, True]], dtype=torch.bool, device=device)

    def _ef(pos: np.ndarray, cell: np.ndarray, z: np.ndarray):
        n = len(z)
        b = {
            "pos": torch.as_tensor(pos, dtype=torch.float32, device=device),
            "atomic_numbers": torch.as_tensor(z, dtype=torch.long, device=device),
            "cell": torch.as_tensor(cell, dtype=torch.float32, device=device).unsqueeze(0),
            "natoms": torch.tensor([n], dtype=torch.long, device=device),
            "batch": torch.zeros(n, dtype=torch.long, device=device),
            "pbc": pbc_t,
        }
        out = teacher(b, compute_forces=True, compute_stress=False, use_amp_fp16=use_amp_fp16)
        step_counter[0] += 1
        if step_counter[0] % 50 == 0:
            power_mon.maybe_sample()
        return (
            float(out["energy"].detach().float().item()),
            out["forces"].detach().float().cpu().numpy().astype(np.float64),
        )

    return _ef


def compute_teacher_comparisons(report: Dict[str, object]) -> Dict[str, object]:
    comp: Dict[str, Dict[str, object]] = {}
    t_ph = report.get("phonons", {}).get("equiformer_v3_teacher")
    t_eos = report.get("eos", {}).get("equiformer_v3_teacher")
    if not t_ph or not t_eos:
        return comp

    all_labels = sorted(set(report.get("phonons", {}).keys()) | set(report.get("eos", {}).keys()))
    for lbl in all_labels:
        if lbl == "equiformer_v3_teacher":
            continue
        entry: Dict[str, object] = {}
        m_ph = report.get("phonons", {}).get(lbl)
        if m_ph:
            band_diffs, fvib_diffs = [], []
            per_cryst_thz = {}
            for cname, tc in t_ph["crystals"].items():
                if cname not in m_ph["crystals"]:
                    continue
                mc = m_ph["crystals"][cname]
                tb = np.asarray(tc["bands_THz"], dtype=np.float64)
                mb = np.asarray(mc["bands_THz"], dtype=np.float64)
                mae_c = float(np.mean(np.abs(mb - tb)))
                per_cryst_thz[cname] = round(mae_c, 4)
                band_diffs.append(mae_c)
                fvib_diffs.append(abs(float(mc["F_vib_300K_meV_atom"]) - float(tc["F_vib_300K_meV_atom"])))
            if band_diffs:
                mean_thz = float(np.mean(band_diffs))
                entry["phonon_band_mae_THz"] = round(mean_thz, 4)
                entry["phonon_band_mae_cm_inv"] = round(mean_thz * THZ_TO_CM_INV, 2)
                entry["F_vib_300K_mae_meV_atom"] = round(float(np.mean(fvib_diffs)), 3)
                entry["phonon_band_mae_by_crystal_THz"] = per_cryst_thz

        m_eos = report.get("eos", {}).get(lbl)
        if m_eos:
            b_p, b_t, a_diff = [], [], []
            for cname, tc in t_eos["crystals"].items():
                if cname not in m_eos["crystals"]:
                    continue
                mc = m_eos["crystals"][cname]
                b_p.append(float(mc["B0_GPa"]))
                b_t.append(float(tc["B0_GPa"]))
                a_diff.append(abs(float(mc["a0_A"]) - float(tc["a0_A"])) * 1000.0)
            if b_p:
                bp_a = np.asarray(b_p)
                bt_a = np.asarray(b_t)
                r2_t = 1.0 - float(np.sum((bp_a - bt_a) ** 2)) / max(float(np.sum((bt_a - np.mean(bt_a)) ** 2)), 1e-12)
                entry["B0_mae_vs_teacher_GPa"] = round(float(np.mean(np.abs(bp_a - bt_a))), 2)
                entry["B0_r2_vs_teacher"] = round(float(r2_t), 4)
                entry["a0_mae_vs_teacher_mA"] = round(float(np.mean(a_diff)), 2)
        comp[lbl] = entry
    return comp


def _load_bundled_electrolyte(mptrj_dir: Path) -> Dict[str, object]:
    test_pq = mptrj_dir / "test-00000-of-00001.parquet"
    if test_pq.exists():
        return load_superionic_electrolyte(test_pq, mp_id="mp-1097035")
    samples = json.loads((REPO_ROOT / "benchmarks" / "sample_crystals.json").read_text(encoding="utf-8"))["crystals"]
    for s in samples:
        if s.get("mp_id") == "mp-1097035":
            return {
                "mp_id": "mp-1097035",
                "atomic_numbers": np.asarray(s["atomic_numbers"], dtype=np.int64),
                "pos": np.asarray(s["pos"], dtype=np.float64),
                "cell": np.asarray(s["cell"], dtype=np.float64),
                "pbc": np.asarray(s["pbc"], dtype=bool),
            }
    raise FileNotFoundError("Could not locate mp-1097035 structure.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run solid-state physical property benchmark suite.")
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[f"small_opt_route_a={REPO_ROOT / 'checkpoints' / 'light_eqv3_small_opt_route_a.pt'}"],
        help="label=path pairs",
    )
    parser.add_argument("--primary-label", type=str, default="small_opt_route_a")
    parser.add_argument("--wbm-labels", nargs="*", default=None)
    parser.add_argument("--wbm-manifest", type=str, default=str(REPO_ROOT / "manifests" / "wbm_1000_manifest.pt"))
    parser.add_argument("--wbm-parquet", type=str, default=str(default_wbm_parquet_path()))
    parser.add_argument("--mptrj-dir", type=str, default=str(default_mptrj_dir()))
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--include-teacher", action="store_true", default=False)
    parser.add_argument("--md-steps-primary", type=int, default=50000)
    parser.add_argument("--md-steps-teacher", type=int, default=5000)
    parser.add_argument("--device", type=str, default=("cuda:0" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--out-json", type=str, default=str(REPO_ROOT / "results" / "physics_suite_eval.json"))
    parser.add_argument("--max-power-w", type=float, default=200.0)
    args = parser.parse_args()

    device = args.device
    st = assert_gpu_power_cap(max_watts=args.max_power_w) if device.startswith("cuda") else None
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    power_mon = PowerTelemetryMonitor(target_max_w=args.max_power_w)

    ckpt_map: Dict[str, Path] = {}
    for item in args.ckpts:
        lbl, pth = item.split("=", 1)
        ckpt_map[lbl.strip()] = Path(pth.strip())

    wbm_labels = set(args.wbm_labels) if args.wbm_labels is not None else set(ckpt_map.keys())
    wbm_manifest = build_or_load_wbm_1000_manifest(Path(args.wbm_parquet), Path(args.wbm_manifest), n_total=1000)
    electrolyte = _load_bundled_electrolyte(Path(args.mptrj_dir))

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {
        "device": device,
        "gpu": (st.name if st is not None else None),
        "power_limit_w": (st.power_limit_w if st is not None else None),
        "phonons": {},
        "eos": {},
        "wbm_1000": {},
        "superionic_md": {},
        "vs_teacher_summary": {},
    }

    def _save_inc() -> None:
        report["vs_teacher_summary"] = compute_teacher_comparisons(report)
        report["power_telemetry"] = power_mon.summary()
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.include_teacher:
        teacher = EquiformerV3Teacher(checkpoint_path=(args.teacher_ckpt or None), teacher_name="mptrj", use_ema=True, device=device)
        ef_t_fp32 = make_teacher_ef_fn(teacher, device, power_mon, use_amp_fp16=False)
        ef_t_fp16 = make_teacher_ef_fn(teacher, device, power_mon, use_amp_fp16=True)
        report["phonons"]["equiformer_v3_teacher"] = run_phonon_benchmark(ef_t_fp32)
        report["eos"]["equiformer_v3_teacher"] = run_eos_benchmark(ef_t_fp32)
        report["wbm_1000"]["equiformer_v3_teacher_200"] = run_wbm_1000_benchmark(ef_t_fp16, wbm_manifest[::5], max_steps=45)
        if args.md_steps_teacher > 0:
            report["superionic_md"]["equiformer_v3_teacher"] = run_superionic_md_benchmark(
                ef_t_fp16, electrolyte, steps=args.md_steps_teacher, temp_k=700.0
            )
        _save_inc()
        del teacher
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    for lbl, ck_path in ckpt_map.items():
        print(f"[{lbl}] Evaluating {ck_path.name}...", flush=True)
        model = load_checkpoint(ck_path, device=device)
        ef_s = make_student_ef_fn(model, device, power_mon, use_cudagraph=True)

        report["phonons"][lbl] = run_phonon_benchmark(ef_s)
        _save_inc()
        report["eos"][lbl] = run_eos_benchmark(ef_s)
        _save_inc()

        if lbl in wbm_labels:
            report["wbm_1000"][lbl] = run_wbm_1000_benchmark(ef_s, wbm_manifest, max_steps=45)
            _save_inc()

        if lbl == args.primary_label and args.md_steps_primary > 0:
            report["superionic_md"][lbl] = run_superionic_md_benchmark(ef_s, electrolyte, steps=args.md_steps_primary, temp_k=700.0)
            _save_inc()

        model.clear_cudagraph_cache()
        del model
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    _save_inc()
    print(f"[PhysicsSuite] Saved report to {out_path}")


if __name__ == "__main__":
    main()
