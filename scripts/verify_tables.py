"""Verify archived manuscript tables, checkpoint parameter counts, and split manifest integrity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3 import PRESETS, LightEquiformerV3, load_checkpoint


def verify_checkpoints() -> None:
    print("[1/4] Verifying bundled checkpoints and architecture parameter counts...")
    expected = [
        ("light_eqv3_tiny_20k_kd.pt", "tiny", 1_067_640),
        ("light_eqv3_small_gate_20k_kd.pt", "small_gate", 1_165_110),
        ("light_eqv3_small_20k_kd.pt", "small", 2_432_194),
        ("light_eqv3_small_opt_route_a.pt", "small_opt", 4_163_698),
    ]
    for fname, preset_name, exp_params in expected:
        p = REPO_ROOT / "checkpoints" / fname
        assert p.exists(), f"Missing checkpoint: {p}"
        m = load_checkpoint(p, device="cpu")
        assert m.cfg.name == preset_name, f"Expected preset {preset_name}, got {m.cfg.name}"
        assert m.num_params == exp_params, f"Expected {exp_params} params for {fname}, got {m.num_params}"
        preset_m = LightEquiformerV3(PRESETS[preset_name])
        assert preset_m.num_params == exp_params
        print(f"  - {fname:34s}: preset={preset_name:10s}, params={m.num_params:9,d} (OK)")


def verify_manifests() -> None:
    print("[2/4] Verifying MPtrj split indices and stratified WBM-1,000 manifest...")
    man_dir = REPO_ROOT / "manifests"

    npz_20k = np.load(man_dir / "mptrj_strat20k.npz")
    n_20k = sum(int(len(npz_20k[k])) for k in npz_20k.files)
    assert n_20k == 20_000, f"Expected 20,000 rows in mptrj_strat20k.npz, got {n_20k}"

    npz_50k = np.load(man_dir / "mptrj_strat50k.npz")
    n_50k = sum(int(len(npz_50k[k])) for k in npz_50k.files)
    meta_50k = json.loads((man_dir / "mptrj_strat50k_meta.json").read_text(encoding="utf-8"))
    assert n_50k == 50_000 and meta_50k["covered_elements_count"] == 89

    npz_val1k = np.load(man_dir / "mptrj_val1k.npz")
    n_val1k = sum(int(len(npz_val1k[k])) for k in npz_val1k.files)
    assert n_val1k == 1_000
    assert set(npz_20k.files).isdisjoint(set(npz_val1k.files))

    wbm = torch.load(man_dir / "wbm_1000_manifest.pt", map_location="cpu", weights_only=False)
    assert len(wbm) == 1_000
    step_counts = {k: 0 for k in range(1, 6)}
    unique_ids = set()
    for rec in wbm:
        step_counts[int(rec["wbm_step"])] += 1
        unique_ids.add(str(rec["mp_id"]))
    assert len(unique_ids) == 1_000
    assert all(c == 200 for c in step_counts.values()), f"Unexpected WBM step stratification: {step_counts}"
    print(
        f"  - mptrj_strat20k={n_20k:,d} frames, mptrj_strat50k={n_50k:,d} frames (89 elements), "
        f"mptrj_val1k={n_val1k:,d} frames, wbm_1000={len(wbm):,d} unique crystals (200/step)"
    )


def verify_manuscript_tables() -> None:
    print("[3/4] Cross-checking Table I, Table II, Table III, and Tables S1-S4 metrics...")
    metrics = json.loads((REPO_ROOT / "results" / "benchmark_summary_metrics.json").read_text(encoding="utf-8"))

    # Table I: Hardware speed & memory on RTX 3080 (<= 200 W)
    sp = metrics["speed_and_memory"]
    t_lat = sp["teachers"]["mptrj"]["latency_ms_per_step"]
    opt_sp = sp["light_presets"]["small_opt"]
    tiny_sp = sp["light_presets"]["tiny"]
    assert abs(t_lat - 234.67) < 0.05
    assert abs(opt_sp["latency_b1_cg_fp32_ms"] - 13.13) < 0.05
    assert abs(opt_sp["latency_b1_cg_bf16_ms"] - 10.09) < 0.05
    assert abs(tiny_sp["latency_b1_cg_bf16_ms"] - 6.41) < 0.05
    print(
        f"  - Table I   (Latency): Teacher={t_lat:.2f} ms | Small-Opt*={opt_sp['latency_b1_cg_fp32_ms']:.2f} ms FP32 "
        f"({opt_sp['latency_b1_cg_bf16_ms']:.2f} ms BF16) | Tiny={tiny_sp['latency_b1_cg_fp32_ms']:.2f} ms FP32 "
        f"({tiny_sp['latency_b1_cg_bf16_ms']:.2f} ms BF16)"
    )

    # Table II: Held-out MPtrj test split (10,268 structures <= 256 atoms)
    mp = metrics["mptrj_test_10273"]
    al3 = mp["small_opt_al_r3"]
    tch = mp["equiformer_v3_teacher"]
    mace_m = mp["mace_mp0_medium"]
    assert al3["num_frames"] == 10_268
    assert abs(al3["e_mae_meV_atom"] - 19.12) < 0.05
    assert abs(al3["f_mae_meV_A"] - 61.11) < 0.05
    assert abs(al3["s_mae_GPa"] - 0.329) < 0.005
    print(
        f"  - Table II  (MPtrj-{al3['num_frames']:,d}): Small-Opt* (Route-A) E={al3['e_mae_meV_atom']:.2f} meV/at, "
        f"F={al3['f_mae_meV_A']:.2f} meV/A, S={al3['s_mae_GPa']:.3f} GPa "
        f"(Teacher E={tch['e_mae_meV_atom']:.2f}, MACE-MP-0-M E={mace_m['e_mae_meV_atom']:.2f})"
    )

    # Table III & Tables S2-S4: Solid-state physical properties
    phys = metrics["solid_state_physics"]
    vt_opt = phys["vs_teacher_summary"]["small_opt_route_a"]
    eos_opt = phys["eos_12_crystals"]["small_opt_route_a"]
    wbm_opt = phys["wbm_1000_discovery"]["small_opt_route_a"]
    md_opt = phys["superionic_lgps_50ps_md"]["small_opt_route_a"]
    assert abs(vt_opt["phonon_band_mae_THz"] - 0.5414) < 0.002
    assert abs(eos_opt["mae_vs_dft_B0_GPa"] - 10.94) < 0.05
    assert abs(eos_opt["r2_vs_dft_B0"] - 0.9745) < 0.001
    assert abs(wbm_opt["e_hull_mae_meV_atom"] - 46.61) < 0.05
    assert abs(wbm_opt["stability_f1"] - 0.6825) < 0.002
    assert abs(md_opt["D_Li_cm2_per_s"] - 1.8434e-5) < 1e-7
    print(
        f"  - Table III (Physics): Phonon MAE={vt_opt['phonon_band_mae_THz']:.3f} THz, "
        f"EOS B0 MAE={eos_opt['mae_vs_dft_B0_GPa']:.2f} GPa (R^2={eos_opt['r2_vs_dft_B0']:.4f}), "
        f"WBM-1,000 F1={wbm_opt['stability_f1']:.4f} (E_hull MAE={wbm_opt['e_hull_mae_meV_atom']:.2f} meV/at), "
        f"LGPS D_Li+={md_opt['D_Li_cm2_per_s']:.2e} cm^2/s ({md_opt['throughput_ns_per_day']:.2f} ns/day)"
    )

    # Table S1: 14 controlled 20k-frame ablation runs
    abl = metrics["ablation_20k_14runs"]
    assert len(abl) == 14, f"Expected 14 ablation runs, found {len(abl)}"
    f_sc = abl["kd_scratch"]["val_metrics"]["f_mae_meV_A"]
    f_kd = abl["kd_full"]["val_metrics"]["f_mae_meV_A"]
    f_opt = abl["arch_small_opt"]["val_metrics"]["f_mae_meV_A"]
    print(
        f"  - Table S1  (14-run 20k Ablations): Scratch F={f_sc:.2f} -> Full-KD F={f_kd:.2f} -> Small-Opt* F={f_opt:.2f} meV/A"
    )


def verify_conservation_qa() -> None:
    print("[4/4] Verifying post-training float64 conservation QA records...")
    metrics = json.loads((REPO_ROOT / "results" / "benchmark_summary_metrics.json").read_text(encoding="utf-8"))
    qa = metrics["solid_state_physics"]["post_train_float64_conservation_qa"]["small_opt_al_r3"]
    assert qa["translation_e_err_eV"] < 1e-12
    assert qa["fd_f_err_eV_A"] < 1e-7
    assert qa["fd_s_err_eV_A3"] < 1e-8
    assert qa["trained_gate_exact_se3_e_err_eV"] < 1e-12
    assert qa["trained_gate_exact_se3_f_err_eV_A"] < 1e-12
    print(f"  - Post-training float64 QA verified: translation={qa['translation_e_err_eV']:.2e} eV, FD_F={qa['fd_f_err_eV_A']:.2e} eV/A")


def main() -> None:
    verify_checkpoints()
    verify_manifests()
    verify_manuscript_tables()
    verify_conservation_qa()
    print("\nAll manuscript tables, checkpoints, and manifests verified.")


if __name__ == "__main__":
    main()
