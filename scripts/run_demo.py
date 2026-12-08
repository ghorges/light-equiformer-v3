"""Self-contained CPU/CUDA verification of algebraic fusions, SE(3) conservation, and crystal inference."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3 import LightEqV3Potential, load_checkpoint
from light_eqv3.compact_ops import CompactSO2Linear, FastFeedForwardNetwork
from light_eqv3.fast_so3 import FastSO3Rotation


def _random_so3(rng: np.random.RandomState) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def verify_algebraic_identities(device: str) -> None:
    print("[1/3] Checking exact IEEE-754 float64 algebraic kernel identities...")
    torch.manual_seed(2026)

    # 1. Proposition 1: Spherical-domain associative Grid-MLP collapse vs uncollapsed S^2 grid MLP
    ffn = FastFeedForwardNetwork(
        num_in_channels=32,
        num_hidden_channels=64,
        num_out_channels=32,
        lmax=3,
        mmax=2,
        grid_resolution_list=[12, 12],
        activation="sep-merge_gates2_swiglu",
        use_grid_mlp=True,
        dropout=0.0,
    ).to(device=device, dtype=torch.float64).eval()
    x_in = torch.randn((12, 16, 32), device=device, dtype=torch.float64)
    with torch.no_grad():
        y_fused = ffn(x_in)
        y_grid = ffn.forward_uncollapsed(x_in)
    diff_ffn = float((y_fused - y_grid).abs().max().item())
    print(f"  Proposition 1 (Associative Grid-MLP collapse vs S^2 grid MLP): max|dy| = {diff_ffn:.3e}")
    assert diff_ffn < 1e-12, f"Associative Grid-MLP mismatch: {diff_ffn}"

    # 2. Single-GEMM block-diagonal CompactSO2Linear vs per-order m = 0..mmax evaluation
    so2 = CompactSO2Linear(
        num_in_channels=32,
        num_out_channels=24,
        lmax=3,
        mmax=2,
        extra_m0_out_channels=16,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ).to(device=device, dtype=torch.float64).eval()
    x_edge = torch.randn((40, so2.total_m_components, 32), device=device, dtype=torch.float64)
    with torch.no_grad():
        out_f, ext_f = so2(x_edge)
        out_m, ext_m = so2.forward_per_m(x_edge)
    diff_so2 = max(
        float((out_f - out_m).abs().max().item()),
        float((ext_f - ext_m).abs().max().item()),
    )
    print(f"  Single-GEMM CompactSO2Linear vs per-m evaluation:             max|dy| = {diff_so2:.3e}")
    assert diff_so2 < 1e-13, f"CompactSO2Linear mismatch: {diff_so2}"

    # 3. Polynomial Clebsch-Gordan Wigner-D group homomorphism D^(l)(R1 R2) == D^(l)(R1) D^(l)(R2) for l <= 3
    rng = np.random.RandomState(42)
    rot_mod = FastSO3Rotation(lmax=3, mmax=3).to(device=device, dtype=torch.float64).eval()
    r1 = torch.tensor(np.stack([_random_so3(rng) for _ in range(16)]), device=device, dtype=torch.float64)
    r2 = torch.tensor(np.stack([_random_so3(rng) for _ in range(16)]), device=device, dtype=torch.float64)
    r12 = torch.bmm(r1, r2)
    with torch.no_grad():
        rot_mod.set_wigner(r1)
        w1 = rot_mod.wigner.clone()
        rot_mod.set_wigner(r2)
        w2 = rot_mod.wigner.clone()
        rot_mod.set_wigner(r12)
        w12 = rot_mod.wigner.clone()
        # Convert from m-primary row ordering back to standard l-primary block-diagonal Wigner-D
        inv_perm = torch.argsort(rot_mod.row_perm)
        d1 = w1.index_select(1, inv_perm)
        d2 = w2.index_select(1, inv_perm)
        d12 = w12.index_select(1, inv_perm)
        diff_hom = float((d12 - torch.bmm(d1, d2)).abs().max().item())
        diff_orth = float((torch.bmm(d1, d1.transpose(1, 2)) - torch.eye(16, device=device, dtype=torch.float64)).abs().max().item())
    print(f"  Polynomial CG Wigner-D (l<=3) homomorphism & orthogonality:   max|err| = {max(diff_hom, diff_orth):.3e}")
    assert max(diff_hom, diff_orth) < 1e-13


def verify_se3_and_conservative_gradients(ckpt_path: Path, sample_si: dict, device: str) -> None:
    print("[2/3] Checking float64 translation invariance, S^2/analytical SE(3) equivariance, and FD conservation...")
    pot = LightEqV3Potential(ckpt_path, device=device, dtype="float64", use_cudagraph=False)

    pos = np.asarray(sample_si["pos"], dtype=np.float64)
    cell = np.asarray(sample_si["cell"], dtype=np.float64)
    z = np.asarray(sample_si["atomic_numbers"], dtype=np.int64)
    n_at = len(z)

    base = pot.predict(pos, cell, z)
    e0 = float(base["energy"])
    f0 = np.asarray(base["forces"], dtype=np.float64)
    s0 = np.asarray(base["stress"], dtype=np.float64)

    rng = np.random.RandomState(7)
    R = _random_so3(rng)
    shift = np.array([1.37, -2.15, 0.84], dtype=np.float64)

    tr_res = pot.predict(pos + shift, cell, z)
    de_tr = abs(float(tr_res["energy"]) - e0)
    assert de_tr < 1e-12, f"Translation invariance exceeded tolerance: {de_tr}"

    rot_res = pot.predict(pos @ R.T + shift, cell @ R.T, z)
    de_rot_mev = (abs(float(rot_res["energy"]) - e0) / n_at) * 1000.0
    print(f"  Translation invariance: |dE| = {de_tr:.3e} eV | S^2-grid rotation consistency: |dE| = {de_rot_mev:.4f} meV/atom")
    assert de_rot_mev < 1.0

    gate_ckpt = REPO_ROOT / "checkpoints" / "light_eqv3_small_gate_20k_kd.pt"
    if gate_ckpt.exists():
        pot_gate = LightEqV3Potential(gate_ckpt, device=device, dtype="float64", use_cudagraph=False)
        g0 = pot_gate.predict(pos, cell, z)
        gr = pot_gate.predict(pos @ R.T + shift, cell @ R.T, z)
        de_g = abs(float(gr["energy"]) - float(g0["energy"]))
        df_g = float(np.max(np.abs(np.asarray(gr["forces"]) - (np.asarray(g0["forces"]) @ R.T))))
        ds_g = float(np.max(np.abs(np.asarray(gr["stress"]) - (R @ np.asarray(g0["stress"]) @ R.T))))
        print(f"  Analytical-gate SE(3) equivariance: |dE| = {de_g:.3e} eV, max|dF| = {df_g:.3e} eV/A, max|dS| = {ds_g:.3e} eV/A^3")
        assert de_g < 1e-12 and df_g < 1e-12 and ds_g < 1e-12

    eps = 1e-5
    fd_forces = np.zeros_like(f0)
    for atom_i in (0, 3):
        for axis in range(3):
            p_plus = pos.copy()
            p_minus = pos.copy()
            p_plus[atom_i, axis] += eps
            p_minus[atom_i, axis] -= eps
            ep = float(pot.predict(p_plus, cell, z, compute_forces=False, compute_stress=False)["energy"])
            em = float(pot.predict(p_minus, cell, z, compute_forces=False, compute_stress=False)["energy"])
            fd_forces[atom_i, axis] = -(ep - em) / (2.0 * eps)
    df_fd = max(
        float(np.max(np.abs(fd_forces[0] - f0[0]))),
        float(np.max(np.abs(fd_forces[3] - f0[3]))),
    )

    vol = abs(float(np.linalg.det(cell)))
    fd_stress = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            strain = np.zeros((3, 3), dtype=np.float64)
            if a == b:
                strain[a, a] = eps
                factor = 2.0 * eps
            else:
                strain[a, b] = 0.5 * eps
                strain[b, a] = 0.5 * eps
                factor = 2.0 * eps
            ep = float(pot.predict(pos @ (np.eye(3) + strain), cell @ (np.eye(3) + strain), z, compute_forces=False, compute_stress=False)["energy"])
            em = float(pot.predict(pos @ (np.eye(3) - strain), cell @ (np.eye(3) - strain), z, compute_forces=False, compute_stress=False)["energy"])
            val = (ep - em) / (factor * vol)
            fd_stress[a, b] = val
            fd_stress[b, a] = val
    ds_fd = float(np.max(np.abs(fd_stress - s0)))
    print(f"  Central finite-difference check: max|F_auto - F_FD| = {df_fd:.3e} eV/A, max|S_auto - S_FD| = {ds_fd:.3e} eV/A^3")
    assert df_fd < 1e-7 and ds_fd < 1e-7


def run_sample_crystals(ckpt_path: Path, samples: list[dict], device: str) -> None:
    print(f"[3/3] Evaluating bundled checkpoint `{ckpt_path.name}` on sample periodic crystals ({device})...")
    model = load_checkpoint(ckpt_path, device=device, dtype=torch.float32)
    pot = LightEqV3Potential(model, device=device, dtype="float32")
    print(f"  Loaded preset={model.cfg.name} ({model.num_params:,d} parameters, lmax={model.lmax}, mmax={model.mmax})")

    for entry in samples:
        t0 = time.perf_counter()
        pred = pot.predict(
            pos=entry["pos"],
            cell=entry["cell"],
            atomic_numbers=entry["atomic_numbers"],
            pbc=entry["pbc"],
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        f_rms = float(np.sqrt(np.mean(np.asarray(pred["forces"]) ** 2)))
        p_gpa = -float(np.trace(np.asarray(pred["stress_GPa"])) / 3.0)
        line = (
            f"  - {entry['name']:28s} ({len(entry['atomic_numbers']):2d} atoms): "
            f"E = {pred['energy_per_atom']:8.4f} eV/atom | F_rms = {f_rms:6.3f} eV/A | P = {p_gpa:6.2f} GPa ({dt_ms:5.1f} ms)"
        )
        print(line)
        if "dft_energy_eV" in entry:
            n_at = len(entry["atomic_numbers"])
            de_mev = abs(float(pred["energy"]) - float(entry["dft_energy_eV"])) / n_at * 1000.0
            df_mev = float(np.mean(np.abs(np.asarray(pred["forces"]) - np.asarray(entry["dft_forces_eV_A"]))) * 1000.0)
            ds_gpa = float(np.mean(np.abs(np.asarray(pred["stress"]) - np.asarray(entry["dft_stress_eV_A3"]))) * 160.21766208)
            print(
                f"      vs held-out MPtrj VASP-DFT ({entry['mp_id']}): "
                f"|dE| = {de_mev:.2f} meV/atom, F_MAE = {df_mev:.2f} meV/A, S_MAE = {ds_gpa:.3f} GPa"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify LightEquiformerV3 algebraic identities and crystal inference.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(REPO_ROOT / "checkpoints" / "light_eqv3_small_opt_route_a.pt"),
    )
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    samples_data = json.loads((REPO_ROOT / "benchmarks" / "sample_crystals.json").read_text(encoding="utf-8"))
    samples = samples_data["crystals"]
    ckpt_path = Path(args.checkpoint)

    verify_algebraic_identities(device=args.device)
    verify_se3_and_conservative_gradients(ckpt_path=ckpt_path, sample_si=samples[0], device=args.device)
    run_sample_crystals(ckpt_path=ckpt_path, samples=samples, device=args.device)
    print("\nAll verification checks passed.")


if __name__ == "__main__":
    main()
