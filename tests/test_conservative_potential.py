"""Unit tests for conservative force/stress differentiation, SE(3) equivariance, and checkpoint loading."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3 import LightEqV3Potential, PRESETS, LightEquiformerV3, load_checkpoint
from light_eqv3.distill_loss import EquivariantFeatureProjector, KDLossConfig, PhysicsInformedKDLoss


def _random_so3(seed: int = 99) -> np.ndarray:
    rng = np.random.RandomState(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


class TestConservativePotential(unittest.TestCase):
    def test_bundled_checkpoint_conservative_forces_and_stress(self) -> None:
        ckpt = REPO_ROOT / "checkpoints" / "light_eqv3_tiny_20k_kd.pt"
        pot = LightEqV3Potential(ckpt, device="cpu", dtype="float64", use_cudagraph=False)

        samples = json.loads((REPO_ROOT / "benchmarks" / "sample_crystals.json").read_text(encoding="utf-8"))["crystals"]
        si = samples[0]
        pos = np.asarray(si["pos"], dtype=np.float64)
        cell = np.asarray(si["cell"], dtype=np.float64)
        z = np.asarray(si["atomic_numbers"], dtype=np.int64)

        res = pot.predict(pos, cell, z)
        f0 = np.asarray(res["forces"], dtype=np.float64)
        s0 = np.asarray(res["stress"], dtype=np.float64)

        # Zero net force from translational invariance
        self.assertLess(float(np.max(np.abs(f0.sum(axis=0)))), 1e-11)

        # Central finite-difference force verification on atom 1
        eps = 1e-5
        for ax in range(3):
            pp, pm = pos.copy(), pos.copy()
            pp[1, ax] += eps
            pm[1, ax] -= eps
            ep = float(pot.predict(pp, cell, z, compute_forces=False, compute_stress=False)["energy"])
            em = float(pot.predict(pm, cell, z, compute_forces=False, compute_stress=False)["energy"])
            f_fd = -(ep - em) / (2.0 * eps)
            self.assertLess(abs(f_fd - f0[1, ax]), 1e-7)

        # Central finite-difference virial stress verification
        vol = abs(float(np.linalg.det(cell)))
        for i, j in ((0, 0), (0, 2), (1, 2)):
            strain = np.zeros((3, 3), dtype=np.float64)
            if i == j:
                strain[i, i] = eps
            else:
                strain[i, j] = 0.5 * eps
                strain[j, i] = 0.5 * eps
            ep = float(pot.predict(pos @ (np.eye(3) + strain), cell @ (np.eye(3) + strain), z, compute_forces=False, compute_stress=False)["energy"])
            em = float(pot.predict(pos @ (np.eye(3) - strain), cell @ (np.eye(3) - strain), z, compute_forces=False, compute_stress=False)["energy"])
            s_fd = (ep - em) / (2.0 * eps * vol)
            self.assertLess(abs(s_fd - s0[i, j]), 1e-7)

    def test_exact_se3_equivariance_on_gate_checkpoint(self) -> None:
        ckpt = REPO_ROOT / "checkpoints" / "light_eqv3_small_gate_20k_kd.pt"
        pot = LightEqV3Potential(ckpt, device="cpu", dtype="float64", use_cudagraph=False)

        samples = json.loads((REPO_ROOT / "benchmarks" / "sample_crystals.json").read_text(encoding="utf-8"))["crystals"]
        si = samples[0]
        pos = np.asarray(si["pos"], dtype=np.float64)
        cell = np.asarray(si["cell"], dtype=np.float64)
        z = np.asarray(si["atomic_numbers"], dtype=np.int64)

        r0 = pot.predict(pos, cell, z)
        R = _random_so3(seed=2026)
        shift = np.array([-0.83, 1.92, 0.47], dtype=np.float64)
        rr = pot.predict(pos @ R.T + shift, cell @ R.T, z)

        self.assertLess(abs(float(rr["energy"]) - float(r0["energy"])), 1e-12)
        self.assertLess(float(np.max(np.abs(np.asarray(rr["forces"]) - (np.asarray(r0["forces"]) @ R.T)))), 1e-12)
        self.assertLess(float(np.max(np.abs(np.asarray(rr["stress"]) - (R @ np.asarray(r0["stress"]) @ R.T)))), 1e-12)

    def test_so3_invariant_feature_kd_loss(self) -> None:
        torch.manual_seed(77)
        proj = EquivariantFeatureProjector(student_channels=16, teacher_channels=24, lmax=2).double().eval()
        loss_fn = PhysicsInformedKDLoss(KDLossConfig(w_feat=1.0))

        s_feat = torch.randn((6, 9, 16), dtype=torch.float64)
        t_feat = torch.randn((6, 9, 24), dtype=torch.float64)

        from light_eqv3.fast_so3 import FastSO3Rotation

        rot = FastSO3Rotation(lmax=2, mmax=2).double()
        R = torch.tensor(_random_so3(seed=55), dtype=torch.float64).unsqueeze(0).repeat(6, 1, 1)
        rot.set_wigner(R)
        inv_perm = torch.argsort(rot.row_perm)
        D = rot.wigner.index_select(1, inv_perm)

        s_rot = torch.bmm(D, s_feat)
        t_rot = torch.bmm(D, t_feat)

        l1 = loss_fn._equivariant_order_loss(proj(s_feat), t_feat, lmax=2, l_weights=(1.0, 0.5, 0.25))
        l2 = loss_fn._equivariant_order_loss(proj(s_rot), t_rot, lmax=2, l_weights=(1.0, 0.5, 0.25))
        self.assertLess(abs(float(l1.item()) - float(l2.item())), 1e-13)

    def test_all_presets_instantiate(self) -> None:
        for name, cfg in PRESETS.items():
            m = LightEquiformerV3(cfg)
            self.assertGreater(m.num_params, 500_000, msg=f"Unexpectedly small param count for {name}")
        m_opt = load_checkpoint(REPO_ROOT / "checkpoints" / "light_eqv3_small_opt_route_a.pt", device="cpu")
        self.assertEqual(m_opt.num_params, 4_163_698)


if __name__ == "__main__":
    unittest.main()
