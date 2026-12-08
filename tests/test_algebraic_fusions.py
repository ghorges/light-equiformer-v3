"""Unit tests for algebraic kernel fusions and Clebsch-Gordan Wigner-D rotations."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3.compact_ops import CompactSO2Linear, FastFeedForwardNetwork, FastSO3Linear
from light_eqv3.fast_so3 import FastSO3Rotation, fast_init_edge_rot_mat


def _random_so3_batch(n: int, seed: int = 123) -> torch.Tensor:
    rng = np.random.RandomState(seed)
    mats = []
    for _ in range(n):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        mats.append(q)
    return torch.tensor(np.stack(mats, axis=0), dtype=torch.float64)


class TestAlgebraicFusions(unittest.TestCase):
    def test_associative_grid_mlp_collapse_fp64(self) -> None:
        torch.manual_seed(11)
        ffn = FastFeedForwardNetwork(
            num_in_channels=24,
            num_hidden_channels=48,
            num_out_channels=24,
            lmax=3,
            mmax=2,
            grid_resolution_list=[12, 12],
            activation="sep-merge_gates2_swiglu",
            use_grid_mlp=True,
            dropout=0.0,
        ).double().eval()
        x = torch.randn((10, 16, 24), dtype=torch.float64, requires_grad=True)
        y_fused = ffn(x)
        g_fused = torch.autograd.grad(y_fused.sum(), x)[0]

        x2 = x.detach().clone().requires_grad_(True)
        y_grid = ffn.forward_uncollapsed(x2)
        g_grid = torch.autograd.grad(y_grid.sum(), x2)[0]

        self.assertLess(float((y_fused - y_grid).abs().max().item()), 1e-12)
        self.assertLess(float((g_fused - g_grid).abs().max().item()), 1e-11)

    def test_single_gemm_compact_so2_linear_fp64(self) -> None:
        torch.manual_seed(22)
        layer = CompactSO2Linear(
            num_in_channels=16,
            num_out_channels=20,
            lmax=3,
            mmax=2,
            extra_m0_out_channels=12,
            so2_rank_ratio=0.75,
            use_path_gates=True,
        ).double().eval()
        x = torch.randn((32, layer.total_m_components, 16), dtype=torch.float64)
        out_f, ext_f = layer(x)
        out_m, ext_m = layer.forward_per_m(x)
        self.assertLess(float((out_f - out_m).abs().max().item()), 1e-13)
        self.assertLess(float((ext_f - ext_m).abs().max().item()), 1e-13)

    def test_polynomial_wigner_d_homomorphism_and_orthogonality(self) -> None:
        rot = FastSO3Rotation(lmax=3, mmax=3).double().eval()
        r1 = _random_so3_batch(20, seed=1)
        r2 = _random_so3_batch(20, seed=2)
        r12 = torch.bmm(r1, r2)

        rot.set_wigner(r1)
        w1 = rot.wigner.clone()
        rot.set_wigner(r2)
        w2 = rot.wigner.clone()
        rot.set_wigner(r12)
        w12 = rot.wigner.clone()

        inv_perm = torch.argsort(rot.row_perm)
        d1 = w1.index_select(1, inv_perm)
        d2 = w2.index_select(1, inv_perm)
        d12 = w12.index_select(1, inv_perm)

        hom_err = float((d12 - torch.bmm(d1, d2)).abs().max().item())
        orth_err = float((torch.bmm(d1, d1.transpose(1, 2)) - torch.eye(16, dtype=torch.float64)).abs().max().item())
        self.assertLess(hom_err, 1e-13)
        self.assertLess(orth_err, 1e-13)

    def test_edge_frame_alignment(self) -> None:
        torch.manual_seed(33)
        vecs = torch.randn((50, 3), dtype=torch.float64)
        R = fast_init_edge_rot_mat(vecs)
        dets = torch.linalg.det(R)
        self.assertLess(float((dets - 1.0).abs().max().item()), 1e-13)
        unit_v = vecs / torch.linalg.vector_norm(vecs, dim=-1, keepdim=True)
        aligned = torch.bmm(R, unit_v.unsqueeze(-1)).squeeze(-1)
        target_y = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64).expand_as(aligned)
        self.assertLess(float((aligned - target_y).abs().max().item()), 1e-13)

    def test_fast_so3_linear_train_vs_eval_cache(self) -> None:
        torch.manual_seed(44)
        lin = FastSO3Linear(in_features=16, out_features=12, lmax=3, bias=True).double()
        x = torch.randn((8, 16, 16), dtype=torch.float64)
        lin.train()
        y_tr = lin(x)
        lin.eval()
        y_ev = lin(x)
        self.assertLess(float((y_tr - y_ev).abs().max().item()), 1e-14)


if __name__ == "__main__":
    unittest.main()
