"""Singularity-free polynomial Clebsch-Gordan SO(3) rotation and equivariant RMS normalization."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from e3nn import o3

from ._equiformer_base.so3 import CoefficientMappingModule


def fast_init_edge_rot_mat(edge_distance_vec: torch.Tensor) -> torch.Tensor:
    """Construct branchless 3D edge frame rotation matrices R in SO(3) aligning edge_vec with +y."""
    dist = torch.linalg.vector_norm(edge_distance_vec, dim=-1, keepdim=True).clamp_min(1e-8)
    norm_x = edge_distance_vec / dist

    use_z = norm_x[:, 0].abs() > 0.7
    ref_x = torch.zeros_like(norm_x)
    ref_x[:, 0] = 1.0
    ref_z = torch.zeros_like(norm_x)
    ref_z[:, 2] = 1.0
    ref = torch.where(use_z.unsqueeze(-1), ref_z, ref_x)

    norm_z = torch.linalg.cross(norm_x, ref, dim=-1)
    norm_z = norm_z / torch.linalg.vector_norm(norm_z, dim=-1, keepdim=True).clamp_min(1e-8)
    norm_y = -torch.linalg.cross(norm_x, norm_z, dim=-1)
    return torch.stack([norm_z, norm_x, norm_y], dim=1)


class FastSO3Rotation(nn.Module):
    """Polynomial Clebsch-Gordan real Wigner-D rotation for angular degrees l <= 3.

    Evaluates D^(2)(R) = C_2 (R kron R) C_2^T and D^(3)(R) = C_3 (R kron D^(2)) C_3^T
    directly from the 3x3 rotation matrix R via precomputed orthonormal intertwiners,
    avoiding Euler-angle inverse trigonometric singularities and host-device mask checks.
    """

    def __init__(self, lmax: int, mmax: int) -> None:
        super().__init__()
        if lmax > 3:
            raise ValueError(f"FastSO3Rotation supports lmax <= 3, got {lmax}")
        self.lmax = int(lmax)
        self.mmax = int(mmax)

        mapping_full = CoefficientMappingModule(lmax=self.lmax, mmax=self.lmax, use_rotate_inv_rescale=True)
        wigner_index_mask = mapping_full.coefficient_idx(self.lmax, self.mmax)
        wigner_inv_rescale = mapping_full.get_rotate_inv_rescale(self.lmax, self.mmax)

        mapping_m = CoefficientMappingModule(lmax=self.lmax, mmax=self.mmax, use_rotate_inv_rescale=False)
        to_m = mapping_m.to_m
        wigner_inv_rescale = torch.einsum("nia, ba -> nib", wigner_inv_rescale, to_m)

        wigner_index_to_m_array = torch.zeros(to_m.shape[0], (self.lmax + 1) ** 2)
        wigner_index_to_m_array[:, wigner_index_mask] = to_m
        row_perm = wigner_index_to_m_array.argmax(dim=1).long()

        self.register_buffer("row_perm", row_perm)
        self.register_buffer("wigner_inv_rescale", wigner_inv_rescale)

        if self.lmax >= 2:
            c2 = o3.wigner_3j(2, 1, 1, dtype=torch.float64) * math.sqrt(5.0)
            self.register_buffer("c2_left", c2.permute(1, 0, 2).reshape(3, 15).float())
            self.register_buffer("c2_right", c2.reshape(5, 9).t().contiguous().float())
            self.register_buffer("c2_left_f64", c2.permute(1, 0, 2).reshape(3, 15).contiguous())
            self.register_buffer("c2_right_f64", c2.reshape(5, 9).t().contiguous())

        if self.lmax >= 3:
            c3 = o3.wigner_3j(3, 1, 2, dtype=torch.float64) * math.sqrt(7.0)
            self.register_buffer("c3_left", c3.permute(1, 0, 2).reshape(3, 35).float())
            self.register_buffer("c3_right", c3.reshape(7, 15).t().contiguous().float())
            self.register_buffer("c3_left_f64", c3.permute(1, 0, 2).reshape(3, 35).contiguous())
            self.register_buffer("c3_right_f64", c3.reshape(7, 15).t().contiguous())

        self.wigner: Optional[torch.Tensor] = None
        self.wigner_inv: Optional[torch.Tensor] = None

    def _compute_d2(self, R: torch.Tensor) -> torch.Tensor:
        E = R.shape[0]
        if R.dtype == torch.float64:
            c2_l, c2_r = self.c2_left_f64, self.c2_right_f64
        else:
            c2_l, c2_r = self.c2_left.to(dtype=R.dtype), self.c2_right.to(dtype=R.dtype)
        Rt = R.transpose(1, 2)
        tmp = torch.matmul(Rt, c2_l).view(E, 3, 5, 3).permute(0, 2, 1, 3)
        tmp = torch.matmul(tmp, R.unsqueeze(1)).reshape(E, 5, 9)
        return torch.matmul(tmp, c2_r)

    def _compute_d3(self, R: torch.Tensor, D2: torch.Tensor) -> torch.Tensor:
        E = R.shape[0]
        if R.dtype == torch.float64:
            c3_l, c3_r = self.c3_left_f64, self.c3_right_f64
        else:
            c3_l, c3_r = self.c3_left.to(dtype=R.dtype), self.c3_right.to(dtype=R.dtype)
        Rt = R.transpose(1, 2)
        tmp = torch.matmul(Rt, c3_l).view(E, 3, 7, 5).permute(0, 2, 1, 3)
        tmp = torch.matmul(tmp, D2.unsqueeze(1)).reshape(E, 7, 15)
        return torch.matmul(tmp, c3_r)

    def set_wigner(self, rot_mat3x3: torch.Tensor) -> None:
        """Populate block-diagonal Wigner-D and inverse matrices in m-primary ordering."""
        E = rot_mat3x3.shape[0]
        dtype = rot_mat3x3.dtype
        size = (self.lmax + 1) ** 2
        W = rot_mat3x3.new_zeros((E, size, size))
        W[:, 0, 0] = 1.0
        if self.lmax >= 1:
            W[:, 1:4, 1:4] = rot_mat3x3
        if self.lmax >= 2:
            d2 = self._compute_d2(rot_mat3x3)
            W[:, 4:9, 4:9] = d2
        if self.lmax >= 3:
            d3 = self._compute_d3(rot_mat3x3, d2)
            W[:, 9:16, 9:16] = d3

        wigner = torch.index_select(W, dim=1, index=self.row_perm)
        wigner_inv = wigner.transpose(1, 2)
        if self.mmax < self.lmax:
            wigner_inv = wigner_inv * self.wigner_inv_rescale.to(dtype=dtype)
        self.wigner = wigner
        self.wigner_inv = wigner_inv.contiguous()

    def rotate(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.bmm(self.wigner, inputs)

    def rotate_inv(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.bmm(self.wigner_inv, inputs)


def _fast_eq_rms_norm_fn(
    x: torch.Tensor,
    ds: torch.Tensor,
    w_exp: torch.Tensor,
    bias_l0: torch.Tensor,
    eps: float,
    lmax: int,
) -> torch.Tensor:
    l0 = x.narrow(1, 0, 1)
    x_l0 = l0 - l0.mean(dim=2, keepdim=True)
    if lmax > 0:
        x_centered = torch.cat([x_l0, x.narrow(1, 1, x.shape[1] - 1)], dim=1)
    else:
        x_centered = x_l0
    rms_sq = (x_centered.square() * ds).sum(dim=1, keepdim=True).mean(dim=2, keepdim=True)
    inv_rms = torch.rsqrt(rms_sq + eps)
    out = x_centered * (inv_rms * w_exp)
    if lmax > 0:
        return torch.cat([out.narrow(1, 0, 1) + bias_l0, out.narrow(1, 1, out.shape[1] - 1)], dim=1)
    return out + bias_l0


class FastEquivariantRMSNorm(nn.Module):
    """Degree-balanced SO(3)-equivariant RMS normalization without per-degree Python loops."""

    def __init__(self, lmax: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.num_channels = int(num_channels)
        self.eps = float(eps)

        self.weight = nn.Parameter(torch.ones(self.lmax + 1, self.num_channels))
        self.bias_l0 = nn.Parameter(torch.zeros(1, 1, self.num_channels))

        expand_idx = []
        deg_scale = []
        for l in range(self.lmax + 1):
            length = 2 * l + 1
            expand_idx.extend([l] * length)
            deg_scale.extend([1.0 / (length * (self.lmax + 1))] * length)
        self.register_buffer("expand_idx", torch.tensor(expand_idx, dtype=torch.long))
        self.register_buffer("deg_scale", torch.tensor(deg_scale, dtype=torch.float32).view(1, -1, 1))
        self._eval_w_exp: dict = {}
        self.register_load_state_dict_post_hook(self._clear_cache_hook)

    @staticmethod
    def _clear_cache_hook(module: "FastEquivariantRMSNorm", _incompatible_keys) -> None:
        module._eval_w_exp.clear()

    def train(self, mode: bool = True) -> "FastEquivariantRMSNorm":
        self._eval_w_exp.clear()
        return super().train(mode)

    def _apply(self, fn):
        self._eval_w_exp.clear()
        return super()._apply(fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ds = self.deg_scale.to(dtype=x.dtype)
        if not self.training:
            k = (x.device, x.dtype)
            w_exp = self._eval_w_exp.get(k)
            if w_exp is None:
                w_exp = torch.index_select(self.weight, dim=0, index=self.expand_idx).unsqueeze(0).to(dtype=x.dtype).contiguous()
                self._eval_w_exp[k] = w_exp
        else:
            w_exp = torch.index_select(self.weight, dim=0, index=self.expand_idx).unsqueeze(0).to(dtype=x.dtype)
        return _fast_eq_rms_norm_fn(x, ds, w_exp, self.bias_l0.to(dtype=x.dtype), self.eps, self.lmax)
