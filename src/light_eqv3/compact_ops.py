"""Algebraically fused SE(3)/SO(2)-equivariant linear, radial, and grid operators."""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._equiformer_base.activation import (
    SeparableGateS2Activation_SwiGLU_Merge,
    add_dropout,
    check_activation_name,
    get_activation,
    has_scalars,
    prepare_activation_forward_param,
)
from ._equiformer_base.drop import EquivariantDropout, GraphDropPath
from ._equiformer_base.envelope import PolynomialEnvelope
from ._equiformer_base.layer_norm import get_normalization_layer
from ._equiformer_base.transformer_block import FeedForwardNetwork
from ._equiformer_base.utils import reduce_edge
from .fast_so3 import FastEquivariantRMSNorm


class FastRMSNorm1D(nn.Module):
    """Fused 1D RMSNorm preserving the exact input dtype."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.num_channels,), self.weight.to(dtype=x.dtype), self.eps)


def _smooth_leaky_relu(x: torch.Tensor, alpha: float) -> torch.Tensor:
    c1 = 0.5 * (1.0 + alpha)
    c2 = 0.5 * (1.0 - alpha)
    return x * (c1 + c2 * (2.0 * torch.sigmoid(x) - 1.0))


class FastSmoothLeakyReLU(nn.Module):
    def __init__(self, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.alpha = float(negative_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _smooth_leaky_relu(x, self.alpha)


class FastSO3Linear(nn.Module):
    """Batched-GEMM SO(3)-equivariant linear projection with identical state_dict keys to SO3Linear."""

    def __init__(self, in_features: int, out_features: int, lmax: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.lmax = int(lmax)

        self.weight = nn.Parameter(torch.randn((self.lmax + 1), self.out_features, self.in_features))
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        self.bias = nn.Parameter(torch.zeros(1, 1, self.out_features)) if bias else None

        expand_index = torch.zeros([(self.lmax + 1) ** 2], dtype=torch.long)
        for l in range(self.lmax + 1):
            expand_index[l ** 2 : l ** 2 + 2 * l + 1] = l
        self.register_buffer("expand_index", expand_index)
        self._eval_cache_map: dict = {}
        self.register_load_state_dict_post_hook(self._clear_cache_hook)

    @staticmethod
    def _clear_cache_hook(module: "FastSO3Linear", _incompatible_keys) -> None:
        module._eval_cache_map.clear()

    def train(self, mode: bool = True) -> "FastSO3Linear":
        self._eval_cache_map.clear()
        return super().train(mode)

    def _apply(self, fn):
        self._eval_cache_map.clear()
        return super()._apply(fn)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        m_dim = inputs.shape[1]
        if not self.training:
            k = (inputs.device, inputs.dtype)
            pair = self._eval_cache_map.get(k)
            if pair is None:
                we = torch.index_select(self.weight, 0, self.expand_index).transpose(1, 2).contiguous().to(dtype=inputs.dtype)
                bp = F.pad(self.bias.to(dtype=inputs.dtype), (0, 0, 0, m_dim - 1)).contiguous() if self.bias is not None else None
                pair = (we, bp)
                self._eval_cache_map[k] = pair
            out = torch.bmm(inputs.transpose(0, 1), pair[0]).transpose(0, 1)
            if pair[1] is not None:
                out = out + pair[1]
            return out

        we = torch.index_select(self.weight, 0, self.expand_index).transpose(1, 2).to(dtype=inputs.dtype)
        out = torch.bmm(inputs.transpose(0, 1), we).transpose(0, 1)
        if self.bias is not None:
            b = self.bias.to(dtype=inputs.dtype)
            out = torch.cat([out.narrow(1, 0, 1) + b, out.narrow(1, 1, m_dim - 1)], dim=1)
        return out


def _gate_s2_swiglu_merge(
    inputs: torch.Tensor,
    scalars: torch.Tensor,
    to_grid_mat: torch.Tensor,
    from_grid_mat: torch.Tensor,
) -> torch.Tensor:
    c2 = inputs.shape[2]
    sc = scalars.view(scalars.shape[0], 1, scalars.shape[-1])
    sc_s = sc.narrow(2, 0, c2)
    s1, s2 = sc_s.chunk(2, dim=-1)
    out_sc = F.silu(s1) * s2
    gate_sc = torch.sigmoid(sc.narrow(2, c2, sc.shape[2] - c2))

    x_grid = torch.matmul(to_grid_mat, inputs)
    g1, g2 = x_grid.chunk(2, dim=-1)
    out_vec = torch.matmul(from_grid_mat, g1 * g2) * gate_sc
    return torch.cat([out_vec.narrow(1, 0, 1) + out_sc, out_vec.narrow(1, 1, out_vec.shape[1] - 1)], dim=1)


class FastGateS2Activation(SeparableGateS2Activation_SwiGLU_Merge):
    """Matrix-multiply implementation of SeparableGateS2Activation_SwiGLU_Merge without in-place slice mutation."""

    def forward(self, inputs: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        if isinstance(self.grid_drop, nn.Identity):
            tg = self.so3_grid.to_grid_mat.to(dtype=inputs.dtype)
            fg = self.so3_grid.from_grid_mat.to(dtype=inputs.dtype)
            return _gate_s2_swiglu_merge(inputs, scalars.to(dtype=inputs.dtype), tg, fg)
        return super().forward(inputs, scalars)


class FastGraphSoftmax(nn.Module):
    """Native PyTorch scatter_reduce_ graph softmax with smooth distance envelope rescaling."""

    def __init__(self, eps: float = 1e-8, exp_dropout: float = 0.0, softcap: Optional[float] = None) -> None:
        super().__init__()
        self.eps = float(eps)
        self.exp_dropout = float(exp_dropout)
        self.dropout = nn.Dropout(self.exp_dropout) if self.exp_dropout > 0.0 else None
        self.softcap = float(softcap) if softcap is not None else None

    def forward(
        self,
        src: torch.Tensor,
        index: torch.Tensor,
        num_nodes: int,
        exp_rescale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.softcap is not None:
            src = torch.tanh(src / self.softcap) * self.softcap
        num_heads = src.shape[1]
        idx_exp = index.unsqueeze(1).expand(-1, num_heads)
        src_det = src.detach()
        if exp_rescale is not None:
            src_det = torch.where(exp_rescale > 0.0, src_det, src_det.new_full((), -1e9))
        src_max = src_det.new_full((num_nodes, num_heads), -1e9)
        src_max.scatter_reduce_(0, idx_exp, src_det, reduce="amax", include_self=True)
        src_shift = src - src_max.index_select(0, index)
        if exp_rescale is not None:
            src_shift = torch.where(exp_rescale > 0.0, src_shift, torch.zeros_like(src_shift))
        out = src_shift.exp()
        if exp_rescale is not None:
            out = out * exp_rescale.to(dtype=out.dtype)
        if self.dropout is not None:
            out = self.dropout(out)
        out_sum = out.new_full((num_nodes, num_heads), self.eps)
        out_sum.index_add_(0, index, out)
        return out / out_sum.index_select(0, index)


def _ffn_associative_grid(
    inputs: torch.Tensor,
    w_sg: torch.Tensor,
    b_sg: torch.Tensor,
    w1_bmm: torch.Tensor,
    b1_pad: torch.Tensor,
    to_grid_mat: torch.Tensor,
    from_grid_mat: torch.Tensor,
    w2_bmm: torch.Tensor,
    w2_l0: torch.Tensor,
    b2_l0: torch.Tensor,
    c_hid: int,
) -> torch.Tensor:
    x_l0 = inputs.narrow(1, 0, 1)
    sg = F.linear(x_l0, w_sg, b_sg)
    s1 = sg.narrow(2, 0, c_hid)
    s2 = sg.narrow(2, c_hid, c_hid)
    g_raw = sg.narrow(2, 2 * c_hid, c_hid)
    scalar_out = F.silu(s1) * s2
    gate_scalars = torch.sigmoid(g_raw)

    h1 = torch.bmm(inputs.transpose(0, 1), w1_bmm).transpose(0, 1) + b1_pad
    g_in = torch.matmul(to_grid_mat, h1)
    g1, g2 = g_in.chunk(2, dim=-1)
    g_act = (g1 * gate_scalars) * g2

    h2 = torch.matmul(from_grid_mat, g_act)
    out_vec = torch.bmm(h2.transpose(0, 1), w2_bmm).transpose(0, 1)
    sc_proj = F.linear(scalar_out, w2_l0, b2_l0)
    return torch.cat([out_vec.narrow(1, 0, 1) + sc_proj, out_vec.narrow(1, 1, out_vec.shape[1] - 1)], dim=1)


class FastFeedForwardNetwork(FeedForwardNetwork):
    """Weight-compatible FeedForwardNetwork implementing spherical-domain associative Grid-MLP collapse.

    Pulls the two pointwise channel linear layers across the S^2 quadrature synthesis/analysis
    transforms into the (lmax + 1)^2 spherical-harmonic subspace without approximation.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._can_fuse_grid = (
            bool(self.use_grid_mlp)
            and self.activation == "sep-merge_gates2_swiglu"
            and isinstance(self.grid_mlp.grid_drop, nn.Identity)
        )
        self._eval_cache: dict = {}
        self.register_load_state_dict_post_hook(self._clear_cache_hook)

    @staticmethod
    def _clear_cache_hook(module: "FastFeedForwardNetwork", _incompatible_keys) -> None:
        module._eval_cache.clear()

    def train(self, mode: bool = True) -> "FastFeedForwardNetwork":
        self._eval_cache.clear()
        return super().train(mode)

    def _apply(self, fn):
        self._eval_cache.clear()
        return super()._apply(fn)

    def _build_fused_tensors(self, dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        sc_lin = self.scalar_mlp[0].linear
        gt_lin = self.grid_mlp.gating_linear
        w_sg = torch.cat([sc_lin.weight, gt_lin.weight], dim=0).to(dtype=dtype)
        b_sg = torch.cat([sc_lin.bias, gt_lin.bias], dim=0).to(dtype=dtype)

        wg1 = self.grid_mlp.grid_linear_1.weight.to(dtype=dtype)
        ws1 = self.so3_linear_1.weight.to(dtype=dtype)
        bs1 = self.so3_linear_1.bias.to(dtype=dtype)
        w1_comp = torch.matmul(wg1.unsqueeze(0), ws1)
        w1_bmm = torch.index_select(w1_comp, 0, self.so3_linear_1.expand_index).transpose(1, 2).contiguous()
        b1_comp = F.linear(bs1, wg1)
        m_dim = int(self.so3_linear_1.expand_index.numel())
        b1_pad = F.pad(b1_comp, (0, 0, 0, m_dim - 1)).contiguous()

        wg2 = self.grid_mlp.grid_linear_2.weight.to(dtype=dtype)
        ws2 = self.so3_linear_2.weight.to(dtype=dtype)
        bs2 = self.so3_linear_2.bias.to(dtype=dtype).view(-1)
        w2_comp = torch.matmul(ws2, wg2.unsqueeze(0))
        w2_bmm = torch.index_select(w2_comp, 0, self.so3_linear_2.expand_index).transpose(1, 2).contiguous()

        tg = self.so3_grid.to_grid_mat.to(dtype=dtype)
        fg = self.so3_grid.from_grid_mat.to(dtype=dtype)
        return (w_sg, b_sg, w1_bmm, b1_pad, tg, fg, w2_bmm, ws2[0], bs2)

    def forward_uncollapsed(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the standard S^2 grid-domain MLP path for numerical equivalence tests."""
        return super().forward(inputs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self._can_fuse_grid:
            dt = torch.get_autocast_gpu_dtype() if (torch.is_autocast_enabled() and inputs.is_cuda) else inputs.dtype
            inp = inputs.to(dtype=dt)
            if not self.training:
                k = (inp.device, dt)
                tensors = self._eval_cache.get(k)
                if tensors is None:
                    tensors = self._build_fused_tensors(dt)
                    self._eval_cache[k] = tensors
            else:
                tensors = self._build_fused_tensors(dt)
            return _ffn_associative_grid(
                inp,
                tensors[0], tensors[1], tensors[2], tensors[3],
                tensors[4], tensors[5], tensors[6], tensors[7], tensors[8],
                self.num_hidden_channels,
            )
        return super().forward(inputs)


class LowRankRadialFunction(nn.Module):
    """Edge radial MLP with optional low-rank factorization on the final projection layer."""

    def __init__(
        self,
        channels_list: List[int],
        lmax: int,
        mmax: int,
        use_rad_l_parametrization: bool = True,
        use_expand: bool = True,
        radial_rank_ratio: float = 0.5,
        min_rank: int = 16,
    ) -> None:
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.use_rad_l_parametrization = use_rad_l_parametrization
        self.use_expand = use_expand
        self.radial_rank_ratio = float(radial_rank_ratio)

        modules: List[nn.Module] = []
        in_ch = channels_list[0]
        for i in range(1, len(channels_list)):
            out_ch = channels_list[i]
            is_last = i == len(channels_list) - 1
            if is_last and 0.0 < self.radial_rank_ratio < 1.0:
                rank = max(min_rank, int(round(min(in_ch, out_ch) * self.radial_rank_ratio)))
                if rank * (in_ch + out_ch) < in_ch * out_ch:
                    modules.append(nn.Linear(in_ch, rank, bias=False))
                    modules.append(nn.Linear(rank, out_ch, bias=True))
                else:
                    modules.append(nn.Linear(in_ch, out_ch, bias=True))
            else:
                modules.append(nn.Linear(in_ch, out_ch, bias=True))
            in_ch = out_ch
            if not is_last:
                modules.append(nn.LayerNorm(out_ch))
                modules.append(nn.SiLU())

        self.net = nn.Sequential(*modules)

        if self.use_expand:
            if not self.use_rad_l_parametrization:
                expand_index = []
                offset = 0
                for m in range(self.mmax + 1):
                    idx = torch.arange(self.lmax + 1 - m) + offset
                    expand_index.append(idx)
                    if m > 0:
                        expand_index.append(idx)
                    offset += len(idx)
                self.register_buffer("expand_index", torch.cat(expand_index, dim=0).long())
                self.num_m_components = offset
                assert channels_list[-1] % self.num_m_components == 0
            else:
                assert self.lmax == self.mmax
                expand_index = torch.zeros(((self.lmax + 1) ** 2,), dtype=torch.long)
                start = 0
                for l in range(self.lmax + 1):
                    length = 2 * l + 1
                    expand_index[start : start + length] = l
                    start += length
                self.register_buffer("expand_index", expand_index)
                assert channels_list[-1] % (self.lmax + 1) == 0

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        out = self.net(inputs)
        if self.use_expand:
            if not self.use_rad_l_parametrization:
                out = out.view(out.shape[0], self.num_m_components, -1)
            else:
                out = out.view(out.shape[0], self.lmax + 1, -1)
            out = torch.index_select(out, dim=1, index=self.expand_index)
        return out


class CompactSO2MLinear(nn.Module):
    """SO(2)-equivariant complex-structured linear layer for magnetic order m > 0."""

    def __init__(
        self,
        m: int,
        num_in_channels: int,
        num_out_channels: int,
        lmax: int,
        mmax: int,
        so2_rank_ratio: float = 1.0,
        use_path_gates: bool = False,
        min_rank: int = 8,
    ) -> None:
        super().__init__()
        self.m = m
        self.num_in_channels = num_in_channels
        self.num_out_channels = num_out_channels
        self.lmax = lmax
        self.mmax = mmax
        self.num_m_components = self.lmax - self.m + 1
        assert self.num_m_components > 0

        self.in_features = self.num_m_components * self.num_in_channels
        self.out_features = self.num_m_components * self.num_out_channels
        self.so2_rank_ratio = float(so2_rank_ratio)
        self.use_path_gates = bool(use_path_gates)

        self.use_low_rank = False
        self.rank = None
        if 0.0 < self.so2_rank_ratio < 1.0:
            if not self.use_path_gates:
                rank = max(min_rank, int(round(min(self.in_features, self.out_features) * self.so2_rank_ratio)))
                if rank * (self.in_features + 2 * self.out_features) < 2 * self.in_features * self.out_features:
                    self.use_low_rank = True
                    self.rank = rank
                    self.fc_down = nn.Linear(self.in_features, rank, bias=False)
                    self.fc_up = nn.Linear(rank, 2 * self.out_features, bias=False)
                    self.fc_up.weight.data.mul_(1.0 / math.sqrt(2.0))
            else:
                r_per_l = max(8, int(round(min(self.num_in_channels, self.num_out_channels) * self.so2_rank_ratio)))
                down_params = self.num_m_components * self.num_in_channels * r_per_l
                up_params = 2 * self.num_m_components * self.num_out_channels * self.num_m_components * r_per_l
                dense_params = 2 * self.out_features * self.in_features
                if down_params + up_params < dense_params:
                    self.use_low_rank = True
                    self.rank = r_per_l
                    self.down_weight = nn.Parameter(torch.empty(self.num_m_components, r_per_l, self.num_in_channels))
                    nn.init.uniform_(self.down_weight, -1.0 / math.sqrt(self.num_in_channels), 1.0 / math.sqrt(self.num_in_channels))
                    self.fc = nn.Linear(self.num_m_components * r_per_l, 2 * self.out_features, bias=False)
                    self.fc.weight.data.mul_(1.0 / math.sqrt(2.0))

        if not self.use_low_rank:
            self.fc = nn.Linear(self.in_features, 2 * self.out_features, bias=False)
            self.fc.weight.data.mul_(1.0 / math.sqrt(2.0))

        if self.use_path_gates:
            self.path_gates = nn.Parameter(torch.ones(self.num_m_components, self.num_m_components))
            self.register_buffer("path_mask", torch.ones(self.num_m_components, self.num_m_components))
            self.block_rank_ratio = self.so2_rank_ratio
        else:
            self.path_gates = None
            self.register_buffer("path_mask", None)

    def _effective_weight(self) -> torch.Tensor:
        w = self.fc.weight
        if self.path_gates is None:
            return w
        eff_g = self.path_gates * self.path_mask
        in_ch = self.rank if (self.use_low_rank and self.use_path_gates) else self.num_in_channels
        g_exp = eff_g[None, :, None, :, None]
        w_view = w.view(2, self.num_m_components, self.num_out_channels, self.num_m_components, in_ch)
        return (w_view * g_exp).reshape(2 * self.out_features, self.num_m_components * in_ch)

    def dense_2x2_block(self, dtype: torch.dtype) -> torch.Tensor:
        """Assemble the real skew-symmetric 2x2 block [[W_r, -W_i], [W_i, W_r]]."""
        if self.use_low_rank and not self.use_path_gates:
            w_full = torch.matmul(self.fc_up.weight.to(dtype=dtype), self.fc_down.weight.to(dtype=dtype))
        elif self.use_low_rank and self.use_path_gates:
            m_c = self.num_m_components
            dw = self.down_weight.to(dtype=dtype)
            dw_blk = dw.new_zeros((m_c, self.rank, m_c, self.num_in_channels))
            idx = torch.arange(m_c, device=dw.device)
            dw_blk[idx, :, idx, :] = dw
            w_full = torch.matmul(
                self._effective_weight().to(dtype=dtype),
                dw_blk.reshape(m_c * self.rank, self.in_features),
            )
        else:
            w_full = self._effective_weight().to(dtype=dtype)

        w_r = w_full.narrow(0, 0, self.out_features)
        w_i = w_full.narrow(0, self.out_features, self.out_features)
        top = torch.cat([w_r, -w_i], dim=1)
        bot = torch.cat([w_i, w_r], dim=1)
        return torch.cat([top, bot], dim=0)

    def forward(self, x_m: torch.Tensor, concat_outputs: bool = True):
        if self.use_low_rank and not self.use_path_gates:
            y = self.fc_up(self.fc_down(x_m))
        elif self.use_low_rank and self.use_path_gates:
            E = x_m.shape[0]
            x_view = x_m.view(E, 2, self.num_m_components, self.num_in_channels)
            h = torch.einsum("ebmc,mrc->ebmr", x_view, self.down_weight).reshape(E, 2, self.num_m_components * self.rank)
            y = F.linear(h, self._effective_weight(), None)
        elif self.path_gates is not None:
            y = F.linear(x_m, self._effective_weight(), None)
        else:
            y = self.fc(x_m)

        x_r = y.narrow(2, 0, self.out_features)
        x_i = y.narrow(2, self.out_features, self.out_features)
        x_m_r = x_r.narrow(1, 0, 1) - x_i.narrow(1, 1, 1)
        x_m_i = x_r.narrow(1, 1, 1) + x_i.narrow(1, 0, 1)
        x_out = (x_m_r, x_m_i)
        if concat_outputs:
            x_out = torch.cat(x_out, dim=1)
        return x_out


class CompactSO2Linear(nn.Module):
    """Block-diagonal SO(2) linear operator collapsing orders m = 0..mmax into a single GEMM at inference."""

    def __init__(
        self,
        num_in_channels: int,
        num_out_channels: int,
        lmax: int,
        mmax: int,
        extra_m0_out_channels: Optional[int] = None,
        so2_rank_ratio: float = 1.0,
        use_path_gates: bool = False,
    ) -> None:
        super().__init__()
        self.num_in_channels = num_in_channels
        self.num_out_channels = num_out_channels
        self.lmax = lmax
        self.mmax = mmax
        self.extra_m0_out_channels = extra_m0_out_channels
        self.so2_rank_ratio = float(so2_rank_ratio)
        self.use_path_gates = bool(use_path_gates)

        self.num_m0_components = self.lmax + 1
        self.total_m_components = self.num_m0_components + sum(2 * (self.lmax + 1 - m) for m in range(1, self.mmax + 1))
        num_in_m0 = self.num_m0_components * self.num_in_channels
        num_out_m0_main = self.num_m0_components * self.num_out_channels
        if self.extra_m0_out_channels is not None:
            self.num_channels_m0_list = [self.extra_m0_out_channels, num_out_m0_main]
            num_out_m0_total = num_out_m0_main + self.extra_m0_out_channels
        else:
            self.num_channels_m0_list = None
            num_out_m0_total = num_out_m0_main

        self.fc_m0 = nn.Linear(num_in_m0, num_out_m0_total)
        if self.use_path_gates:
            self.m0_path_gates = nn.Parameter(torch.ones(self.num_m0_components, self.num_m0_components))
            self.register_buffer("m0_path_mask", torch.ones(self.num_m0_components, self.num_m0_components))
        else:
            self.m0_path_gates = None
            self.register_buffer("m0_path_mask", None)

        self.so2_m_linear = nn.ModuleList([
            CompactSO2MLinear(
                m=m,
                num_in_channels=self.num_in_channels,
                num_out_channels=self.num_out_channels,
                lmax=self.lmax,
                mmax=self.mmax,
                so2_rank_ratio=self.so2_rank_ratio,
                use_path_gates=self.use_path_gates,
            )
            for m in range(1, self.mmax + 1)
        ])
        self._eval_fused_wb: dict = {}
        self.register_load_state_dict_post_hook(self._clear_cache_hook)

    @staticmethod
    def _clear_cache_hook(module: "CompactSO2Linear", _incompatible_keys) -> None:
        module._eval_fused_wb.clear()

    def train(self, mode: bool = True) -> "CompactSO2Linear":
        self._eval_fused_wb.clear()
        return super().train(mode)

    def _apply(self, fn):
        self._eval_fused_wb.clear()
        return super()._apply(fn)

    def path_l1_penalty(self) -> torch.Tensor:
        device = self.fc_m0.weight.device
        total = torch.zeros((), device=device, dtype=self.fc_m0.weight.dtype)
        if self.m0_path_gates is not None:
            off_diag = 1.0 - torch.eye(self.num_m0_components, device=device, dtype=self.fc_m0.weight.dtype)
            total = total + (self.m0_path_gates * self.m0_path_mask * off_diag).abs().mean()
        for mod in self.so2_m_linear:
            if mod.path_gates is not None:
                m_c = mod.num_m_components
                off_diag = 1.0 - torch.eye(m_c, device=device, dtype=self.fc_m0.weight.dtype)
                total = total + (mod.path_gates * mod.path_mask * off_diag).abs().mean()
        return total

    def get_path_gate_stats(self) -> Dict[str, object]:
        total_paths = 0
        active_paths = 0
        if self.m0_path_mask is not None:
            total_paths += int(self.m0_path_mask.numel())
            active_paths += int((self.m0_path_mask > 0.5).sum().item())
        for mod in self.so2_m_linear:
            if mod.path_mask is not None:
                total_paths += int(mod.path_mask.numel())
                active_paths += int((mod.path_mask > 0.5).sum().item())
        return {
            "total_gated_paths": total_paths,
            "active_gated_paths": active_paths,
            "pruned_ratio": 1.0 - (active_paths / max(1, total_paths)) if total_paths else 0.0,
        }

    @torch.no_grad()
    def prune_off_diagonal_paths(self, threshold: float) -> Tuple[int, int]:
        self._eval_fused_wb.clear()
        pruned = 0
        total = 0
        if self.m0_path_gates is not None:
            eye = torch.eye(self.num_m0_components, device=self.m0_path_mask.device, dtype=torch.bool)
            keep = eye | (self.m0_path_gates.abs() >= threshold)
            self.m0_path_mask.copy_(keep.to(self.m0_path_mask.dtype))
            total += int(keep.numel())
            pruned += int((~keep).sum().item())
        for mod in self.so2_m_linear:
            if mod.path_gates is not None:
                eye = torch.eye(mod.num_m_components, device=mod.path_mask.device, dtype=torch.bool)
                keep = eye | (mod.path_gates.abs() >= threshold)
                mod.path_mask.copy_(keep.to(mod.path_mask.dtype))
                total += int(keep.numel())
                pruned += int((~keep).sum().item())
        return pruned, total

    def _effective_m0_weight(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.fc_m0.weight.to(dtype=dtype)
        if self.m0_path_gates is None:
            return w
        eff_g = (self.m0_path_gates * self.m0_path_mask).to(dtype=dtype)
        if self.extra_m0_out_channels is not None:
            w_extra = w[: self.extra_m0_out_channels]
            w_main = w[self.extra_m0_out_channels :].view(
                self.num_m0_components, self.num_out_channels, self.num_m0_components, self.num_in_channels
            )
            w_main = (w_main * eff_g[:, None, :, None]).reshape(-1, w.shape[1])
            return torch.cat([w_extra, w_main], dim=0)
        w_main = w.view(self.num_m0_components, self.num_out_channels, self.num_m0_components, self.num_in_channels)
        return (w_main * eff_g[:, None, :, None]).reshape(w.shape)

    def _build_fused_wb(self, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        extra = self.extra_m0_out_channels or 0
        total_in = self.total_m_components * self.num_in_channels
        total_out = extra + self.total_m_components * self.num_out_channels

        w_m0 = self._effective_m0_weight(dtype)
        b_m0 = self.fc_m0.bias.to(dtype=dtype)

        rows: List[torch.Tensor] = []
        r_m0 = w_m0.shape[0]
        c_m0 = w_m0.shape[1]
        rows.append(F.pad(w_m0, (0, total_in - c_m0)))

        c_off = c_m0
        for mod in self.so2_m_linear:
            blk = mod.dense_2x2_block(dtype)
            c_w = blk.shape[1]
            rows.append(F.pad(blk, (c_off, total_in - c_off - c_w)))
            c_off += c_w

        w_fused = torch.cat(rows, dim=0).contiguous()
        b_fused = F.pad(b_m0, (0, total_out - r_m0)).contiguous()
        return w_fused, b_fused

    def forward_per_m(self, x: torch.Tensor):
        """Evaluate per-order m = 0..mmax branches separately for equivalence tests and large batches."""
        num_edges = x.shape[0]
        dt = torch.get_autocast_gpu_dtype() if (torch.is_autocast_enabled() and x.is_cuda) else x.dtype
        outputs = []
        x_m0 = F.linear(
            x.narrow(1, 0, self.num_m0_components).to(dtype=dt).reshape(num_edges, -1),
            self._effective_m0_weight(dt),
            self.fc_m0.bias.to(dtype=dt),
        )
        x_m0_extra = None
        if self.extra_m0_out_channels is not None:
            x_m0_extra, x_m0 = torch.split(x_m0, self.num_channels_m0_list, dim=1)
        outputs.append(x_m0.view(num_edges, -1, self.num_out_channels))
        offset = self.num_m0_components
        for m in range(1, self.mmax + 1):
            span = 2 * (self.lmax + 1 - m)
            blk = self.so2_m_linear[m - 1].dense_2x2_block(dt)
            ym = F.linear(x.narrow(1, offset, span).to(dtype=dt).reshape(num_edges, -1), blk, None)
            outputs.append(ym.view(num_edges, span, self.num_out_channels))
            offset += span
        out = torch.cat(outputs, dim=1)
        if self.extra_m0_out_channels is not None:
            return out, x_m0_extra
        return out

    def forward(self, x: torch.Tensor):
        num_edges = x.shape[0]
        dt = torch.get_autocast_gpu_dtype() if (torch.is_autocast_enabled() and x.is_cuda) else x.dtype
        x_flat = x.to(dtype=dt).reshape(num_edges, -1)

        if not self.training:
            k = (x.device, dt)
            pair = self._eval_fused_wb.get(k)
            if pair is None:
                pair = self._build_fused_wb(dt)
                self._eval_fused_wb[k] = pair
            w_f, b_f = pair
            y_all = F.linear(x_flat, w_f, b_f)
        elif num_edges <= 1536:
            w_f, b_f = self._build_fused_wb(dt)
            y_all = F.linear(x_flat, w_f, b_f)
        else:
            return self.forward_per_m(x)

        if self.extra_m0_out_channels is not None:
            extra = self.extra_m0_out_channels
            x_m0_extra = y_all.narrow(1, 0, extra)
            out = y_all.narrow(1, extra, y_all.shape[1] - extra).view(num_edges, self.total_m_components, self.num_out_channels)
            return out, x_m0_extra
        return y_all.view(num_edges, self.total_m_components, self.num_out_channels)


class LightEquivariantGraphAttention(nn.Module):
    """SE(3)-equivariant graph attention using CompactSO2Linear, FastSO3Linear, and FastGraphSoftmax."""

    def __init__(
        self,
        num_in_channels: int,
        num_hidden_channels: int,
        num_heads: int,
        attn_alpha_channels: int,
        attn_value_channels: int,
        num_out_channels: int,
        lmax: int,
        mmax: int,
        so3_rotation,
        grid_resolution_list: List[int],
        max_num_elements: int,
        edge_channels_list: List[int],
        use_atom_edge_embedding: bool = True,
        activation: str = "sep-merge_gates2_swiglu",
        use_attn_renorm: bool = True,
        use_add_merge: bool = True,
        use_rad_l_parametrization: bool = True,
        softcap: Optional[float] = None,
        eps: float = 1e-8,
        alpha_drop: float = 0.0,
        attn_mask_rate: float = 0.0,
        attn_weights_drop: float = 0.0,
        value_drop: float = 0.0,
        radial_rank_ratio: float = 0.5,
        so2_rank_ratio: float = 0.75,
        use_path_gates: bool = True,
        local_cutoff: Optional[float] = None,
        global_cutoff: float = 5.0,
    ) -> None:
        super().__init__()
        self.num_in_channels = num_in_channels
        self.num_hidden_channels = num_hidden_channels
        self.num_heads = num_heads
        self.attn_alpha_channels = attn_alpha_channels
        self.attn_value_channels = attn_value_channels
        self.num_out_channels = num_out_channels
        self.lmax = lmax
        self.mmax = mmax
        self.so3_rotation = so3_rotation
        self.grid_resolution_list = grid_resolution_list
        self.max_num_elements = max_num_elements
        self.edge_channels_list = copy.deepcopy(edge_channels_list)
        self.use_atom_edge_embedding = use_atom_edge_embedding
        self.activation = activation
        self.use_attn_renorm = use_attn_renorm
        self.use_add_merge = use_add_merge
        self.use_rad_l_parametrization = use_rad_l_parametrization
        self.softcap = softcap
        self.eps = eps

        self.global_cutoff = float(global_cutoff)
        self.local_cutoff = float(local_cutoff) if local_cutoff is not None else None
        if self.local_cutoff is not None and self.local_cutoff < self.global_cutoff - 1e-6:
            self.local_envelope = PolynomialEnvelope(cutoff=self.local_cutoff, exponent=5)
        else:
            self.local_envelope = None

        if self.use_atom_edge_embedding:
            self.source_embedding = nn.Embedding(self.max_num_elements, self.edge_channels_list[-1])
            self.target_embedding = nn.Embedding(self.max_num_elements, self.edge_channels_list[-1])
            nn.init.uniform_(self.source_embedding.weight.data, -0.001, 0.001)
            nn.init.uniform_(self.target_embedding.weight.data, -0.001, 0.001)
            self.edge_channels_list[0] = self.edge_channels_list[0] + 2 * self.edge_channels_list[-1]
        else:
            self.source_embedding, self.target_embedding = None, None

        if not self.use_add_merge:
            if self.use_rad_l_parametrization:
                self.edge_channels_list.append(self.num_in_channels * (self.lmax + 1) * 2)
            else:
                num_rad_out = sum(self.lmax + 1 - m for m in range(self.mmax + 1)) * self.num_in_channels * 2
                self.edge_channels_list.append(num_rad_out)
            self.rad_func = LowRankRadialFunction(
                self.edge_channels_list,
                lmax=self.lmax,
                mmax=(self.lmax if self.use_rad_l_parametrization else self.mmax),
                use_rad_l_parametrization=self.use_rad_l_parametrization,
                use_expand=True,
                radial_rank_ratio=radial_rank_ratio,
            )
        else:
            assert self.use_rad_l_parametrization
            self.edge_channels_list.append(self.num_in_channels * (self.lmax + 1) * 2)
            self.rad_func = LowRankRadialFunction(
                self.edge_channels_list,
                lmax=self.lmax,
                mmax=self.lmax,
                use_rad_l_parametrization=True,
                use_expand=True,
                radial_rank_ratio=radial_rank_ratio,
            )
            self.rad_func.net[-1].weight.data.mul_(1.0 / math.sqrt(2.0))

        check_activation_name(self.activation)
        if ("swiglu" in self.activation) or ("square" in self.activation):
            self.num_hidden_channels = self.num_hidden_channels * 2
            self.use_swiglu = True
        else:
            self.use_swiglu = False

        extra_m0 = self.num_heads * self.attn_alpha_channels
        if has_scalars(self.activation):
            self.split_m0_channels_list = [extra_m0]
            if "sep-merge_gates2_swiglu" in self.activation:
                temp = self.num_hidden_channels + (self.num_hidden_channels // 2)
                extra_m0 += temp
                self.split_m0_channels_list.append(temp)
            elif "sep" in self.activation:
                extra_m0 += self.num_hidden_channels
                self.split_m0_channels_list.append(self.num_hidden_channels)
            elif "gate" in self.activation:
                temp = self.lmax * self.num_hidden_channels
                extra_m0 += temp
                self.split_m0_channels_list.append(temp)
            else:
                raise ValueError(f"Unsupported activation: {self.activation}")

        self.so2_linear_1 = CompactSO2Linear(
            num_in_channels=(self.num_in_channels if self.use_add_merge else 2 * self.num_in_channels),
            num_out_channels=self.num_hidden_channels,
            lmax=self.lmax,
            mmax=self.mmax,
            extra_m0_out_channels=extra_m0,
            so2_rank_ratio=so2_rank_ratio,
            use_path_gates=use_path_gates,
        )

        self.alpha_norm = nn.LayerNorm(self.attn_alpha_channels) if self.use_attn_renorm else nn.Identity()
        self.alpha_act = nn.SiLU() if alpha_drop != 0.0 else FastSmoothLeakyReLU()
        self.alpha_dropout = nn.Dropout(alpha_drop) if alpha_drop != 0.0 else nn.Identity()
        self.alpha_dot = nn.Parameter(torch.randn(self.num_heads, self.attn_alpha_channels))
        std = 1.0 / math.sqrt(self.attn_alpha_channels)
        nn.init.uniform_(self.alpha_dot, -std, std)
        self.attn_softmax = FastGraphSoftmax(eps=self.eps, exp_dropout=attn_mask_rate, softcap=self.softcap)
        self.attn_weights_dropout = nn.Dropout(attn_weights_drop) if attn_weights_drop != 0.0 else nn.Identity()

        if self.activation == "sep-merge_gates2_swiglu":
            self.act = FastGateS2Activation(
                lmax=self.lmax,
                mmax=self.mmax,
                grid_resolution_list=self.grid_resolution_list,
                use_m_primary=True,
            )
        else:
            self.act = get_activation(
                act_name=self.activation,
                lmax=self.lmax,
                mmax=self.mmax,
                grid_resolution_list=self.grid_resolution_list,
                use_m_primary=True,
            )
        if value_drop != 0.0:
            add_dropout(self.act, value_drop)

        self.so2_linear_2 = CompactSO2Linear(
            num_in_channels=(self.num_hidden_channels // 2 if self.use_swiglu else self.num_hidden_channels),
            num_out_channels=self.num_heads * self.attn_value_channels,
            lmax=self.lmax,
            mmax=self.mmax,
            extra_m0_out_channels=None,
            so2_rank_ratio=so2_rank_ratio,
            use_path_gates=use_path_gates,
        )
        if "-merge" in self.activation:
            temp = self.so2_linear_2.num_in_channels
            self.so2_linear_2.fc_m0.weight.data[0:temp, :].mul_(1.0 / math.sqrt(2.0))

        self.proj = FastSO3Linear(self.num_heads * self.attn_value_channels, self.num_out_channels, lmax=self.lmax)

    def _rotate_edges(
        self,
        x_message: torch.Tensor,
        active_idx: Optional[torch.Tensor],
        wigner_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if wigner_override is not None:
            return torch.bmm(wigner_override, x_message)
        if active_idx is None:
            return self.so3_rotation.rotate(x_message)
        return torch.bmm(self.so3_rotation.wigner[active_idx], x_message)

    def _rotate_inv_edges(
        self,
        x_message: torch.Tensor,
        active_idx: Optional[torch.Tensor],
        wigner_inv_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if wigner_inv_override is not None:
            return torch.bmm(wigner_inv_override, x_message)
        if active_idx is None:
            return self.so3_rotation.rotate_inv(x_message)
        return torch.bmm(self.so3_rotation.wigner_inv[active_idx], x_message)

    def forward(
        self,
        x: torch.Tensor,
        source_atomic_numbers: torch.Tensor,
        target_atomic_numbers: torch.Tensor,
        edge_distance_rbf: torch.Tensor,
        edge_index: torch.Tensor,
        edge_envelope_weight: Optional[torch.Tensor] = None,
        raw_edge_distance: Optional[torch.Tensor] = None,
        local_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        num_nodes = x.shape[0]
        active_idx: Optional[torch.Tensor] = None
        wigner_override: Optional[torch.Tensor] = None
        wigner_inv_override: Optional[torch.Tensor] = None

        if local_ctx is not None:
            if "only_env" in local_ctx:
                edge_envelope_weight = local_ctx["only_env"]
            else:
                if local_ctx["edge_index"].shape[1] == 0:
                    return torch.zeros_like(x)
                edge_index = local_ctx["edge_index"]
                source_atomic_numbers = local_ctx["src_z"]
                target_atomic_numbers = local_ctx["dst_z"]
                edge_distance_rbf = local_ctx["edge_rbf"]
                edge_envelope_weight = local_ctx["edge_env"]
                wigner_override = local_ctx["wigner"]
                wigner_inv_override = local_ctx["wigner_inv"]
        elif self.local_envelope is not None and raw_edge_distance is not None:
            if raw_edge_distance.shape[0] <= 2048:
                edge_envelope_weight = self.local_envelope(raw_edge_distance).to(dtype=edge_distance_rbf.dtype)
            else:
                mask = raw_edge_distance < self.local_cutoff
                active_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                if active_idx.numel() == 0:
                    return torch.zeros_like(x)
                edge_index = edge_index[:, active_idx]
                source_atomic_numbers = source_atomic_numbers[active_idx]
                target_atomic_numbers = target_atomic_numbers[active_idx]
                edge_distance_rbf = edge_distance_rbf[active_idx]
                edge_envelope_weight = self.local_envelope(raw_edge_distance[active_idx]).to(dtype=edge_distance_rbf.dtype)

        if self.use_atom_edge_embedding:
            src_emb = self.source_embedding(source_atomic_numbers).to(dtype=edge_distance_rbf.dtype)
            dst_emb = self.target_embedding(target_atomic_numbers).to(dtype=edge_distance_rbf.dtype)
            x_edge = torch.cat((edge_distance_rbf, src_emb, dst_emb), dim=1)
        else:
            x_edge = edge_distance_rbf

        x_edge_weight = self.rad_func(x_edge)

        x = x.to(x_edge_weight.dtype)
        x_source = torch.index_select(x, index=edge_index[0], dim=0)
        x_target = torch.index_select(x, index=edge_index[1], dim=0)

        if not self.use_add_merge:
            x_message = torch.cat((x_source, x_target), dim=2)
            if self.use_rad_l_parametrization:
                x_message = x_message * x_edge_weight
                x_message = self._rotate_edges(x_message, active_idx, wigner_override)
            else:
                x_message = self._rotate_edges(x_message, active_idx, wigner_override)
                x_message = x_message * x_edge_weight
        else:
            w_src = x_edge_weight.narrow(2, 0, self.num_in_channels)
            w_dst = x_edge_weight.narrow(2, self.num_in_channels, self.num_in_channels)
            x_message = x_source * w_src + x_target * w_dst
            x_message = self._rotate_edges(x_message, active_idx, wigner_override)

        x_message, x_m0_extra = self.so2_linear_1(x_message)

        if has_scalars(self.activation):
            x_alpha = x_m0_extra.narrow(1, 0, self.split_m0_channels_list[0])
            x_scalar = x_m0_extra.narrow(1, self.split_m0_channels_list[0], self.split_m0_channels_list[1])
        else:
            x_alpha = x_m0_extra
            x_scalar = None

        act_input = prepare_activation_forward_param(
            act_name=self.activation,
            inputs=x_message,
            scalars=x_scalar,
        )
        x_message = self.act(**act_input)
        x_message = self.so2_linear_2(x_message)

        x_alpha = x_alpha.view(-1, self.num_heads, self.attn_alpha_channels)
        x_alpha = self.alpha_dropout(self.alpha_act(self.alpha_norm(x_alpha)))
        alpha = (x_alpha * self.alpha_dot.unsqueeze(0).to(dtype=x_alpha.dtype)).sum(dim=-1)
        alpha = self.attn_softmax(alpha, edge_index[1], num_nodes=num_nodes, exp_rescale=edge_envelope_weight)
        if edge_envelope_weight is not None:
            alpha = alpha * edge_envelope_weight.to(dtype=alpha.dtype)
        alpha = self.attn_weights_dropout(alpha.view(alpha.shape[0], 1, self.num_heads, 1)).to(dtype=x_message.dtype)

        attn = x_message.view(x_message.shape[0], x_message.shape[1], self.num_heads, self.attn_value_channels)
        x_message = (attn * alpha).view(x_message.shape[0], x_message.shape[1], self.num_heads * self.attn_value_channels)
        x_message = self._rotate_inv_edges(x_message, active_idx, wigner_inv_override)

        x_message = reduce_edge(
            inputs=x_message,
            edge_index=edge_index[1],
            output_shape=(num_nodes, x_message.shape[1], x_message.shape[2]),
        )
        return self.proj(x_message)


class LightTransBlockV3(nn.Module):
    """Equivariant Transformer block combining LightEquivariantGraphAttention and FastFeedForwardNetwork."""

    def __init__(
        self,
        num_in_channels: int,
        attn_hidden_channels: int,
        num_heads: int,
        attn_alpha_channels: int,
        attn_value_channels: int,
        ffn_hidden_channels: int,
        num_out_channels: int,
        lmax: int,
        mmax: int,
        so3_rotation,
        attn_grid_resolution_list: List[int],
        ffn_grid_resolution_list: List[int],
        max_num_elements: int,
        edge_channels_list: List[int],
        use_atom_edge_embedding: bool = True,
        attn_activation: str = "sep-merge_gates2_swiglu",
        use_attn_renorm: bool = True,
        use_add_merge: bool = True,
        use_rad_l_parametrization: bool = True,
        softcap: Optional[float] = None,
        attn_eps: float = 1e-8,
        ffn_activation: str = "sep-merge_gates2_swiglu",
        use_grid_mlp: bool = True,
        norm_type: str = "merge_layer_norm",
        alpha_drop: float = 0.0,
        attn_mask_rate: float = 0.0,
        attn_weights_drop: float = 0.0,
        value_drop: float = 0.0,
        drop_path_rate: float = 0.0,
        proj_drop: float = 0.0,
        ffn_drop: float = 0.0,
        radial_rank_ratio: float = 0.5,
        so2_rank_ratio: float = 0.75,
        use_path_gates: bool = True,
        local_cutoff: Optional[float] = None,
        global_cutoff: float = 5.0,
    ) -> None:
        super().__init__()
        if norm_type == "fast_rms_norm":
            self.norm_1 = FastEquivariantRMSNorm(lmax=lmax, num_channels=num_in_channels)
        else:
            self.norm_1 = get_normalization_layer(norm_type, lmax=lmax, num_channels=num_in_channels)
        self.ga = LightEquivariantGraphAttention(
            num_in_channels=num_in_channels,
            num_hidden_channels=attn_hidden_channels,
            num_heads=num_heads,
            attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels,
            num_out_channels=num_in_channels,
            lmax=lmax,
            mmax=mmax,
            so3_rotation=so3_rotation,
            grid_resolution_list=attn_grid_resolution_list,
            max_num_elements=max_num_elements,
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=use_atom_edge_embedding,
            activation=attn_activation,
            use_attn_renorm=use_attn_renorm,
            use_add_merge=use_add_merge,
            use_rad_l_parametrization=use_rad_l_parametrization,
            softcap=softcap,
            eps=attn_eps,
            alpha_drop=alpha_drop,
            attn_mask_rate=attn_mask_rate,
            attn_weights_drop=attn_weights_drop,
            value_drop=value_drop,
            radial_rank_ratio=radial_rank_ratio,
            so2_rank_ratio=so2_rank_ratio,
            use_path_gates=use_path_gates,
            local_cutoff=local_cutoff,
            global_cutoff=global_cutoff,
        )
        if "rms_norm" in norm_type and self.ga.alpha_norm is not None:
            self.ga.alpha_norm = FastRMSNorm1D(attn_alpha_channels)

        self.drop_path = GraphDropPath(drop_path_rate) if drop_path_rate > 0.0 else None
        self.proj_drop = EquivariantDropout(lmax=lmax, mmax=lmax, drop_prob=proj_drop) if proj_drop > 0.0 else None

        if norm_type == "fast_rms_norm":
            self.norm_2 = FastEquivariantRMSNorm(lmax=lmax, num_channels=num_in_channels)
        else:
            self.norm_2 = get_normalization_layer(norm_type, lmax=lmax, num_channels=num_in_channels)
        self.ffn = FastFeedForwardNetwork(
            num_in_channels=num_in_channels,
            num_hidden_channels=ffn_hidden_channels,
            num_out_channels=num_out_channels,
            lmax=lmax,
            mmax=mmax,
            grid_resolution_list=ffn_grid_resolution_list,
            activation=ffn_activation,
            use_grid_mlp=use_grid_mlp,
            dropout=ffn_drop,
        )
        self.ffn_shortcut = (
            FastSO3Linear(num_in_channels, num_out_channels, lmax=lmax)
            if num_in_channels != num_out_channels
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        source_atomic_numbers: torch.Tensor,
        target_atomic_numbers: torch.Tensor,
        edge_distance_rbf: torch.Tensor,
        edge_index: torch.Tensor,
        edge_envelope_weight: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        raw_edge_distance: Optional[torch.Tensor] = None,
        local_ctx: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        x_res = x
        h = self.norm_1(x)
        h = self.ga(
            h,
            source_atomic_numbers,
            target_atomic_numbers,
            edge_distance_rbf,
            edge_index,
            edge_envelope_weight,
            raw_edge_distance=raw_edge_distance,
            local_ctx=local_ctx,
        )
        if self.drop_path is not None:
            h = self.drop_path(h, batch)
        if self.proj_drop is not None:
            h = self.proj_drop(h)
        h = h + x_res

        x_res = h
        h = self.ffn(self.norm_2(h))
        if self.drop_path is not None:
            h = self.drop_path(h, batch)
        if self.proj_drop is not None:
            h = self.proj_drop(h)
        if self.ffn_shortcut is not None:
            x_res = self.ffn_shortcut(x_res)
        return h + x_res
