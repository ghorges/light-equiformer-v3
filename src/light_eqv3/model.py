"""LightEquiformerV3: Conservative SE(3)-equivariant Transformer potential for energy, forces, and virial stress."""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ._equiformer_base.edge_rot_mat import init_edge_rot_mat
from ._equiformer_base.envelope import PolynomialEnvelope
from ._equiformer_base.input_block import EdgeDegreeEmbedding
from ._equiformer_base.layer_norm import get_normalization_layer
from ._equiformer_base.output_block import ScalarFeedForwardNetwork
from ._equiformer_base.radial_function import GaussianSmearing
from ._equiformer_base.so3 import SO3Linear, SO3Rotation
from .compact_ops import CompactSO2Linear, FastSO3Linear, LightTransBlockV3, LowRankRadialFunction
from .fast_so3 import FastEquivariantRMSNorm, FastSO3Rotation, fast_init_edge_rot_mat
from .pbc_graph import build_pbc_graph, compute_pbc_edge_vectors


@dataclass
class LightEqV3Config:
    """Architecture configuration for LightEquiformerV3 presets and ablation variants."""

    name: str = "small"
    max_radius: float = 5.0
    max_neighbors: int = 32
    layer_cutoffs: Optional[List[float]] = None
    num_radial_basis: int = 32
    max_num_elements: int = 128

    num_layers: int = 4
    num_channels: int = 80
    attn_hidden_channels: int = 24
    num_heads: int = 4
    attn_alpha_channels: int = 32
    attn_value_channels: int = 16
    ffn_hidden_channels: int = 256
    edge_channels: int = 64

    lmax: int = 2
    mmax: int = 2
    attn_grid_resolution_list: List[int] = field(default_factory=lambda: [10, 6])
    ffn_grid_resolution_list: List[int] = field(default_factory=lambda: [10, 10])

    norm_type: str = "fast_rms_norm"
    attn_activation: str = "sep-merge_gates2_swiglu"
    ffn_activation: str = "sep-merge_gates2_swiglu"
    use_grid_mlp: bool = True
    use_atom_edge_embedding: bool = True
    use_envelope: bool = True
    use_attn_renorm: bool = True
    use_add_merge: bool = True
    use_rad_l_parametrization: bool = True
    use_fast_so3: bool = True

    radial_rank_ratio: float = 0.5
    so2_rank_ratio: float = 0.75
    use_path_gates: bool = True

    use_pair_residual: bool = True
    pair_hidden_channels: int = 96
    pair_embed_dim: int = 32

    regress_forces: bool = True
    regress_stress: bool = True
    avg_degree: float = 23.4
    energy_scale: float = 0.8125

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


PRESETS: Dict[str, LightEqV3Config] = {
    "tiny": LightEqV3Config(
        name="tiny",
        max_radius=5.0,
        max_neighbors=28,
        layer_cutoffs=[4.5, 4.5, 5.0],
        num_layers=3,
        num_channels=64,
        attn_hidden_channels=16,
        num_heads=4,
        attn_alpha_channels=24,
        attn_value_channels=12,
        ffn_hidden_channels=192,
        edge_channels=48,
        lmax=2,
        mmax=1,
        attn_grid_resolution_list=[8, 6],
        ffn_grid_resolution_list=[8, 8],
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "small": LightEqV3Config(
        name="small",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 4.5, 5.0, 5.0],
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=2,
        mmax=2,
        attn_grid_resolution_list=[10, 6],
        ffn_grid_resolution_list=[10, 10],
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "base": LightEqV3Config(
        name="base",
        max_radius=5.5,
        max_neighbors=40,
        layer_cutoffs=[4.8, 4.8, 5.5, 5.5, 5.5],
        num_layers=5,
        num_channels=96,
        attn_hidden_channels=28,
        num_heads=4,
        attn_alpha_channels=40,
        attn_value_channels=16,
        ffn_hidden_channels=320,
        edge_channels=80,
        lmax=2,
        mmax=2,
        attn_grid_resolution_list=[10, 8],
        ffn_grid_resolution_list=[10, 10],
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "small_lmax1": LightEqV3Config(
        name="small_lmax1",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 4.5, 5.0, 5.0],
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=1,
        mmax=1,
        attn_grid_resolution_list=[8, 6],
        ffn_grid_resolution_list=[8, 8],
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "small_lmax3": LightEqV3Config(
        name="small_lmax3",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 4.5, 5.0, 5.0],
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=3,
        mmax=2,
        attn_grid_resolution_list=[12, 6],
        ffn_grid_resolution_list=[12, 12],
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "small_no_add_merge": LightEqV3Config(
        name="small_no_add_merge",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 4.5, 5.0, 5.0],
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=2,
        mmax=2,
        use_add_merge=False,
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "small_no_local_cutoff": LightEqV3Config(
        name="small_no_local_cutoff",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=None,
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=2,
        mmax=2,
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "small_no_low_rank": LightEqV3Config(
        name="small_no_low_rank",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 4.5, 5.0, 5.0],
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=2,
        mmax=2,
        radial_rank_ratio=1.0,
        so2_rank_ratio=1.0,
        use_path_gates=False,
    ),
    "small_no_fast_so3": LightEqV3Config(
        name="small_no_fast_so3",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 4.5, 5.0, 5.0],
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=2,
        mmax=2,
        norm_type="merge_layer_norm",
        use_fast_so3=False,
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "small_no_pair_residual": LightEqV3Config(
        name="small_no_pair_residual",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 4.5, 5.0, 5.0],
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=2,
        mmax=2,
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
        use_pair_residual=False,
    ),
    "small_gate": LightEqV3Config(
        name="small_gate",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 5.0, 5.0],
        num_layers=3,
        num_channels=96,
        attn_hidden_channels=32,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=192,
        edge_channels=64,
        lmax=2,
        mmax=2,
        attn_activation="gate",
        ffn_activation="gate",
        use_grid_mlp=False,
        radial_rank_ratio=0.5,
        so2_rank_ratio=0.75,
        use_path_gates=True,
    ),
    "small_opt": LightEqV3Config(
        name="small_opt",
        max_radius=5.0,
        max_neighbors=32,
        layer_cutoffs=[4.5, 4.5, 5.0, 5.0],
        num_layers=4,
        num_channels=80,
        attn_hidden_channels=24,
        num_heads=4,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=256,
        edge_channels=64,
        lmax=3,
        mmax=2,
        attn_grid_resolution_list=[12, 6],
        ffn_grid_resolution_list=[12, 12],
        use_add_merge=False,
        radial_rank_ratio=0.5,
        so2_rank_ratio=1.0,
        use_path_gates=False,
        use_pair_residual=True,
        use_fast_so3=True,
        norm_type="fast_rms_norm",
    ),
}


class PairwiseRadialEnergyHead(nn.Module):
    """Permutation-symmetric two-body radial energy residual with C^2 cutoff envelope."""

    def __init__(
        self,
        max_num_elements: int = 128,
        cutoff: float = 5.0,
        num_rbf: int = 24,
        embed_dim: int = 32,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.elem_emb = nn.Embedding(max_num_elements, embed_dim)
        nn.init.normal_(self.elem_emb.weight, mean=0.0, std=0.2)
        self.rbf = GaussianSmearing(0.4, self.cutoff, num_rbf, basis_width_scalar=1.5)
        self.envelope = PolynomialEnvelope(cutoff=self.cutoff, exponent=5)
        in_dim = int(self.rbf.num_output) + 1 + 2 * embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.05)

    def forward(
        self,
        raw_edge_dist: torch.Tensor,
        src_z: torch.Tensor,
        dst_z: torch.Tensor,
        dst_idx: torch.Tensor,
        num_atoms: int,
    ) -> torch.Tensor:
        dtype = raw_edge_dist.dtype
        u_src = self.elem_emb(src_z).to(dtype=dtype)
        u_dst = self.elem_emb(dst_z).to(dtype=dtype)
        u_sum = u_src + u_dst
        u_prod = u_src * u_dst
        rbf_feat = self.rbf(raw_edge_dist).to(dtype=dtype)
        inv_r = (1.0 / (raw_edge_dist + 0.5)).unsqueeze(-1)
        h = torch.cat([rbf_feat, inv_r, u_sum, u_prod], dim=-1)
        env = self.envelope(raw_edge_dist).to(dtype=dtype).squeeze(-1)
        e_edge = 0.5 * env * self.mlp(h).squeeze(-1)
        node_e_pair = torch.zeros(num_atoms, device=raw_edge_dist.device, dtype=dtype)
        node_e_pair.index_add_(0, dst_idx, e_edge)
        return node_e_pair


class LightEquiformerV3(nn.Module):
    """Conservative SE(3)-equivariant Transformer interatomic potential."""

    def __init__(self, cfg: LightEqV3Config) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.cutoff = float(cfg.max_radius)
        self.max_neighbors = int(cfg.max_neighbors)
        self.lmax = int(cfg.lmax)
        self.mmax = int(cfg.mmax)
        self.num_layers = int(cfg.num_layers)
        self.num_channels = int(cfg.num_channels)
        self.regress_forces = bool(cfg.regress_forces)
        self.regress_stress = bool(cfg.regress_stress)
        self.energy_scale = float(cfg.energy_scale)

        self.register_buffer("element_refs", torch.zeros(cfg.max_num_elements, dtype=torch.float32))

        self.sphere_embedding = nn.Embedding(cfg.max_num_elements, self.num_channels)
        self.distance_expansion = GaussianSmearing(0.0, self.cutoff, cfg.num_radial_basis, 2.0)
        edge_channels_list = [int(self.distance_expansion.num_output), cfg.edge_channels, cfg.edge_channels]

        self.envelope_func = PolynomialEnvelope(cutoff=self.cutoff, exponent=5) if cfg.use_envelope else None
        self.use_fast_so3 = bool(cfg.use_fast_so3) and (self.lmax <= 3)
        if self.use_fast_so3:
            self.so3_rotation = FastSO3Rotation(self.lmax, self.mmax)
        else:
            self.so3_rotation = SO3Rotation(self.lmax, self.mmax, use_rotation_mask=True)

        self.edge_degree_embedding = EdgeDegreeEmbedding(
            num_channels=self.num_channels,
            lmax=self.lmax,
            mmax=self.mmax,
            so3_rotation=self.so3_rotation,
            max_num_elements=cfg.max_num_elements,
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=cfg.use_atom_edge_embedding,
            rescale_factor=cfg.avg_degree,
        )

        layer_cutoffs = cfg.layer_cutoffs
        if layer_cutoffs is not None:
            assert len(layer_cutoffs) == self.num_layers, "layer_cutoffs must match num_layers"

        self.blocks = nn.ModuleList([
            LightTransBlockV3(
                num_in_channels=self.num_channels,
                attn_hidden_channels=cfg.attn_hidden_channels,
                num_heads=cfg.num_heads,
                attn_alpha_channels=cfg.attn_alpha_channels,
                attn_value_channels=cfg.attn_value_channels,
                ffn_hidden_channels=cfg.ffn_hidden_channels,
                num_out_channels=self.num_channels,
                lmax=self.lmax,
                mmax=self.mmax,
                so3_rotation=self.so3_rotation,
                attn_grid_resolution_list=cfg.attn_grid_resolution_list,
                ffn_grid_resolution_list=cfg.ffn_grid_resolution_list,
                max_num_elements=cfg.max_num_elements,
                edge_channels_list=edge_channels_list,
                use_atom_edge_embedding=cfg.use_atom_edge_embedding,
                attn_activation=cfg.attn_activation,
                use_attn_renorm=cfg.use_attn_renorm,
                use_add_merge=cfg.use_add_merge,
                use_rad_l_parametrization=cfg.use_rad_l_parametrization,
                ffn_activation=cfg.ffn_activation,
                use_grid_mlp=cfg.use_grid_mlp,
                norm_type=cfg.norm_type,
                radial_rank_ratio=cfg.radial_rank_ratio,
                so2_rank_ratio=cfg.so2_rank_ratio,
                use_path_gates=cfg.use_path_gates,
                local_cutoff=(layer_cutoffs[i] if layer_cutoffs is not None else None),
                global_cutoff=self.cutoff,
            )
            for i in range(self.num_layers)
        ])

        if cfg.norm_type == "fast_rms_norm":
            self.norm = FastEquivariantRMSNorm(lmax=self.lmax, num_channels=self.num_channels)
        else:
            self.norm = get_normalization_layer(cfg.norm_type, lmax=self.lmax, num_channels=self.num_channels)
        self.energy_block = ScalarFeedForwardNetwork(
            num_in_channels=self.num_channels,
            num_hidden_channels=cfg.ffn_hidden_channels,
            num_out_channels=1,
            dropout=0.0,
        )
        self.pair_energy_head: Optional[PairwiseRadialEnergyHead] = (
            PairwiseRadialEnergyHead(
                max_num_elements=cfg.max_num_elements,
                cutoff=self.cutoff,
                num_rbf=24,
                embed_dim=cfg.pair_embed_dim,
                hidden_dim=cfg.pair_hidden_channels,
            )
            if cfg.use_pair_residual
            else None
        )
        self.apply(self._init_weights)
        if self.pair_energy_head is not None:
            nn.init.zeros_(self.pair_energy_head.mlp[-1].bias)
            nn.init.normal_(self.pair_energy_head.mlp[-1].weight, mean=0.0, std=0.05)

        self.use_cudagraph_eval: bool = self.use_fast_so3
        self._in_cg_capture: bool = False
        self._cg_pool = None
        self._cg_cache: Dict[tuple, Dict[str, object]] = {}
        self.register_load_state_dict_post_hook(self._clear_cg_hook)

    @staticmethod
    def _clear_cg_hook(module: "LightEquiformerV3", _incompatible_keys) -> None:
        module._cg_cache.clear()

    def clear_cudagraph_cache(self) -> None:
        self._cg_cache.clear()
        self._cg_pool = None

    def train(self, mode: bool = True) -> "LightEquiformerV3":
        if mode:
            self._cg_cache.clear()
        return super().train(mode)

    def _apply(self, fn):
        self._cg_cache.clear()
        return super()._apply(fn)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, SO3Linear, FastSO3Linear)):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0.0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, LowRankRadialFunction):
            for sub in m.net.modules():
                if isinstance(sub, nn.Linear):
                    if sub.bias is not None:
                        nn.init.constant_(sub.bias, 0.0)
                    std = 1.0 / math.sqrt(sub.in_features)
                    nn.init.uniform_(sub.weight, -std, std)

    def set_element_refs(self, refs: torch.Tensor) -> None:
        """Load per-element energy reference vector [max_num_elements]."""
        self._cg_cache.clear()
        with torch.no_grad():
            n = min(self.element_refs.numel(), refs.numel())
            self.element_refs.zero_()
            self.element_refs[:n].copy_(refs[:n].to(device=self.element_refs.device, dtype=self.element_refs.dtype))

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> Dict[str, int]:
        """Module-wise parameter breakdown."""
        emb = sum(p.numel() for p in self.sphere_embedding.parameters()) + sum(
            p.numel() for p in self.edge_degree_embedding.parameters()
        )
        attn = sum(p.numel() for blk in self.blocks for p in blk.ga.parameters())
        ffn = sum(p.numel() for blk in self.blocks for p in blk.ffn.parameters())
        norms = (
            sum(p.numel() for blk in self.blocks for p in blk.norm_1.parameters())
            + sum(p.numel() for blk in self.blocks for p in blk.norm_2.parameters())
            + sum(p.numel() for p in self.norm.parameters())
        )
        head = sum(p.numel() for p in self.energy_block.parameters())
        pair = sum(p.numel() for p in self.pair_energy_head.parameters()) if self.pair_energy_head is not None else 0
        return {
            "total": self.num_params,
            "embedding": emb,
            "attention": attn,
            "ffn": ffn,
            "norms": norms,
            "energy_head": head,
            "pair_head": pair,
        }

    def path_l1_penalty(self) -> torch.Tensor:
        total = torch.zeros((), device=self.element_refs.device, dtype=self.element_refs.dtype)
        for mod in self.modules():
            if isinstance(mod, CompactSO2Linear):
                total = total + mod.path_l1_penalty()
        return total

    def prune_coupling_paths(self, threshold: float) -> Dict[str, int]:
        self._cg_cache.clear()
        pruned_all = 0
        total_all = 0
        for mod in self.modules():
            if isinstance(mod, CompactSO2Linear):
                p, t = mod.prune_off_diagonal_paths(threshold)
                pruned_all += p
                total_all += t
        return {"pruned_paths": pruned_all, "total_gated_paths": total_all}

    def _select_cg_bucket(self, n_atoms: int, n_edges: int) -> Optional[tuple]:
        buckets = (
            (18, 512),
            (36, 1024),
            (68, 2048),
            (132, 4096),
            (220, 7040),
        )
        for n_pad, e_pad in buckets:
            if (n_atoms + 1) <= n_pad and n_edges <= e_pad:
                return (n_pad, e_pad)
        return None

    def _run_cudagraph_b1(
        self,
        pos_in: torch.Tensor,
        atomic_numbers: torch.Tensor,
        cell_in: torch.Tensor,
        edge_index: torch.Tensor,
        cell_offsets: torch.Tensor,
        do_forces: bool,
        do_stress: bool,
    ) -> Optional[Dict[str, torch.Tensor]]:
        n = int(pos_in.shape[0])
        e = int(edge_index.shape[1])
        bucket = self._select_cg_bucket(n, e)
        if bucket is None:
            return None

        n_pad, e_pad = bucket
        use_ac = bool(torch.is_autocast_enabled())
        ac_dt = torch.get_autocast_gpu_dtype() if use_ac else torch.float32
        key = (n_pad, e_pad, do_forces, do_stress, use_ac, ac_dt)
        device = pos_in.device

        entry = self._cg_cache.get(key)
        if entry is None:
            if self._cg_pool is None:
                self._cg_pool = torch.cuda.graph_pool_handle()

            s_pos = torch.zeros((n_pad, 3), dtype=torch.float32, device=device)
            s_pos[:, 0] = 50.0
            s_z = torch.ones((n_pad,), dtype=torch.long, device=device)
            s_cell = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).repeat(2, 1, 1) * 25.0
            s_nat = torch.tensor([n_pad - 1, 1], dtype=torch.long, device=device)
            s_batch = torch.ones((n_pad,), dtype=torch.long, device=device)
            s_batch[: n_pad - 1] = 0
            s_ei = torch.full((2, e_pad), n_pad - 1, dtype=torch.long, device=device)
            s_co = torch.zeros((e_pad, 3), dtype=torch.long, device=device)
            s_co[:, 0] = 4
            s_nb = torch.tensor([e_pad // 2, e_pad - e_pad // 2], dtype=torch.long, device=device)

            def _capture_fn():
                with torch.enable_grad():
                    pos_req = s_pos.detach().requires_grad_(do_forces)
                    disp = None
                    if do_forces and do_stress:
                        disp = torch.zeros((2, 3, 3), dtype=torch.float32, device=device, requires_grad=True)
                        sym_d = 0.5 * (disp + disp.transpose(-1, -2))
                        pos_st = pos_req + torch.bmm(pos_req.unsqueeze(-2), torch.index_select(sym_d, 0, s_batch)).squeeze(-2)
                        cell_st = s_cell + torch.bmm(s_cell, sym_d)
                    else:
                        pos_st = pos_req
                        cell_st = s_cell
                    b_cap = {
                        "pos": pos_st,
                        "atomic_numbers": s_z,
                        "cell": cell_st,
                        "natoms": s_nat,
                        "batch": s_batch,
                        "edge_index": s_ei,
                        "cell_offsets": s_co,
                        "neighbors": s_nb,
                    }
                    with torch.amp.autocast("cuda", dtype=ac_dt, enabled=use_ac):
                        out_cap = self._forward_eager_core(
                            b_cap,
                            do_forces=False,
                            do_stress=False,
                            do_create_graph=False,
                            return_equivariant_features=False,
                        )
                    e0 = out_cap["energy"].narrow(0, 0, 1)
                    f_out, s_out = None, None
                    if do_forces and do_stress:
                        gp, gd = torch.autograd.grad([e0.sum()], [pos_req, disp], create_graph=False)
                        f_out = -gp
                        vol0 = (s_cell[0, 0] * torch.linalg.cross(s_cell[0, 1], s_cell[0, 2], dim=-1)).sum().abs().clamp_min(1e-12)
                        s_out = (gd.narrow(0, 0, 1)) / vol0.view(1, 1, 1)
                    elif do_forces:
                        gp = torch.autograd.grad([e0.sum()], [pos_req], create_graph=False)[0]
                        f_out = -gp
                    return e0, out_cap["node_energy"], f_out, s_out

            self._in_cg_capture = True
            try:
                _ = _capture_fn()
                torch.cuda.synchronize(device)
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        _ = _capture_fn()
                torch.cuda.current_stream(device).wait_stream(stream)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    g_e, g_ne, g_f, g_s = _capture_fn()
            finally:
                self.so3_rotation.wigner = None
                self.so3_rotation.wigner_inv = None
                self._in_cg_capture = False

            entry = {
                "graph": g,
                "s_pos": s_pos,
                "s_z": s_z,
                "s_cell": s_cell,
                "s_batch": s_batch,
                "s_ei": s_ei,
                "s_co": s_co,
                "g_e": g_e,
                "g_ne": g_ne,
                "g_f": g_f,
                "g_s": g_s,
                "prev_n": -1,
                "prev_e": -1,
            }
            self._cg_cache[key] = entry

        s_pos = entry["s_pos"]
        s_z = entry["s_z"]
        s_cell = entry["s_cell"]
        s_batch = entry["s_batch"]
        s_ei = entry["s_ei"]
        s_co = entry["s_co"]

        if entry["prev_n"] != n:
            s_pos[n:, 0] = 50.0
            s_pos[n:, 1:] = 0.0
            s_z[n:] = 1
            s_batch[:n] = 0
            s_batch[n:] = 1
            entry["prev_n"] = n
        s_pos[:n].copy_(pos_in.detach())
        s_z[:n].copy_(atomic_numbers)
        s_cell[0].copy_(cell_in[0].detach())

        if entry["prev_e"] != e:
            s_ei[:, e:] = n_pad - 1
            s_co[e:, 0] = 4
            s_co[e:, 1:] = 0
            entry["prev_e"] = e
        if e > 0:
            s_ei[:, :e].copy_(edge_index)
            s_co[:e].copy_(cell_offsets)

        entry["graph"].replay()

        res: Dict[str, torch.Tensor] = {
            "energy": entry["g_e"].clone(),
            "node_energy": entry["g_ne"][:n].clone(),
        }
        if do_forces and entry["g_f"] is not None:
            res["forces"] = entry["g_f"][:n].clone()
        if do_stress and entry["g_s"] is not None:
            res["stress"] = entry["g_s"].clone()
        return res

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        compute_forces: Optional[bool] = None,
        compute_stress: Optional[bool] = None,
        create_graph: Optional[bool] = None,
        return_equivariant_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Compute conservative energy (eV), forces (eV/A), and virial stress (eV/A^3)."""
        do_forces = self.regress_forces if compute_forces is None else bool(compute_forces)
        do_stress = self.regress_stress if compute_stress is None else bool(compute_stress)
        do_create_graph = self.training if create_graph is None else bool(create_graph)

        pos_in = batch["pos"]
        cell_in = batch["cell"]
        natoms = batch["natoms"]
        atomic_numbers = batch["atomic_numbers"].long()
        batch_size = int(natoms.shape[0])

        if "edge_index" in batch and "cell_offsets" in batch and "neighbors" in batch:
            edge_index = batch["edge_index"]
            cell_offsets = batch["cell_offsets"]
            neighbors = batch["neighbors"]
        else:
            edge_index, cell_offsets, neighbors = build_pbc_graph(
                pos=pos_in,
                cell=cell_in,
                natoms=natoms,
                cutoff=self.cutoff,
                max_neighbors=self.max_neighbors,
                pbc=batch.get("pbc"),
            )

        if (
            not self.training
            and not self._in_cg_capture
            and not do_create_graph
            and not return_equivariant_features
            and self.use_cudagraph_eval
            and pos_in.is_cuda
            and pos_in.dtype == torch.float32
            and batch_size == 1
        ):
            cg_out = self._run_cudagraph_b1(
                pos_in=pos_in,
                atomic_numbers=atomic_numbers,
                cell_in=cell_in,
                edge_index=edge_index,
                cell_offsets=cell_offsets,
                do_forces=do_forces,
                do_stress=do_stress,
            )
            if cg_out is not None:
                return cg_out

        b_eager = {
            **batch,
            "edge_index": edge_index,
            "cell_offsets": cell_offsets,
            "neighbors": neighbors,
        }
        return self._forward_eager_core(
            b_eager,
            do_forces=do_forces,
            do_stress=do_stress,
            do_create_graph=do_create_graph,
            return_equivariant_features=return_equivariant_features,
        )

    def _forward_eager_core(
        self,
        batch: Dict[str, torch.Tensor],
        do_forces: bool,
        do_stress: bool,
        do_create_graph: bool,
        return_equivariant_features: bool,
    ) -> Dict[str, torch.Tensor]:
        pos_in = batch["pos"]
        cell_in = batch["cell"]
        natoms = batch["natoms"]
        batch_idx = batch["batch"]
        atomic_numbers = batch["atomic_numbers"].long()
        batch_size = int(natoms.shape[0])
        dtype = pos_in.dtype
        device = pos_in.device
        edge_index = batch["edge_index"]
        cell_offsets = batch["cell_offsets"]
        neighbors = batch["neighbors"]

        with torch.enable_grad():
            displacement: Optional[torch.Tensor] = None
            if do_forces and do_stress:
                displacement = torch.zeros((batch_size, 3, 3), dtype=dtype, device=device, requires_grad=True)
                sym_disp = 0.5 * (displacement + displacement.transpose(-1, -2))
                pos = pos_in if pos_in.requires_grad else pos_in.detach().requires_grad_(True)
                pos_strained = pos + torch.bmm(pos.unsqueeze(-2), torch.index_select(sym_disp, 0, batch_idx)).squeeze(-2)
                cell_strained = cell_in + torch.bmm(cell_in, sym_disp)
            elif do_forces:
                pos = pos_in if pos_in.requires_grad else pos_in.detach().requires_grad_(True)
                pos_strained = pos
                cell_strained = cell_in
            else:
                pos = pos_in
                pos_strained = pos_in
                cell_strained = cell_in

            with torch.amp.autocast("cuda", enabled=False):
                raw_edge_dist, edge_vec = compute_pbc_edge_vectors(
                    pos=pos_strained,
                    cell=cell_strained,
                    edge_index=edge_index,
                    cell_offsets=cell_offsets,
                    neighbors=neighbors,
                    batch=batch_idx,
                )
                if self.use_fast_so3:
                    edge_rot_mat = fast_init_edge_rot_mat(edge_vec)
                else:
                    edge_rot_mat = init_edge_rot_mat(edge_vec, use_rotation_mask=True)
                self.so3_rotation.set_wigner(edge_rot_mat)
                edge_env = self.envelope_func(raw_edge_dist) if self.envelope_func is not None else None
                edge_rbf = self.distance_expansion(raw_edge_dist)

            if torch.is_autocast_enabled():
                ac_dtype = torch.get_autocast_gpu_dtype()
                self.so3_rotation.wigner = self.so3_rotation.wigner.to(ac_dtype)
                self.so3_rotation.wigner_inv = self.so3_rotation.wigner_inv.to(ac_dtype)
                edge_rbf = edge_rbf.to(ac_dtype)
                if edge_env is not None:
                    edge_env = edge_env.to(ac_dtype)

            num_atoms = atomic_numbers.shape[0]
            feat_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else dtype
            x = torch.zeros((num_atoms, (self.lmax + 1) ** 2, self.num_channels), device=device, dtype=feat_dtype)
            x[:, 0, :] = self.sphere_embedding(atomic_numbers).to(dtype=feat_dtype)
            x = x + self.edge_degree_embedding(atomic_numbers, edge_rbf, edge_index, edge_env).to(dtype=feat_dtype)

            src_z = atomic_numbers[edge_index[0]]
            dst_z = atomic_numbers[edge_index[1]]

            local_ctxs: Dict[float, Dict[str, torch.Tensor]] = {}
            n_edges_tot = int(raw_edge_dist.shape[0])
            for blk in self.blocks:
                lc = blk.ga.local_cutoff
                if blk.ga.local_envelope is not None and lc is not None and lc not in local_ctxs:
                    if self._in_cg_capture or n_edges_tot <= 2048:
                        with torch.amp.autocast("cuda", enabled=False):
                            loc_env = blk.ga.local_envelope(raw_edge_dist)
                        local_ctxs[lc] = {"only_env": loc_env.to(dtype=feat_dtype)}
                    else:
                        active_idx = torch.nonzero(raw_edge_dist < lc, as_tuple=False).squeeze(-1)
                        if active_idx.numel() == 0:
                            local_ctxs[lc] = {"edge_index": edge_index[:, :0]}
                        else:
                            with torch.amp.autocast("cuda", enabled=False):
                                loc_env = blk.ga.local_envelope(raw_edge_dist[active_idx])
                            local_ctxs[lc] = {
                                "edge_index": edge_index[:, active_idx],
                                "src_z": src_z[active_idx],
                                "dst_z": dst_z[active_idx],
                                "edge_rbf": edge_rbf[active_idx],
                                "edge_env": loc_env.to(dtype=feat_dtype),
                                "wigner": self.so3_rotation.wigner[active_idx],
                                "wigner_inv": self.so3_rotation.wigner_inv[active_idx],
                            }

            for blk in self.blocks:
                lc = blk.ga.local_cutoff
                ctx = local_ctxs.get(lc) if (blk.ga.local_envelope is not None and lc is not None) else None
                x = blk(
                    x,
                    src_z,
                    dst_z,
                    edge_rbf,
                    edge_index,
                    edge_env,
                    batch=batch_idx,
                    raw_edge_distance=raw_edge_dist,
                    local_ctx=ctx,
                )

            x = self.norm(x)
            x_scalar = x.narrow(1, 0, 1).view(num_atoms, self.num_channels)

            node_energy = self.energy_block(x_scalar).squeeze(-1).to(dtype=dtype) * self.energy_scale
            if self.pair_energy_head is not None:
                with torch.amp.autocast("cuda", enabled=False):
                    node_e_pair = self.pair_energy_head(
                        raw_edge_dist=raw_edge_dist,
                        src_z=src_z,
                        dst_z=dst_z,
                        dst_idx=edge_index[1],
                        num_atoms=num_atoms,
                    )
                node_energy = node_energy + node_e_pair
            node_energy = node_energy + self.element_refs.to(dtype=dtype)[atomic_numbers]
            energy = torch.zeros(batch_size, device=device, dtype=dtype)
            energy.index_add_(0, batch_idx, node_energy)

            outputs: Dict[str, torch.Tensor] = {
                "energy": energy,
                "node_energy": node_energy,
            }
            if return_equivariant_features:
                outputs["equivariant_features"] = x.to(dtype=dtype)

            if do_forces and do_stress:
                grad_pos, grad_disp = torch.autograd.grad(
                    outputs=[energy.sum()],
                    inputs=[pos, displacement],
                    create_graph=do_create_graph,
                )
                forces = -grad_pos
                volume = (
                    (cell_in[:, 0, :] * torch.linalg.cross(cell_in[:, 1, :], cell_in[:, 2, :], dim=-1))
                    .sum(dim=-1)
                    .abs()
                    .clamp_min(1e-12)
                )
                stress = grad_disp / volume.view(-1, 1, 1)
                outputs["forces"] = forces
                outputs["stress"] = stress
            elif do_forces:
                grad_pos = torch.autograd.grad(
                    outputs=[energy.sum()],
                    inputs=[pos],
                    create_graph=do_create_graph,
                )[0]
                outputs["forces"] = -grad_pos

        return outputs


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> LightEquiformerV3:
    """Instantiate and load a trained LightEquiformerV3 checkpoint."""
    ck = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    cfg = LightEqV3Config(**ck["model_config"])
    model = LightEquiformerV3(cfg)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(device=device, dtype=dtype).eval()
    return model
