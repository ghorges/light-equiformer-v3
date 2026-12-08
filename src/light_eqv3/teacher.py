"""Standalone PyTorch wrapper for frozen EquiformerV3 foundation teacher checkpoints."""
from __future__ import annotations

import copy
import inspect
import os
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

from ._equiformer_base.equiformer_v3 import EquiformerV3_OC
from .pbc_graph import build_pbc_graph, compute_pbc_edge_vectors


class EquiformerV3Teacher(nn.Module):
    """Frozen EquiformerV3 teacher producing physical E/F/S and multi-order equivariant features."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        teacher_name: str = "mptrj",
        use_ema: bool = True,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        if checkpoint_path is None:
            fname = "mptrj_gradient.pt" if teacher_name == "mptrj" else "omat24-mptrj-salex_gradient.pt"
            t_dir = Path(os.environ.get("EQUIFORMER_V3_TEACHER_DIR", "checkpoints/teachers"))
            checkpoint_path = t_dir / fname
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Teacher checkpoint not found at {self.checkpoint_path}. "
                "Download `mptrj_gradient.pt` from the official EquiformerV3 release and pass `--teacher-ckpt` "
                "or set `EQUIFORMER_V3_TEACHER_DIR`."
            )

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        model_cfg = copy.deepcopy(cfg.get("model_attributes", cfg.get("model", {})))
        model_cfg.pop("name", None)

        valid_keys = set(inspect.signature(EquiformerV3_OC.__init__).parameters.keys()) - {"self"}
        clean_cfg = {k: v for k, v in model_cfg.items() if k in valid_keys}

        self.core = EquiformerV3_OC(**clean_cfg)
        raw_sd = ckpt["state_dict"]
        stripped_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()}
        missing, _ = self.core.load_state_dict(stripped_sd, strict=False)
        bad_missing = [k for k in missing if "denoising" not in k]
        if bad_missing:
            raise RuntimeError(f"Unexpected missing teacher keys: {bad_missing[:10]}")

        self.ema_applied = False
        if use_ema and isinstance(ckpt.get("ema"), dict) and "shadow_params" in ckpt["ema"]:
            shadows = ckpt["ema"]["shadow_params"]
            params = [p for p in self.core.parameters() if p.requires_grad]
            if len(shadows) == len(params) and all(s.shape == p.shape for s, p in zip(shadows, params)):
                with torch.no_grad():
                    for p, s in zip(params, shadows):
                        p.copy_(s.to(dtype=p.dtype))
                self.ema_applied = True

        norms = ckpt.get("normalizers", {})
        self.energy_mean = float(norms.get("energy", {}).get("mean", 0.0))
        self.energy_rmsd = float(norms.get("energy", {}).get("rmsd", 1.0))
        self.force_rmsd = float(norms.get("forces", {}).get("rmsd", self.energy_rmsd))
        self.stress_rmsd = float(norms.get("stress", {}).get("rmsd", self.energy_rmsd))

        el_refs = torch.zeros(int(clean_cfg.get("max_num_elements", 128)), dtype=torch.float32)
        er_dict = ckpt.get("elementrefs") or {}
        if "energy" in er_dict:
            er_val = er_dict["energy"]
            if isinstance(er_val, dict) and "element_references" in er_val:
                ref_t = er_val["element_references"]
            else:
                ref_t = er_val
            ref_t = torch.as_tensor(ref_t, dtype=torch.float32).flatten()
            n = min(el_refs.numel(), ref_t.numel())
            el_refs[:n] = ref_t[:n]
        self.register_buffer("element_refs", el_refs)

        self.cutoff = float(self.core.cutoff)
        self.max_neighbors = int(self.core.max_neighbors)
        self.lmax = int(self.core.lmax)
        self.num_channels = int(self.core.num_channels)

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.to(device)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.core.parameters())

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        compute_forces: bool = True,
        compute_stress: bool = True,
        return_equivariant_features: bool = False,
        feature_lmax: int = 2,
        use_amp_fp16: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate frozen EquiformerV3 teacher in physical units (eV, eV/A, eV/A^3)."""
        pos_in = batch["pos"]
        cell_in = batch["cell"]
        natoms = batch["natoms"]
        batch_idx = batch["batch"]
        atomic_numbers = batch["atomic_numbers"].long()
        batch_size = int(natoms.shape[0])
        dtype = pos_in.dtype
        device = pos_in.device

        edge_index, cell_offsets, neighbors = build_pbc_graph(
            pos=pos_in,
            cell=cell_in,
            natoms=natoms,
            cutoff=self.cutoff,
            max_neighbors=self.max_neighbors,
            pbc=batch.get("pbc"),
        )

        with torch.enable_grad():
            displacement: Optional[torch.Tensor] = None
            if compute_forces and compute_stress:
                displacement = torch.zeros((batch_size, 3, 3), dtype=dtype, device=device, requires_grad=True)
                sym_disp = 0.5 * (displacement + displacement.transpose(-1, -2))
                pos = pos_in.detach().requires_grad_(True)
                pos_strained = pos + torch.bmm(pos.unsqueeze(-2), torch.index_select(sym_disp, 0, batch_idx)).squeeze(-2)
                cell_strained = cell_in + torch.bmm(cell_in, sym_disp)
            elif compute_forces:
                pos = pos_in.detach().requires_grad_(True)
                pos_strained = pos
                cell_strained = cell_in
            else:
                pos = pos_in.detach()
                pos_strained = pos
                cell_strained = cell_in

            edge_dist, edge_vec = compute_pbc_edge_vectors(
                pos=pos_strained,
                cell=cell_strained,
                edge_index=edge_index,
                cell_offsets=cell_offsets,
                neighbors=neighbors,
            )

            self.core.batch_size = batch_size
            self.core.dtype = dtype
            self.core.device = device

            with torch.amp.autocast("cuda", enabled=False):
                edge_rbf, edge_env = self.core._forward_edge(edge_dist, edge_vec)
            if use_amp_fp16 and pos_in.is_cuda:
                self.core.so3_rotation.wigner = self.core.so3_rotation.wigner.to(torch.float16)
                self.core.so3_rotation.wigner_inv = self.core.so3_rotation.wigner_inv.to(torch.float16)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp_fp16 and pos_in.is_cuda)):
                x = self.core._forward_embedding(atomic_numbers, edge_rbf, edge_index, edge_env)
                src_z = atomic_numbers[edge_index[0]]
                dst_z = atomic_numbers[edge_index[1]]
                x_scalar, x_full = self.core._forward_blocks(
                    x, src_z, dst_z, edge_rbf, edge_index, edge_env, batch_idx
                )
                node_e_norm = self.core.energy_block(x_scalar).view(-1)

            energy_norm = torch.zeros(batch_size, device=device, dtype=dtype)
            energy_norm.index_add_(0, batch_idx, node_e_norm.to(dtype=dtype))
            energy_norm = energy_norm / self.core.avg_num_nodes

            el_ref_graph = torch.zeros(batch_size, device=device, dtype=dtype)
            el_ref_graph.index_add_(0, batch_idx, self.element_refs.to(dtype=dtype)[atomic_numbers])
            energy_ev = energy_norm * self.energy_rmsd + self.energy_mean + el_ref_graph

            outputs: Dict[str, torch.Tensor] = {
                "energy": energy_ev.detach(),
            }
            if return_equivariant_features:
                n_comp = (min(feature_lmax, self.lmax) + 1) ** 2
                outputs["equivariant_features"] = x_full[:, :n_comp, :].detach()

            if compute_forces and compute_stress:
                grad_pos, grad_disp = torch.autograd.grad(
                    outputs=[energy_ev.sum()],
                    inputs=[pos, displacement],
                    create_graph=False,
                )
                volume = torch.det(cell_in).abs().clamp_min(1e-12)
                outputs["forces"] = (-grad_pos).detach()
                outputs["stress"] = (grad_disp / volume.view(-1, 1, 1)).detach()
            elif compute_forces:
                grad_pos = torch.autograd.grad(
                    outputs=[energy_ev.sum()],
                    inputs=[pos],
                    create_graph=False,
                )[0]
                outputs["forces"] = (-grad_pos).detach()

        return outputs
