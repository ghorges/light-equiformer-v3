"""Multi-order SO(3)-equivariant knowledge distillation loss functions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._equiformer_base.so3 import SO3Linear


class EquivariantFeatureProjector(nn.Module):
    """Training-only SO(3)-equivariant linear map aligning student irreps to teacher irreps."""

    def __init__(self, student_channels: int, teacher_channels: int, lmax: int = 2) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.student_channels = int(student_channels)
        self.teacher_channels = int(teacher_channels)
        self.proj = SO3Linear(self.student_channels, self.teacher_channels, lmax=self.lmax)

    def forward(self, student_feats: torch.Tensor) -> torch.Tensor:
        n_comp = (self.lmax + 1) ** 2
        return self.proj(student_feats[:, :n_comp, :])


@dataclass
class KDLossConfig:
    w_energy: float = 10.0
    w_force: float = 30.0
    w_stress: float = 100.0
    huber_delta_e: float = 0.01
    huber_delta_f: float = 0.02
    huber_delta_s: float = 0.002
    huber_tail_weight: float = 0.0

    kd_output_alpha: float = 0.5

    w_feat: float = 0.5
    feat_l_weights: Tuple[float, float, float] = (1.0, 0.5, 0.25)

    w_curvature: float = 0.0
    curvature_eps: float = 0.01

    w_path_l1: float = 0.0


class PhysicsInformedKDLoss(nn.Module):
    """Combined DFT + teacher E/F/S, SO(3)-invariant multi-order feature, and curvature distillation objective."""

    def __init__(self, cfg: KDLossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    @staticmethod
    def _equivariant_order_loss(
        pred_proj: torch.Tensor,
        target_feats: torch.Tensor,
        lmax: int,
        l_weights: Tuple[float, ...],
    ) -> torch.Tensor:
        """Degree-wise RMS-normalized Frobenius MSE across angular degrees l = 0..lmax."""
        total = pred_proj.new_zeros(())
        w_sum = 0.0
        start = 0
        for l in range(lmax + 1):
            span = 2 * l + 1
            w = float(l_weights[l]) if l < len(l_weights) else 0.1
            if w > 0.0:
                p_l = pred_proj[:, start : start + span, :]
                t_l = target_feats[:, start : start + span, :].detach()
                t_rms = torch.sqrt(t_l.square().mean().clamp_min(1e-6))
                loss_l = F.mse_loss(p_l / t_rms, t_l / t_rms)
                total = total + w * loss_l
                w_sum += w
            start += span
        return total / max(w_sum, 1e-8)

    def _efs_loss(
        self,
        pred: Dict[str, torch.Tensor],
        target_e: Optional[torch.Tensor],
        target_f: Optional[torch.Tensor],
        target_s: Optional[torch.Tensor],
        natoms: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = pred["energy"].device
        dtype = pred["energy"].dtype
        zero = torch.zeros((), device=dev, dtype=dtype)

        tw = float(self.cfg.huber_tail_weight)
        if target_e is not None:
            e_pa_pred = pred["energy"] / natoms.to(dtype=dtype)
            e_pa_tgt = target_e.to(dtype=dtype) / natoms.to(dtype=dtype)
            le = F.smooth_l1_loss(e_pa_pred, e_pa_tgt, beta=self.cfg.huber_delta_e)
            if tw > 0.0:
                le = (1.0 - tw) * le + tw * F.smooth_l1_loss(e_pa_pred, e_pa_tgt, beta=0.25)
        else:
            le = zero

        if target_f is not None and "forces" in pred:
            tf = target_f.to(dtype=dtype)
            lf = F.smooth_l1_loss(pred["forces"], tf, beta=self.cfg.huber_delta_f)
            if tw > 0.0:
                lf = (1.0 - tw) * lf + tw * F.smooth_l1_loss(pred["forces"], tf, beta=1.0)
        else:
            lf = zero

        if target_s is not None and "stress" in pred:
            ps = pred["stress"].reshape(-1, 3, 3)
            ts = target_s.to(dtype=dtype).reshape(-1, 3, 3)
            ls = F.smooth_l1_loss(ps, ts, beta=self.cfg.huber_delta_s)
            if tw > 0.0:
                ls = (1.0 - tw) * ls + tw * F.smooth_l1_loss(ps, ts, beta=0.05)
        else:
            ls = zero
        return le, lf, ls

    def forward(
        self,
        student_pred: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        teacher_pred: Optional[Dict[str, torch.Tensor]] = None,
        feature_projector: Optional[EquivariantFeatureProjector] = None,
        path_l1: Optional[torch.Tensor] = None,
        curvature_loss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        natoms = batch["natoms"]
        has_dft = "energy" in batch and batch["energy"] is not None
        has_teacher = teacher_pred is not None

        if has_dft and has_teacher and self.cfg.kd_output_alpha > 0.0:
            le_d, lf_d, ls_d = self._efs_loss(
                student_pred, batch.get("energy"), batch.get("forces"), batch.get("stress"), natoms
            )
            le_t, lf_t, ls_t = self._efs_loss(
                student_pred,
                teacher_pred.get("energy"),
                teacher_pred.get("forces"),
                teacher_pred.get("stress"),
                natoms,
            )
            a = float(self.cfg.kd_output_alpha)
            le = (1.0 - a) * le_d + a * le_t
            lf = (1.0 - a) * lf_d + a * lf_t
            ls = (1.0 - a) * ls_d + a * ls_t
        elif has_teacher and not has_dft:
            le, lf, ls = self._efs_loss(
                student_pred,
                teacher_pred.get("energy"),
                teacher_pred.get("forces"),
                teacher_pred.get("stress"),
                natoms,
            )
        else:
            le, lf, ls = self._efs_loss(
                student_pred, batch.get("energy"), batch.get("forces"), batch.get("stress"), natoms
            )

        total = self.cfg.w_energy * le + self.cfg.w_force * lf + self.cfg.w_stress * ls
        out: Dict[str, torch.Tensor] = {
            "loss_energy": le,
            "loss_force": lf,
            "loss_stress": ls,
        }

        if (
            self.cfg.w_feat > 0.0
            and teacher_pred is not None
            and feature_projector is not None
            and "equivariant_features" in student_pred
            and "equivariant_features" in teacher_pred
        ):
            s_feat = student_pred["equivariant_features"]
            t_feat = teacher_pred["equivariant_features"]
            fmask = teacher_pred.get("feat_atom_mask")
            if fmask is not None:
                s_feat = s_feat[fmask]
                t_feat = t_feat[fmask]
            if s_feat.shape[0] > 0:
                proj = feature_projector(s_feat)
                l_feat = self._equivariant_order_loss(
                    proj,
                    t_feat,
                    lmax=feature_projector.lmax,
                    l_weights=self.cfg.feat_l_weights,
                )
                total = total + self.cfg.w_feat * l_feat
                out["loss_feat"] = l_feat

        if curvature_loss is not None and self.cfg.w_curvature > 0.0:
            total = total + self.cfg.w_curvature * curvature_loss
            out["loss_curvature"] = curvature_loss

        if path_l1 is not None and self.cfg.w_path_l1 > 0.0:
            total = total + self.cfg.w_path_l1 * path_l1
            out["loss_path_l1"] = path_l1

        out["total_loss"] = total
        return out
