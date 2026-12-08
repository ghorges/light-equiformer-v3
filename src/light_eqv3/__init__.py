"""Conservative SE(3)-equivariant Transformer interatomic potentials with algebraic kernel fusions."""
from __future__ import annotations

import os
from pathlib import Path

from .calculator import LightEqV3ASECalculator, LightEqV3Potential
from .distill_loss import EquivariantFeatureProjector, KDLossConfig, PhysicsInformedKDLoss
from .model import PRESETS, LightEqV3Config, LightEquiformerV3, load_checkpoint
from .pbc_graph import build_pbc_graph, compute_pbc_edge_vectors
from .teacher import EquiformerV3Teacher


def default_mptrj_dir() -> Path:
    return Path(os.environ.get("MPTRJ_PARQUET_DIR", "data/mptrj_parquet"))


def default_wbm_parquet_path() -> Path:
    return Path(os.environ.get("WBM_SUMMARY_PARQUET", "data/wbm_structures_summary.parquet"))


def default_teacher_dir() -> Path:
    return Path(os.environ.get("EQUIFORMER_V3_TEACHER_DIR", "checkpoints/teachers"))


__all__ = [
    "EquiformerV3Teacher",
    "EquivariantFeatureProjector",
    "KDLossConfig",
    "LightEqV3ASECalculator",
    "LightEqV3Config",
    "LightEqV3Potential",
    "LightEquiformerV3",
    "PRESETS",
    "PhysicsInformedKDLoss",
    "build_pbc_graph",
    "compute_pbc_edge_vectors",
    "default_mptrj_dir",
    "default_teacher_dir",
    "default_wbm_parquet_path",
    "load_checkpoint",
]
