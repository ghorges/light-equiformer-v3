"""High-level NumPy/PyTorch potential evaluator and optional ASE Calculator interface."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from .model import LightEquiformerV3, load_checkpoint

EV_A3_TO_GPA = 160.21766208

try:
    from ase.calculators.calculator import Calculator as _ASEBaseCalculator
    from ase.calculators.calculator import all_changes as _ASE_ALL_CHANGES
    from ase.stress import full_3x3_to_voigt_6_stress as _to_voigt6

    _HAS_ASE = True
except ImportError:
    _ASEBaseCalculator = object  # type: ignore[assignment,misc]
    _ASE_ALL_CHANGES = ["positions", "numbers", "cell", "pbc"]
    _HAS_ASE = False


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype in ("float64", "fp64", "double"):
        return torch.float64
    if dtype in ("float32", "fp32", "single"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


class LightEqV3Potential:
    """Direct single-crystal and MD evaluator for LightEquiformerV3 checkpoints."""

    def __init__(
        self,
        model_or_path: str | Path | LightEquiformerV3,
        device: str = "auto",
        dtype: str | torch.dtype = "float32",
        use_cudagraph: bool = True,
    ) -> None:
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(dtype)
        if isinstance(model_or_path, LightEquiformerV3):
            self.model = model_or_path.to(device=self.device, dtype=self.dtype).eval()
        else:
            self.model = load_checkpoint(model_or_path, device=str(self.device), dtype=self.dtype)
        self.model.use_cudagraph_eval = bool(use_cudagraph) and (self.device.type == "cuda") and (self.dtype == torch.float32)

    def predict(
        self,
        pos: np.ndarray | Sequence[Sequence[float]],
        cell: np.ndarray | Sequence[Sequence[float]],
        atomic_numbers: np.ndarray | Sequence[int],
        pbc: Sequence[bool] = (True, True, True),
        compute_forces: bool = True,
        compute_stress: bool = True,
    ) -> Dict[str, np.ndarray | float]:
        """Evaluate total potential energy (eV), forces (eV/A), and virial stress (eV/A^3 and GPa)."""
        z_t = torch.as_tensor(atomic_numbers, dtype=torch.long, device=self.device)
        n = int(z_t.numel())
        batch = {
            "pos": torch.as_tensor(pos, dtype=self.dtype, device=self.device).reshape(n, 3),
            "atomic_numbers": z_t,
            "cell": torch.as_tensor(cell, dtype=self.dtype, device=self.device).reshape(1, 3, 3),
            "natoms": torch.tensor([n], dtype=torch.long, device=self.device),
            "batch": torch.zeros(n, dtype=torch.long, device=self.device),
            "pbc": torch.as_tensor(pbc, dtype=torch.bool, device=self.device).reshape(1, 3),
        }
        out = self.model(
            batch,
            compute_forces=compute_forces,
            compute_stress=compute_stress,
            create_graph=False,
        )
        res: Dict[str, np.ndarray | float] = {
            "energy": float(out["energy"].detach().cpu().item()),
            "energy_per_atom": float(out["energy"].detach().cpu().item()) / max(1, n),
            "node_energies": out["node_energy"].detach().cpu().numpy().astype(np.float64),
        }
        if compute_forces and "forces" in out:
            res["forces"] = out["forces"].detach().cpu().numpy().astype(np.float64)
        if compute_stress and "stress" in out:
            s_3x3 = out["stress"].detach().cpu().numpy().reshape(3, 3).astype(np.float64)
            res["stress"] = s_3x3
            res["stress_GPa"] = s_3x3 * EV_A3_TO_GPA
        return res


class LightEqV3ASECalculator(_ASEBaseCalculator):
    """Atomic Simulation Environment (ASE) Calculator wrapper for LightEquiformerV3."""

    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(
        self,
        model_path: str | Path | LightEquiformerV3,
        device: str = "auto",
        default_dtype: str = "float32",
        use_cudagraph: bool = True,
        compute_stress: bool = True,
        **kwargs,
    ) -> None:
        if not _HAS_ASE:
            raise ImportError(
                "ASE is required to instantiate LightEqV3ASECalculator. "
                "Install it with `pip install ase` or use `LightEqV3Potential` directly."
            )
        super().__init__(**kwargs)
        self.potential = LightEqV3Potential(
            model_or_path=model_path,
            device=device,
            dtype=default_dtype,
            use_cudagraph=use_cudagraph,
        )
        self.compute_stress = bool(compute_stress)

    def calculate(self, atoms=None, properties=("energy", "forces", "stress"), system_changes=_ASE_ALL_CHANGES) -> None:
        super().calculate(atoms, properties, system_changes)
        want_forces = ("forces" in properties) or ("stress" in properties) or self.compute_stress
        want_stress = (("stress" in properties) or self.compute_stress) and bool(np.any(atoms.get_pbc()))
        pred = self.potential.predict(
            pos=atoms.get_positions(),
            cell=np.asarray(atoms.get_cell()),
            atomic_numbers=atoms.get_atomic_numbers(),
            pbc=atoms.get_pbc(),
            compute_forces=want_forces,
            compute_stress=want_stress,
        )
        e_val = float(pred["energy"])
        self.results["energy"] = e_val
        self.results["free_energy"] = e_val
        self.results["energies"] = np.asarray(pred["node_energies"], dtype=np.float64)
        if "forces" in pred:
            self.results["forces"] = np.asarray(pred["forces"], dtype=np.float64)
        if "stress" in pred:
            self.results["stress"] = _to_voigt6(np.asarray(pred["stress"], dtype=np.float64))
