"""Crystallographic and solid-state physical property benchmark engines.

Implements four solid-state benchmarks via a generic `ef_fn(pos, cell, z) -> (energy_eV, forces_eV_A)`:
  1. Finite-displacement harmonic phonon dispersions, vibrational DOS, and 300 K Helmholtz free energy F_vib
     (Parlinski-Li-Kawazoe minimum-image dynamical matrix with acoustic sum rule on Si, MgO, GaAs, SrTiO3).
  2. Third-order Birch-Murnaghan isothermal equation of state (EOS) and bulk modulus B0 (GPa) on 12 crystals.
  3. Stratified 1,000-crystal WBM FIRE structural relaxation against VASP-DFT hull stability (`Matbench-Discovery`).
  4. BAOAB Langevin NVT superionic solid-electrolyte MD on held-out MPtrj `mp-1097035` (Li20Si3P3S23Cl).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit, minimize_scalar
from scipy.stats import spearmanr

EV_A3_TO_GPA = 160.21766208
VASP_TO_THZ = 15.6333023
THZ_TO_EV = 4.135667696e-3
KB_EV_PER_K = 8.617333262e-5
EV_TO_AMU_A2_FS2 = 0.009648533212331002
E_CHARGE_C = 1.602176634e-19
KB_J_PER_K = 1.380649e-23

STD_MASSES: Dict[int, float] = {
    1: 1.008, 3: 6.94, 5: 10.81, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998,
    11: 22.990, 12: 24.305, 13: 26.982, 14: 28.085, 15: 30.974, 16: 32.06, 17: 35.45,
    19: 39.098, 20: 40.078, 22: 47.867, 29: 63.546, 31: 69.723, 32: 72.63, 33: 74.922,
    38: 87.62, 42: 95.95,
}

UNSUPPORTED_WBM_Z = {2, 10, 18, 36, 54, 84, 85, 86, 87, 88}

EvalEFFn = Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[float, np.ndarray]]


def build_prototype_primitive(
    proto: str,
    a: float,
    z_list: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cell [3,3], pos [N,3], atomic_numbers [N]) for cubic/rhombohedral primitive cells."""
    if proto == "fcc":
        cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
        frac = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    elif proto == "bcc":
        cell = 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]], dtype=np.float64)
        frac = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    elif proto in ("diamond", "zincblende"):
        cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
        frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64)
    elif proto == "rocksalt":
        cell = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
        frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64)
    elif proto == "perovskite":
        cell = a * np.eye(3, dtype=np.float64)
        frac = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unknown crystal prototype: {proto}")

    pos = frac @ cell
    z = np.asarray(z_list, dtype=np.int64)
    assert len(z) == len(pos)
    return cell, pos, z


EOS_12_SPECS: List[Dict[str, object]] = [
    {"name": "C-diamond", "proto": "diamond", "z": [6, 6], "a_guess": 3.572, "dft_B0_GPa": 432.0},
    {"name": "Si", "proto": "diamond", "z": [14, 14], "a_guess": 5.468, "dft_B0_GPa": 88.6},
    {"name": "Ge", "proto": "diamond", "z": [32, 32], "a_guess": 5.763, "dft_B0_GPa": 59.2},
    {"name": "3C-SiC", "proto": "zincblende", "z": [14, 6], "a_guess": 4.380, "dft_B0_GPa": 211.0},
    {"name": "zb-AlN", "proto": "zincblende", "z": [13, 7], "a_guess": 4.402, "dft_B0_GPa": 192.0},
    {"name": "GaAs", "proto": "zincblende", "z": [31, 33], "a_guess": 5.752, "dft_B0_GPa": 60.5},
    {"name": "fcc-Al", "proto": "fcc", "z": [13], "a_guess": 4.042, "dft_B0_GPa": 77.3},
    {"name": "fcc-Cu", "proto": "fcc", "z": [29], "a_guess": 3.635, "dft_B0_GPa": 137.0},
    {"name": "bcc-Mo", "proto": "bcc", "z": [42], "a_guess": 3.163, "dft_B0_GPa": 261.0},
    {"name": "MgO", "proto": "rocksalt", "z": [12, 8], "a_guess": 4.256, "dft_B0_GPa": 150.0},
    {"name": "NaCl", "proto": "rocksalt", "z": [11, 17], "a_guess": 5.696, "dft_B0_GPa": 23.8},
    {"name": "SrTiO3", "proto": "perovskite", "z": [38, 22, 8, 8, 8], "a_guess": 3.943, "dft_B0_GPa": 171.0},
]

PHONON_4_SPECS: List[Dict[str, object]] = [
    {"name": "Si", "proto": "diamond", "z": [14, 14], "a_guess": 5.468, "supercell": (3, 3, 3), "path_type": "fcc"},
    {"name": "MgO", "proto": "rocksalt", "z": [12, 8], "a_guess": 4.256, "supercell": (3, 3, 3), "path_type": "fcc"},
    {"name": "GaAs", "proto": "zincblende", "z": [31, 33], "a_guess": 5.752, "supercell": (3, 3, 3), "path_type": "fcc"},
    {"name": "SrTiO3", "proto": "perovskite", "z": [38, 22, 8, 8, 8], "a_guess": 3.943, "supercell": (2, 2, 2), "path_type": "sc"},
]


def _birch_murnaghan_ev(V: np.ndarray, E0: float, V0: float, B0_ev_a3: float, Bp: float) -> np.ndarray:
    eta = (V0 / V) ** (2.0 / 3.0) - 1.0
    return E0 + (9.0 * V0 * B0_ev_a3 / 16.0) * ((eta ** 3) * Bp + (eta ** 2) * (6.0 - 4.0 * (V0 / V) ** (2.0 / 3.0)))


def run_eos_benchmark(ef_fn: EvalEFFn, specs: Optional[List[Dict[str, object]]] = None) -> Dict[str, object]:
    """Evaluate 11-point Birch-Murnaghan EOS across canonical crystals."""
    active_specs = EOS_12_SPECS if specs is None else specs
    scales = np.linspace(0.94, 1.06, 11, dtype=np.float64)
    crystals_out: Dict[str, Dict[str, object]] = {}
    b0_pred_list, b0_dft_list = [], []
    t0 = time.perf_counter()

    for spec in active_specs:
        name = str(spec["name"])
        proto = str(spec["proto"])
        z_list = list(spec["z"])
        a_ref = float(spec["a_guess"])

        rep = 2 if len(z_list) <= 2 else 1
        vols_pa, energies_pa = [], []
        for s in scales:
            c_p, p_p, z_p = build_prototype_primitive(proto, a_ref * float(s), z_list)
            if rep > 1:
                c_sup, p_sup, z_sup, _ = _make_supercell(c_p, p_p, z_p, (rep, rep, rep))
            else:
                c_sup, p_sup, z_sup = c_p, p_p, z_p
            e_tot, _ = ef_fn(p_sup, c_sup, z_sup)
            n_at = len(z_sup)
            vol_tot = abs(float(np.linalg.det(c_sup)))
            vols_pa.append(vol_tot / n_at)
            energies_pa.append(float(e_tot) / n_at)

        v_arr = np.asarray(vols_pa, dtype=np.float64)
        e_arr = np.asarray(energies_pa, dtype=np.float64)
        idx_min = int(np.argmin(e_arr))
        poly2 = np.polyfit(v_arr - v_arr[idx_min], e_arr, 2)
        b0_init = float(np.clip(2.0 * poly2[0] * v_arr[idx_min], 0.01, 10.0))
        p0 = [float(e_arr[idx_min]), float(v_arr[idx_min]), b0_init, 4.2]
        bounds = (
            [float(e_arr.min() - 5.0), float(v_arr.min() * 0.70), 0.002, 0.5],
            [float(e_arr.max() + 5.0), float(v_arr.max() * 1.35), 15.0, 12.0],
        )
        popt, _ = curve_fit(_birch_murnaghan_ev, v_arr, e_arr, p0=p0, bounds=bounds, maxfev=10000)
        e0_fit, v0_fit, b0_ev, bp_fit = [float(x) for x in popt]
        b0_gpa = b0_ev * EV_A3_TO_GPA
        e_fit = _birch_murnaghan_ev(v_arr, *popt)
        fit_rmse_mev = float(np.sqrt(np.mean((e_arr - e_fit) ** 2)) * 1000.0)

        n_prim = len(z_list)
        v_prim = v0_fit * n_prim
        if proto in ("diamond", "zincblende", "rocksalt", "fcc"):
            a0_eq = (4.0 * v_prim) ** (1.0 / 3.0)
        elif proto == "bcc":
            a0_eq = (2.0 * v_prim) ** (1.0 / 3.0)
        else:
            a0_eq = v_prim ** (1.0 / 3.0)

        dft_b0 = float(spec["dft_B0_GPa"])
        b0_pred_list.append(b0_gpa)
        b0_dft_list.append(dft_b0)
        crystals_out[name] = {
            "V0_A3_atom": round(v0_fit, 4),
            "a0_A": round(float(a0_eq), 4),
            "B0_GPa": round(b0_gpa, 2),
            "B0_prime": round(bp_fit, 3),
            "dft_B0_GPa": dft_b0,
            "fit_rmse_meV_atom": round(fit_rmse_mev, 4),
            "volumes_A3_atom": [round(float(x), 5) for x in v_arr],
            "energies_shift_meV_atom": [round(float((x - e0_fit) * 1000.0), 4) for x in e_arr],
        }

    bp_a = np.asarray(b0_pred_list, dtype=np.float64)
    bd_a = np.asarray(b0_dft_list, dtype=np.float64)
    b0_r2_dft = 1.0 - float(np.sum((bp_a - bd_a) ** 2)) / max(float(np.sum((bd_a - np.mean(bd_a)) ** 2)), 1e-12)
    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "num_crystals": len(active_specs),
        "mae_vs_dft_B0_GPa": round(float(np.mean(np.abs(bp_a - bd_a))), 2),
        "mape_vs_dft_B0_pct": round(float(np.mean(np.abs(bp_a - bd_a) / bd_a) * 100.0), 2),
        "r2_vs_dft_B0": round(float(b0_r2_dft), 4),
        "crystals": crystals_out,
    }


def _make_supercell(
    prim_cell: np.ndarray,
    prim_pos: np.ndarray,
    prim_z: np.ndarray,
    dims: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic supercell with central cell (0,0,0) occupying indices 0 .. n_prim - 1."""
    n1, n2, n3 = dims
    sup_cell = np.diag([n1, n2, n3]).astype(np.float64) @ prim_cell
    pos_list, z_list, r_list = [], [], []
    for i1 in range(n1):
        for i2 in range(n2):
            for i3 in range(n3):
                r_vec = (i1 * prim_cell[0]) + (i2 * prim_cell[1]) + (i3 * prim_cell[2])
                r_list.append(r_vec)
                for k in range(len(prim_z)):
                    pos_list.append(prim_pos[k] + r_vec)
                    z_list.append(int(prim_z[k]))
    return (
        sup_cell,
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(z_list, dtype=np.int64),
        np.asarray(r_list, dtype=np.float64),
    )


def _high_symmetry_qpath(prim_cell: np.ndarray, path_type: str, n_pts_seg: int = 24) -> Tuple[np.ndarray, List[int], List[str]]:
    """Construct Cartesian q-points [N_q, 3] (rad/A) along Brillouin-zone high-symmetry paths."""
    rec_cell = 2.0 * math.pi * np.linalg.inv(prim_cell).T
    if path_type == "fcc":
        pts = {
            "G": np.array([0.0, 0.0, 0.0]),
            "X": np.array([0.5, 0.0, 0.5]),
            "W": np.array([0.5, 0.25, 0.75]),
            "K": np.array([0.375, 0.375, 0.75]),
            "L": np.array([0.5, 0.5, 0.5]),
        }
        seq = ["G", "X", "W", "K", "G", "L"]
        labels = ["Gamma", "X", "W", "K", "Gamma", "L"]
    elif path_type == "sc":
        pts = {
            "G": np.array([0.0, 0.0, 0.0]),
            "X": np.array([0.0, 0.5, 0.0]),
            "M": np.array([0.5, 0.5, 0.0]),
            "R": np.array([0.5, 0.5, 0.5]),
        }
        seq = ["G", "X", "M", "G", "R"]
        labels = ["Gamma", "X", "M", "Gamma", "R"]
    else:
        raise ValueError(f"Unsupported path_type: {path_type}")

    q_cart_list = []
    ticks = [0]
    for s_i in range(len(seq) - 1):
        f0, f1 = pts[seq[s_i]], pts[seq[s_i + 1]]
        alphas = np.linspace(0.0, 1.0, n_pts_seg, endpoint=(s_i == len(seq) - 2))
        for al in alphas:
            q_cart_list.append(((1.0 - al) * f0 + al * f1) @ rec_cell)
        if s_i < len(seq) - 2:
            ticks.append(len(q_cart_list))
    ticks.append(len(q_cart_list) - 1)
    return np.asarray(q_cart_list, dtype=np.float64), ticks, labels


def run_phonon_benchmark(
    ef_fn: EvalEFFn,
    delta: float = 0.015,
    specs: Optional[List[Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Compute finite-displacement harmonic phonon dispersions and 300 K vibrational thermodynamics."""
    active_specs = PHONON_4_SPECS if specs is None else specs
    t0 = time.perf_counter()
    crystals_out: Dict[str, Dict[str, object]] = {}

    img_shifts = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=np.float64,
    )

    for spec in active_specs:
        name = str(spec["name"])
        proto = str(spec["proto"])
        z_list = list(spec["z"])
        a_guess = float(spec["a_guess"])
        dims = tuple(spec["supercell"])
        path_type = str(spec["path_type"])

        def _e_of_a(a_val: float) -> float:
            c_p, p_p, z_p = build_prototype_primitive(proto, float(a_val), z_list)
            c_s, p_s, z_s, _ = _make_supercell(c_p, p_p, z_p, dims)
            e_val, _ = ef_fn(p_s, c_s, z_s)
            return float(e_val)

        opt = minimize_scalar(_e_of_a, bounds=(a_guess * 0.96, a_guess * 1.04), method="bounded", options={"xatol": 2e-4})
        a0_eq = float(opt.x)

        prim_cell, prim_pos, prim_z = build_prototype_primitive(proto, a0_eq, z_list)
        sup_cell, sup_pos0, sup_z, r_cells = _make_supercell(prim_cell, prim_pos, prim_z, dims)
        n_prim = len(prim_z)
        n_cells = len(r_cells)
        masses = np.array([STD_MASSES[int(z)] for z in prim_z], dtype=np.float64)

        phi = np.zeros((n_prim, 3, n_cells, n_prim, 3), dtype=np.float64)
        for kappa in range(n_prim):
            for alpha in range(3):
                p_plus = sup_pos0.copy()
                p_minus = sup_pos0.copy()
                p_plus[kappa, alpha] += delta
                p_minus[kappa, alpha] -= delta
                _, f_plus = ef_fn(p_plus, sup_cell, sup_z)
                _, f_minus = ef_fn(p_minus, sup_cell, sup_z)
                df = -(f_plus - f_minus) / (2.0 * delta)
                phi[kappa, alpha] = df.reshape(n_cells, n_prim, 3)

        for kappa in range(n_prim):
            sum_over_all = phi[kappa].sum(axis=(1, 2))
            phi[kappa, :, 0, kappa, :] -= sum_over_all

        sup_shifts = img_shifts @ sup_cell
        min_vecs: List[List[List[np.ndarray]]] = [[[None for _ in range(n_prim)] for _ in range(n_cells)] for _ in range(n_prim)]
        for k1 in range(n_prim):
            for l_idx in range(n_cells):
                for k2 in range(n_prim):
                    base_d = r_cells[l_idx] + prim_pos[k2] - prim_pos[k1]
                    cand = base_d[None, :] + sup_shifts
                    dists = np.linalg.norm(cand, axis=-1)
                    d_min = float(dists.min())
                    lat_vecs = cand[dists <= d_min + 1e-4] - (prim_pos[k2] - prim_pos[k1])[None, :]
                    min_vecs[k1][l_idx][k2] = lat_vecs

        inv_sqrt_m = 1.0 / np.sqrt(masses)

        def _freqs_at_qpoints(q_cart_arr: np.ndarray, zero_gamma_acoustic: bool = False) -> np.ndarray:
            out_thz = np.zeros((len(q_cart_arr), 3 * n_prim), dtype=np.float64)
            for q_i, q_vec in enumerate(q_cart_arr):
                dyn = np.zeros((3 * n_prim, 3 * n_prim), dtype=np.complex128)
                for k1 in range(n_prim):
                    for k2 in range(n_prim):
                        blk = np.zeros((3, 3), dtype=np.complex128)
                        for l_idx in range(n_cells):
                            lvs = min_vecs[k1][l_idx][k2]
                            phase = np.exp(1j * (lvs @ q_vec)).mean()
                            blk += phi[k1, :, l_idx, k2, :] * phase
                        blk *= inv_sqrt_m[k1] * inv_sqrt_m[k2]
                        dyn[3 * k1 : 3 * k1 + 3, 3 * k2 : 3 * k2 + 3] = blk
                dyn = 0.5 * (dyn + dyn.conj().T)
                eigvals = np.linalg.eigvalsh(dyn)
                freqs = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * VASP_TO_THZ
                if zero_gamma_acoustic and float(np.linalg.norm(q_vec)) < 1e-9:
                    idx_small = np.argsort(np.abs(freqs))[:3]
                    freqs[idx_small] = 0.0
                    freqs.sort()
                out_thz[q_i] = freqs
            return out_thz

        q_band, q_ticks, q_labels = _high_symmetry_qpath(prim_cell, path_type, n_pts_seg=22)
        bands_thz = _freqs_at_qpoints(q_band, zero_gamma_acoustic=True)

        rec_cell = 2.0 * math.pi * np.linalg.inv(prim_cell).T
        grid_1d = (np.arange(9, dtype=np.float64) + 0.5) / 9.0 - 0.5
        g1, g2, g3 = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        q_mesh_frac = np.stack([g1.ravel(), g2.ravel(), g3.ravel()], axis=-1)
        q_mesh_cart = q_mesh_frac @ rec_cell
        mesh_thz = _freqs_at_qpoints(q_mesh_cart, zero_gamma_acoustic=False)

        temp_k = 300.0
        pos_mask = mesh_thz > 0.08
        hv = mesh_thz[pos_mask] * THZ_TO_EV
        x = hv / (KB_EV_PER_K * temp_k)
        f_modes = 0.5 * hv + (KB_EV_PER_K * temp_k) * np.log1p(-np.exp(-x))
        cv_modes = (x ** 2) * np.exp(x) / ((np.exp(x) - 1.0) ** 2)
        f_vib_mev_atom = float(f_modes.sum() / (len(q_mesh_cart) * n_prim)) * 1000.0
        cv_kb_atom = float(cv_modes.sum() / (len(q_mesh_cart) * n_prim))
        imag_frac = float(np.mean(mesh_thz < -0.15))

        dos_edges = np.linspace(0.0, float(max(8.0, bands_thz.max() * 1.08)), 70)
        dos_centers = 0.5 * (dos_edges[:-1] + dos_edges[1:])
        dos_hist, _ = np.histogram(mesh_thz.ravel(), bins=dos_edges, density=True)

        crystals_out[name] = {
            "a0_eq_A": round(a0_eq, 4),
            "max_freq_THz": round(float(bands_thz.max()), 3),
            "min_freq_THz": round(float(bands_thz.min()), 3),
            "imaginary_mode_fraction": round(imag_frac, 5),
            "F_vib_300K_meV_atom": round(f_vib_mev_atom, 3),
            "C_v_300K_kB_atom": round(cv_kb_atom, 4),
            "q_ticks": q_ticks,
            "q_labels": q_labels,
            "bands_THz": np.round(bands_thz, 4).tolist(),
            "dos_freq_THz": np.round(dos_centers, 4).tolist(),
            "dos_density": np.round(dos_hist, 5).tolist(),
        }

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "delta_A": delta,
        "crystals": crystals_out,
    }


def build_or_load_wbm_1000_manifest(
    wbm_parquet_path: Path,
    manifest_path: Path,
    n_total: int = 1000,
    seed: int = 20261205,
) -> List[Dict[str, object]]:
    """Load or build the deterministic 1,000-crystal WBM manifest stratified across steps 1..5."""
    import torch

    if manifest_path.exists():
        return list(torch.load(manifest_path, map_location="cpu", weights_only=False))

    import pyarrow.parquet as pq

    cols = [
        "material_id",
        "formula",
        "numbers",
        "positions",
        "cell",
        "pbc",
        "wbm_total_energy",
        "e_above_hull_mp2020_corrected_ppd_mp",
    ]
    tbl = pq.read_table(wbm_parquet_path, columns=cols)
    rng = np.random.RandomState(seed)

    by_step: Dict[str, List[int]] = {str(k): [] for k in range(1, 6)}
    mids = tbl["material_id"].to_pylist()
    nums_col = tbl["numbers"].to_pylist()
    ehull_col = tbl["e_above_hull_mp2020_corrected_ppd_mp"].to_pylist()
    etot_col = tbl["wbm_total_energy"].to_pylist()

    for i, mid in enumerate(mids):
        parts = str(mid).split("-")
        if len(parts) < 3 or parts[1] not in by_step:
            continue
        nums = nums_col[i]
        if nums is None or len(nums) < 4 or len(nums) > 28:
            continue
        if any((int(z) <= 0 or int(z) > 94 or int(z) in UNSUPPORTED_WBM_Z) for z in nums):
            continue
        if ehull_col[i] is None or etot_col[i] is None or not (math.isfinite(ehull_col[i]) and math.isfinite(etot_col[i])):
            continue
        by_step[parts[1]].append(i)

    per_step = n_total // 5
    manifest: List[Dict[str, object]] = []
    for step_k in ("1", "2", "3", "4", "5"):
        pool = by_step[step_k]
        perm = rng.permutation(len(pool))
        kept = 0
        for p_idx in perm:
            row_i = pool[int(p_idx)]
            pos_dft = np.asarray(tbl["positions"][row_i].as_py(), dtype=np.float32)
            cell = np.asarray(tbl["cell"][row_i].as_py(), dtype=np.float32).reshape(3, 3)
            pbc = np.asarray(tbl["pbc"][row_i].as_py(), dtype=bool)
            if not (np.isfinite(pos_dft).all() and np.isfinite(cell).all() and abs(np.linalg.det(cell)) > 4.0):
                continue
            rattle = rng.normal(0.0, 0.08, size=pos_dft.shape).astype(np.float32)
            rattle -= rattle.mean(axis=0, keepdims=True)
            manifest.append({
                "mp_id": str(mids[row_i]),
                "wbm_step": int(step_k),
                "formula": str(tbl["formula"][row_i].as_py()),
                "atomic_numbers": np.asarray(nums_col[row_i], dtype=np.int64),
                "pos_dft": pos_dft,
                "pos_init": (pos_dft + rattle).astype(np.float32),
                "cell": cell,
                "pbc": pbc,
                "num_atoms": len(nums_col[row_i]),
                "wbm_total_energy": float(etot_col[row_i]),
                "e_above_hull_dft": float(ehull_col[row_i]),
            })
            kept += 1
            if kept >= per_step:
                break

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(manifest, manifest_path)
    return manifest


def _min_image_rmsd(pos_a: np.ndarray, pos_b: np.ndarray, cell: np.ndarray) -> float:
    inv_cell = np.linalg.inv(cell.astype(np.float64))
    dfrac = (pos_a.astype(np.float64) - pos_b.astype(np.float64)) @ inv_cell
    dfrac -= np.round(dfrac)
    dfrac -= dfrac.mean(axis=0, keepdims=True)
    dcart = dfrac @ cell.astype(np.float64)
    return float(np.sqrt(np.mean(np.sum(dcart ** 2, axis=-1))))


def fire_relax_single(
    ef_fn: EvalEFFn,
    pos_init: np.ndarray,
    cell: np.ndarray,
    z: np.ndarray,
    fmax_tol: float = 0.05,
    max_steps: int = 45,
) -> Dict[str, object]:
    """Conservative FIRE atomic relaxation at fixed lattice vectors."""
    pos = pos_init.astype(np.float64).copy()
    c64 = cell.astype(np.float64)
    dt, dt_max = 0.1, 0.45
    alpha, alpha_start = 0.1, 0.1
    f_inc, f_dec, f_alpha, n_min = 1.1, 0.5, 0.99, 5
    n_pos = 0
    max_move = 0.2
    vel = np.zeros_like(pos)

    t0 = time.perf_counter()
    energy, forces = ef_fn(pos, c64, z)
    fmax = float(np.linalg.norm(forces, axis=-1).max())
    steps = 0
    converged = fmax <= fmax_tol

    while (not converged) and steps < max_steps:
        p_dot = float(np.sum(vel * forces))
        if p_dot > 0.0:
            vn = float(np.linalg.norm(vel))
            fn = float(np.linalg.norm(forces))
            if fn > 1e-12:
                vel = (1.0 - alpha) * vel + alpha * (vn / fn) * forces
            n_pos += 1
            if n_pos > n_min:
                dt = min(dt * f_inc, dt_max)
                alpha *= f_alpha
        else:
            vel[:] = 0.0
            dt *= f_dec
            alpha = alpha_start
            n_pos = 0

        vel = vel + dt * forces
        dr = dt * vel
        sn = float(np.linalg.norm(dr, axis=-1).max())
        if sn > max_move:
            dr *= max_move / sn
        pos = pos + dr
        energy, forces = ef_fn(pos, c64, z)
        fmax = float(np.linalg.norm(forces, axis=-1).max())
        steps += 1
        if fmax <= fmax_tol:
            converged = True

    return {
        "pos_final": pos.astype(np.float32),
        "energy_final": float(energy),
        "fmax_final": fmax,
        "steps": steps,
        "converged": converged,
        "wall_seconds": time.perf_counter() - t0,
    }


def run_wbm_1000_benchmark(
    ef_fn: EvalEFFn,
    manifest: List[Dict[str, object]],
    max_crystals: Optional[int] = None,
    max_steps: int = 45,
) -> Dict[str, object]:
    """Run FIRE relaxation on WBM crystals and score stability metrics against VASP-DFT hull energies."""
    sub = manifest[:max_crystals] if max_crystals is not None else manifest
    ehull_pred, ehull_true = [], []
    e_err_pa_mev = []
    rmsd_vs_dft = []
    conv_flags, steps_list = [], []
    per_step_err: Dict[int, List[float]] = {k: [] for k in range(1, 6)}

    t0 = time.perf_counter()
    for rec in sub:
        rel = fire_relax_single(
            ef_fn,
            pos_init=np.asarray(rec["pos_init"]),
            cell=np.asarray(rec["cell"]),
            z=np.asarray(rec["atomic_numbers"]),
            fmax_tol=0.05,
            max_steps=max_steps,
        )
        n_at = int(rec["num_atoms"])
        de_pa = (rel["energy_final"] - float(rec["wbm_total_energy"])) / float(n_at)
        eh_t = float(rec["e_above_hull_dft"])
        eh_p = eh_t + de_pa

        ehull_true.append(eh_t)
        ehull_pred.append(eh_p)
        e_err_pa_mev.append(abs(de_pa) * 1000.0)
        per_step_err[int(rec["wbm_step"])].append(abs(de_pa) * 1000.0)
        rmsd_vs_dft.append(_min_image_rmsd(rel["pos_final"], np.asarray(rec["pos_dft"]), np.asarray(rec["cell"])))
        conv_flags.append(1.0 if rel["converged"] else 0.0)
        steps_list.append(rel["steps"])

    wall_s = time.perf_counter() - t0
    ep = np.asarray(ehull_pred, dtype=np.float64)
    et = np.asarray(ehull_true, dtype=np.float64)
    de = ep - et

    y_true = et <= 0.0
    y_pred = ep <= 0.0
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum((~y_true) & y_pred))
    fn = int(np.sum(y_true & (~y_pred)))
    tn = int(np.sum((~y_true) & (~y_pred)))
    prec = tp / max(1, tp + fp)
    rec_s = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec_s) / max(1e-12, prec + rec_s)
    daf = prec / max(1e-12, float(np.mean(y_true)))

    ehull_r2 = 1.0 - float(np.sum(de ** 2)) / max(float(np.sum((et - np.mean(et)) ** 2)), 1e-12)
    spearman_rho = float(spearmanr(et, ep).statistic)

    return {
        "num_crystals": len(sub),
        "wall_seconds": round(wall_s, 2),
        "mean_seconds_per_crystal": round(wall_s / max(1, len(sub)), 4),
        "mean_fire_steps": round(float(np.mean(steps_list)), 2),
        "convergence_rate": round(float(np.mean(conv_flags)), 4),
        "e_hull_mae_meV_atom": round(float(np.mean(np.abs(de)) * 1000.0), 2),
        "e_hull_rmse_meV_atom": round(float(np.sqrt(np.mean(de ** 2)) * 1000.0), 2),
        "e_hull_r2_exact": round(float(ehull_r2), 4),
        "spearman_rho": round(spearman_rho, 4),
        "stability_f1": round(float(f1), 4),
        "stability_precision": round(float(prec), 4),
        "stability_recall": round(float(rec_s), 4),
        "stability_accuracy": round(float((tp + tn) / max(1, len(sub))), 4),
        "discovery_acceleration_factor": round(float(daf), 3),
        "rmsd_vs_dft_mean_A": round(float(np.mean(rmsd_vs_dft)), 4),
        "rmsd_vs_dft_median_A": round(float(np.median(rmsd_vs_dft)), 4),
        "mae_by_wbm_step_meV_atom": {
            f"step_{k}": round(float(np.mean(v)), 2) for k, v in per_step_err.items() if v
        },
    }


def load_superionic_electrolyte(test_parquet_path: Path, mp_id: str = "mp-1097035") -> Dict[str, object]:
    """Load held-out Cl-doped silicon-LGPS superionic solid electrolyte (Li20Si3P3S23Cl) from MPtrj test."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(test_parquet_path, columns=["mp_id", "numbers", "positions", "cell", "pbc"])
    mids = tbl["mp_id"].to_pylist()
    for i, mid in enumerate(mids):
        if str(mid) == mp_id:
            return {
                "mp_id": mp_id,
                "atomic_numbers": np.asarray(tbl["numbers"][i].as_py(), dtype=np.int64),
                "pos": np.asarray(tbl["positions"][i].as_py(), dtype=np.float64),
                "cell": np.asarray(tbl["cell"][i].as_py(), dtype=np.float64).reshape(3, 3),
                "pbc": np.asarray(tbl["pbc"][i].as_py(), dtype=bool),
            }
    raise KeyError(f"Could not find {mp_id} in {test_parquet_path}")


def _partial_rdf_triclinic(
    frames_pos: List[np.ndarray],
    cell: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    r_max: float = 5.2,
    n_bins: int = 104,
) -> Tuple[List[float], List[float]]:
    inv_cell = np.linalg.inv(cell)
    vol = abs(float(np.linalg.det(cell)))
    edges = np.linspace(0.0, r_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist = np.zeros(n_bins, dtype=np.float64)
    same_species = np.array_equal(idx_a, idx_b)

    for pos in frames_pos:
        pa = pos[idx_a]
        pb = pos[idx_b]
        diff_frac = (pa[:, None, :] - pb[None, :, :]) @ inv_cell
        diff_frac -= np.round(diff_frac)
        diff_cart = diff_frac @ cell
        dists = np.linalg.norm(diff_cart, axis=-1)
        if same_species:
            dists = dists[np.triu_indices(len(idx_a), k=1)]
            h, _ = np.histogram(dists, bins=edges)
            hist += 2.0 * h
        else:
            h, _ = np.histogram(dists.ravel(), bins=edges)
            hist += h

    hist /= max(1, len(frames_pos))
    rho_b = len(idx_b) / vol
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g_r = hist / np.maximum(len(idx_a) * rho_b * shell_vol, 1e-12)
    return np.round(centers, 4).tolist(), np.round(g_r, 4).tolist()


def run_superionic_md_benchmark(
    ef_fn: EvalEFFn,
    electrolyte_rec: Dict[str, object],
    steps: int = 50000,
    dt_fs: float = 1.0,
    temp_k: float = 700.0,
    gamma_fs_inv: float = 0.002,
    stride: int = 20,
    seed: int = 20261208,
) -> Dict[str, object]:
    """BAOAB Langevin NVT MD measuring Li+ MSD(t), Einstein diffusivity, Nernst-Einstein conductivity, and RDFs."""
    z = np.asarray(electrolyte_rec["atomic_numbers"], dtype=np.int64)
    cell = np.asarray(electrolyte_rec["cell"], dtype=np.float64)
    rel = fire_relax_single(ef_fn, np.asarray(electrolyte_rec["pos"]), cell, z, fmax_tol=0.03, max_steps=60)
    pos_unwrap = rel["pos_final"].astype(np.float64).copy()

    n = len(z)
    masses = np.array([STD_MASSES[int(zi)] for zi in z], dtype=np.float64)
    rng = np.random.RandomState(seed)

    vel_std = np.sqrt(KB_EV_PER_K * temp_k * EV_TO_AMU_A2_FS2 / masses)
    vel = rng.normal(0.0, 1.0, size=(n, 3)) * vel_std[:, None]
    vel -= (masses[:, None] * vel).sum(axis=0, keepdims=True) / masses.sum()

    c1 = math.exp(-gamma_fs_inv * dt_fs)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))

    idx_li = np.where(z == 3)[0]
    idx_host = np.where((z == 14) | (z == 15))[0]
    idx_s = np.where(z == 16)[0]

    _, forces = ef_fn(pos_unwrap, cell, z)
    acc = (forces / masses[:, None]) * EV_TO_AMU_A2_FS2

    traj_unwrap: List[np.ndarray] = []
    rdf_frames: List[np.ndarray] = []
    temps_k: List[float] = []

    n_equil = min(1000, max(200, steps // 10))
    t0 = time.perf_counter()
    total_loop = n_equil + steps
    aborted = False

    for st_i in range(total_loop):
        vel = vel + 0.5 * dt_fs * acc
        pos_unwrap = pos_unwrap + 0.5 * dt_fs * vel
        noise = rng.normal(0.0, 1.0, size=(n, 3)) * vel_std[:, None]
        vel = c1 * vel + c2 * noise
        vel -= (masses[:, None] * vel).sum(axis=0, keepdims=True) / masses.sum()
        pos_unwrap = pos_unwrap + 0.5 * dt_fs * vel

        pe, forces = ef_fn(pos_unwrap, cell, z)
        if not (math.isfinite(pe) and np.isfinite(forces).all()) or float(np.linalg.norm(forces, axis=-1).max()) > 120.0:
            aborted = True
            break
        acc = (forces / masses[:, None]) * EV_TO_AMU_A2_FS2
        vel = vel + 0.5 * dt_fs * acc

        if st_i >= n_equil:
            prod_i = st_i - n_equil
            if prod_i % stride == 0:
                ke = 0.5 * float(np.sum(masses[:, None] * (vel ** 2))) / EV_TO_AMU_A2_FS2
                temps_k.append((2.0 * ke) / (3.0 * (n - 1) * KB_EV_PER_K))
                traj_unwrap.append(pos_unwrap.copy())
            if prod_i >= steps // 3 and prod_i % (stride * 5) == 0:
                rdf_frames.append(pos_unwrap.copy())

    wall_s = time.perf_counter() - t0
    prod_steps_done = len(traj_unwrap) * stride
    ns_per_day = ((total_loop * dt_fs * 1e-6) / max(wall_s, 1e-6)) * 86400.0

    traj_arr = np.asarray(traj_unwrap, dtype=np.float64)
    m_frames = len(traj_arr)
    max_lag = max(2, m_frames // 2)
    lag_indices = np.unique(np.linspace(1, max_lag, min(120, max_lag), dtype=int))
    tau_ps = (lag_indices * stride * dt_fs) / 1000.0
    msd_li, msd_host, msd_s = [], [], []
    for lag in lag_indices:
        disp_sq = np.sum((traj_arr[lag:] - traj_arr[:-lag]) ** 2, axis=-1)
        mean_atom = disp_sq.mean(axis=0)
        msd_li.append(float(mean_atom[idx_li].mean()))
        msd_host.append(float(mean_atom[idx_host].mean()))
        msd_s.append(float(mean_atom[idx_s].mean()))

    tau_arr = np.asarray(tau_ps, dtype=np.float64)
    msd_li_arr = np.asarray(msd_li, dtype=np.float64)
    fit_mask = tau_arr >= max(0.5, 0.25 * float(tau_arr.max()))
    slope_a2_ps = float(np.polyfit(tau_arr[fit_mask], msd_li_arr[fit_mask], 1)[0]) if np.sum(fit_mask) >= 3 else 0.0
    d_li_cm2_s = max(0.0, (slope_a2_ps / 6.0) * 1e-4)

    vol_m3 = abs(float(np.linalg.det(cell))) * 1e-30
    d_m2_s = d_li_cm2_s * 1e-4
    sigma_s_per_m = (len(idx_li) * (E_CHARGE_C ** 2) * d_m2_s) / (vol_m3 * KB_J_PER_K * temp_k)
    sigma_ms_per_cm = sigma_s_per_m * 10.0

    r_lis, g_lis = _partial_rdf_triclinic(rdf_frames if rdf_frames else traj_unwrap[-20:], cell, idx_li, idx_s)
    r_ps, g_ps = _partial_rdf_triclinic(rdf_frames if rdf_frames else traj_unwrap[-20:], cell, idx_host, idx_s)

    return {
        "mp_id": str(electrolyte_rec["mp_id"]),
        "formula": "Li20Si3P3S23Cl",
        "num_atoms": n,
        "temp_target_K": temp_k,
        "temp_mean_K": round(float(np.mean(temps_k)), 1) if temps_k else 0.0,
        "production_ps": round((prod_steps_done * dt_fs) / 1000.0, 2),
        "aborted": aborted,
        "wall_seconds": round(wall_s, 2),
        "ms_per_step": round((wall_s / max(1, total_loop)) * 1000.0, 3),
        "throughput_ns_per_day": round(ns_per_day, 3),
        "D_Li_cm2_per_s": float(f"{d_li_cm2_s:.4e}"),
        "sigma_NE_mS_per_cm": round(float(sigma_ms_per_cm), 2),
        "final_MSD_Li_A2": round(float(msd_li[-1]), 4),
        "final_MSD_SiP_host_A2": round(float(msd_host[-1]), 4),
        "tau_ps": np.round(tau_arr, 4).tolist(),
        "msd_Li_A2": np.round(msd_li_arr, 4).tolist(),
        "msd_SiP_host_A2": np.round(msd_host, 4).tolist(),
        "msd_S_A2": np.round(msd_s, 4).tolist(),
        "rdf_r_A": r_lis,
        "rdf_g_LiS": g_lis,
        "rdf_g_SiPS": g_ps,
    }
