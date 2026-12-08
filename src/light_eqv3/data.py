"""MPtrj Parquet dataset loading, element-stratified splitting, and dynamic atom-budget batching."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import default_mptrj_dir

REQUIRED_COLUMNS = [
    "mp_id",
    "numbers",
    "positions",
    "forces",
    "cell",
    "pbc",
    "energy",
    "corrected_total_energy",
    "stress",
    "num_atoms",
]


def load_parquet_subset_to_memory(
    parquet_paths: Sequence[str | Path],
    selected_indices: Optional[Dict[str, np.ndarray]] = None,
    max_atoms: int = 128,
    energy_col: str = "corrected_total_energy",
    limit: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Load selected MPtrj Parquet rows into compact NumPy record dictionaries."""
    import pyarrow.parquet as pq

    records: List[Dict[str, object]] = []
    cols = list(dict.fromkeys(REQUIRED_COLUMNS + [energy_col]))

    for path in parquet_paths:
        p = Path(path)
        fname = p.name
        if selected_indices is not None and fname not in selected_indices:
            continue
        table = pq.read_table(p, columns=cols)
        if selected_indices is not None:
            idx = selected_indices[fname]
            if len(idx) == 0:
                continue
            table = table.take(idx.tolist())

        mp_ids = table["mp_id"].to_pylist()
        numbers = table["numbers"].to_pylist()
        positions = table["positions"].to_pylist()
        forces = table["forces"].to_pylist()
        cells = table["cell"].to_pylist()
        pbcs = table["pbc"].to_pylist()
        energies = table[energy_col].to_numpy(zero_copy_only=False)
        stresses = table["stress"].to_pylist()
        natoms_arr = table["num_atoms"].to_numpy(zero_copy_only=False)

        for i in range(len(mp_ids)):
            n = int(natoms_arr[i])
            if n <= 0 or n > max_atoms:
                continue
            pos = np.asarray(positions[i], dtype=np.float32)
            frc = np.asarray(forces[i], dtype=np.float32)
            cell = np.asarray(cells[i], dtype=np.float32).reshape(3, 3)
            stress = np.asarray(stresses[i], dtype=np.float32).reshape(3, 3)
            e_val = float(energies[i])
            if not (
                np.isfinite(e_val)
                and np.isfinite(pos).all()
                and np.isfinite(frc).all()
                and np.isfinite(cell).all()
                and np.isfinite(stress).all()
                and abs(np.linalg.det(cell)) > 1e-3
            ):
                continue
            records.append({
                "mp_id": mp_ids[i],
                "atomic_numbers": np.asarray(numbers[i], dtype=np.int64),
                "pos": pos,
                "forces": frc,
                "cell": cell,
                "pbc": np.asarray(pbcs[i], dtype=bool),
                "energy": e_val,
                "stress": stress,
                "num_atoms": n,
            })
            if limit is not None and len(records) >= limit:
                return records
    return records


def build_stratified_mptrj_index(
    out_path: str | Path,
    target_frames: int = 50000,
    max_atoms: int = 96,
    seed: int = 20261128,
    parquet_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Build deterministic element-stratified MPtrj training subset index disjoint from val/test mp_ids."""
    import pyarrow.parquet as pq

    if parquet_dir is None:
        parquet_dir = default_mptrj_dir()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)

    forbidden_ids = set()
    for pat in ("val-*.parquet", "test-*.parquet"):
        for f in sorted(glob.glob(str(parquet_dir / pat))):
            t = pq.read_table(f, columns=["mp_id"])
            forbidden_ids.update(t["mp_id"].to_pylist())

    train_files = sorted(glob.glob(str(parquet_dir / "train-*.parquet")))
    if not train_files:
        raise FileNotFoundError(f"No train-*.parquet shards found in {parquet_dir}")

    shard_rows: List[Tuple[str, int, str, int, Tuple[int, ...]]] = []
    elem_counts = np.zeros(120, dtype=np.int64)
    for f in train_files:
        fname = Path(f).name
        t = pq.read_table(f, columns=["mp_id", "num_atoms", "numbers"])
        mp_ids = t["mp_id"].to_pylist()
        natoms = t["num_atoms"].to_numpy(zero_copy_only=False)
        nums = t["numbers"].to_pylist()
        for idx in range(len(mp_ids)):
            n = int(natoms[idx])
            mid = mp_ids[idx]
            if n <= 0 or n > max_atoms or mid in forbidden_ids:
                continue
            uniq_z = tuple(sorted(set(int(z) for z in nums[idx])))
            for z in uniq_z:
                if 0 < z < 120:
                    elem_counts[z] += 1
            shard_rows.append((fname, idx, mid, n, uniq_z))

    perm = rng.permutation(len(shard_rows))
    first_per_mp: List[int] = []
    extra_per_mp: List[int] = []
    seen_mp = set()
    for p_i in perm:
        mid = shard_rows[p_i][2]
        if mid not in seen_mp:
            seen_mp.add(mid)
            first_per_mp.append(int(p_i))
        else:
            extra_per_mp.append(int(p_i))

    chosen_set = set()
    chosen: List[int] = []
    elem_to_candidates: Dict[int, List[int]] = {}
    for idx_in_list in first_per_mp:
        for z in shard_rows[idx_in_list][4]:
            elem_to_candidates.setdefault(z, []).append(idx_in_list)

    present_elements = sorted(elem_to_candidates.keys(), key=lambda z: elem_counts[z])
    min_per_elem = max(50, target_frames // (max(1, len(present_elements)) * 2))
    for z in present_elements:
        cands = elem_to_candidates[z]
        added = 0
        for ci in cands:
            if ci in chosen_set:
                added += 1
                if added >= min_per_elem:
                    break
                continue
            chosen_set.add(ci)
            chosen.append(ci)
            added += 1
            if added >= min_per_elem or len(chosen) >= target_frames:
                break
        if len(chosen) >= target_frames:
            break

    for pool in (first_per_mp, extra_per_mp):
        if len(chosen) >= target_frames:
            break
        for ci in pool:
            if ci not in chosen_set:
                chosen_set.add(ci)
                chosen.append(ci)
                if len(chosen) >= target_frames:
                    break

    by_shard: Dict[str, List[int]] = {}
    covered_elements = set()
    chosen_mp_ids = set()
    for ci in chosen:
        fname, row_idx, mid, _, uniq_z = shard_rows[ci]
        by_shard.setdefault(fname, []).append(row_idx)
        covered_elements.update(uniq_z)
        chosen_mp_ids.add(mid)

    by_shard_sorted = {k: sorted(v) for k, v in sorted(by_shard.items())}
    summary = {
        "seed": seed,
        "target_frames": target_frames,
        "actual_frames": len(chosen),
        "unique_mp_ids": len(chosen_mp_ids),
        "max_atoms": max_atoms,
        "covered_elements_count": len(covered_elements),
        "covered_elements": sorted(covered_elements),
        "forbidden_val_test_mp_ids": len(forbidden_ids),
        "shards": {k: len(v) for k, v in by_shard_sorted.items()},
    }
    np.savez_compressed(
        out_path,
        **{k: np.asarray(v, dtype=np.int64) for k, v in by_shard_sorted.items()},
    )
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def collate_crystal_batch(records: Sequence[Dict[str, object]], device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    """Collate crystal record dicts into a batched PyTorch dictionary."""
    pos_list = []
    z_list = []
    f_list = []
    cell_list = []
    pbc_list = []
    e_list = []
    s_list = []
    natoms_list = []
    batch_list = []

    has_f = "forces" in records[0] and records[0]["forces"] is not None
    has_e = "energy" in records[0] and records[0]["energy"] is not None
    has_s = "stress" in records[0] and records[0]["stress"] is not None

    for g_idx, rec in enumerate(records):
        z = torch.as_tensor(rec["atomic_numbers"], dtype=torch.long)
        n = int(z.numel())
        pos_list.append(torch.as_tensor(rec["pos"], dtype=torch.float32))
        z_list.append(z)
        cell_list.append(torch.as_tensor(rec["cell"], dtype=torch.float32).reshape(1, 3, 3))
        pbc_list.append(torch.as_tensor(rec.get("pbc", [True, True, True]), dtype=torch.bool).reshape(1, 3))
        natoms_list.append(n)
        batch_list.append(torch.full((n,), g_idx, dtype=torch.long))
        if has_f:
            f_list.append(torch.as_tensor(rec["forces"], dtype=torch.float32))
        if has_e:
            e_list.append(float(rec["energy"]))
        if has_s:
            s_list.append(torch.as_tensor(rec["stress"], dtype=torch.float32).reshape(1, 3, 3))

    out: Dict[str, torch.Tensor] = {
        "pos": torch.cat(pos_list, dim=0).to(device),
        "atomic_numbers": torch.cat(z_list, dim=0).to(device),
        "cell": torch.cat(cell_list, dim=0).to(device),
        "pbc": torch.cat(pbc_list, dim=0).to(device),
        "natoms": torch.tensor(natoms_list, dtype=torch.long, device=device),
        "batch": torch.cat(batch_list, dim=0).to(device),
    }
    if has_e:
        out["energy"] = torch.tensor(e_list, dtype=torch.float32, device=device)
    if has_f:
        out["forces"] = torch.cat(f_list, dim=0).to(device)
    if has_s:
        out["stress"] = torch.cat(s_list, dim=0).to(device)
    return out


def iter_atom_budget_batches(
    records: Sequence[Dict[str, object]],
    max_atoms_per_batch: int = 256,
    max_graphs_per_batch: int = 16,
    shuffle: bool = True,
    rng: Optional[np.random.RandomState] = None,
) -> Iterator[List[Dict[str, object]]]:
    """Yield dynamic batches bounded by total atom count and maximum graph count."""
    n = len(records)
    order = rng.permutation(n) if (shuffle and rng is not None) else (np.random.permutation(n) if shuffle else np.arange(n))
    cur: List[Dict[str, object]] = []
    cur_atoms = 0
    for idx in order:
        rec = records[int(idx)]
        na = int(rec["num_atoms"])
        if cur and (cur_atoms + na > max_atoms_per_batch or len(cur) >= max_graphs_per_batch):
            yield cur
            cur = []
            cur_atoms = 0
        cur.append(rec)
        cur_atoms += na
    if cur:
        yield cur


def fit_element_energy_references(records: Sequence[Dict[str, object]], max_num_elements: int = 128, ridge: float = 1e-4) -> torch.Tensor:
    """Fit per-element linear reference energies on a training split via ridge regression."""
    n = len(records)
    X = np.zeros((n, max_num_elements), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    for i, rec in enumerate(records):
        z = np.asarray(rec["atomic_numbers"], dtype=np.int64)
        for elem in z:
            if 0 <= elem < max_num_elements:
                X[i, elem] += 1.0
        y[i] = float(rec["energy"])
    gram = X.T @ X + ridge * np.eye(max_num_elements, dtype=np.float64)
    rhs = X.T @ y
    w = np.linalg.solve(gram, rhs)
    return torch.tensor(w, dtype=torch.float32)
