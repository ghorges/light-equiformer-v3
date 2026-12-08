"""Build deterministic element-stratified MPtrj training and validation split manifests."""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from light_eqv3 import default_mptrj_dir
from light_eqv3.data import (
    build_stratified_mptrj_index,
    fit_element_energy_references,
    load_parquet_subset_to_memory,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage element-stratified MPtrj indices.")
    parser.add_argument("--mptrj-dir", type=str, default=str(default_mptrj_dir()))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "manifests"))
    args = parser.parse_args()

    mptrj_dir = Path(args.mptrj_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    idx50_path = out_dir / "mptrj_strat50k.npz"
    if not idx50_path.exists():
        print("[Data] Building element-stratified 50k MPtrj training index...")
        s50 = build_stratified_mptrj_index(idx50_path, target_frames=50000, max_atoms=96, seed=20261128, parquet_dir=mptrj_dir)
        print(f"  Built mptrj_strat50k: {s50['actual_frames']} frames, {s50['covered_elements_count']} elements")
    else:
        print(f"[Data] Existing {idx50_path.name} found, skipping.")

    idx200_path = out_dir / "mptrj_strat200k.npz"
    if not idx200_path.exists():
        print("[Data] Building element-stratified 200k MPtrj training index...")
        s200 = build_stratified_mptrj_index(idx200_path, target_frames=200000, max_atoms=96, seed=20261129, parquet_dir=mptrj_dir)
        print(f"  Built mptrj_strat200k: {s200['actual_frames']} frames, {s200['covered_elements_count']} elements")

    refs_path = out_dir / "element_energy_references.json"
    if not refs_path.exists():
        print("[Data] Fitting training-only per-element linear reference energies...")
        npz = np.load(idx50_path)
        sel = {k: npz[k] for k in npz.files}
        train_files = sorted(glob.glob(str(mptrj_dir / "train-*.parquet")))
        recs_corr = load_parquet_subset_to_memory(train_files, selected_indices=sel, max_atoms=96, energy_col="corrected_total_energy")
        recs_raw = load_parquet_subset_to_memory(train_files, selected_indices=sel, max_atoms=96, energy_col="energy")
        refs_corr = fit_element_energy_references(recs_corr)
        refs_raw = fit_element_energy_references(recs_raw)
        payload = {
            "num_training_records": len(recs_corr),
            "energy_eV": [round(float(x), 6) for x in refs_raw.tolist()],
            "corrected_total_energy_eV": [round(float(x), 6) for x in refs_corr.tolist()],
        }
        refs_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    val_fast_path = out_dir / "mptrj_val1k.npz"
    if not val_fast_path.exists():
        import pyarrow.parquet as pq

        val_file = mptrj_dir / "val-00000-of-00001.parquet"
        t_val = pq.read_table(val_file, columns=["num_atoms"])
        nat = t_val["num_atoms"].to_numpy(zero_copy_only=False)
        elig = np.where((nat > 0) & (nat <= 96))[0]
        rng = np.random.RandomState(20261130)
        pick = np.sort(rng.choice(elig, size=min(1000, len(elig)), replace=False))
        np.savez_compressed(val_fast_path, **{val_file.name: pick})
        (out_dir / "mptrj_val1k_meta.json").write_text(
            json.dumps({"file": val_file.name, "count": len(pick), "max_atoms": 96, "seed": 20261130}, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"[Data] MPtrj split manifests prepared in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
