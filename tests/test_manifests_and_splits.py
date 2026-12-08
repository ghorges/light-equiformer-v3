"""Unit tests for dataset split manifests, benchmark crystal structures, and archived metrics."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestManifestsAndSplits(unittest.TestCase):
    def test_mptrj_split_disjointness_and_counts(self) -> None:
        man = REPO_ROOT / "manifests"
        npz_20k = np.load(man / "mptrj_strat20k.npz")
        npz_50k = np.load(man / "mptrj_strat50k.npz")
        npz_val = np.load(man / "mptrj_val1k.npz")

        self.assertEqual(sum(int(len(npz_20k[k])) for k in npz_20k.files), 20_000)
        self.assertEqual(sum(int(len(npz_50k[k])) for k in npz_50k.files), 50_000)
        self.assertEqual(sum(int(len(npz_val[k])) for k in npz_val.files), 1_000)
        self.assertTrue(set(npz_20k.files).isdisjoint(set(npz_val.files)))
        self.assertTrue(set(npz_50k.files).isdisjoint(set(npz_val.files)))

    def test_wbm_1000_manifest_stratification(self) -> None:
        wbm = torch.load(REPO_ROOT / "manifests" / "wbm_1000_manifest.pt", map_location="cpu", weights_only=False)
        self.assertEqual(len(wbm), 1_000)
        by_step = {k: 0 for k in range(1, 6)}
        seen = set()
        for rec in wbm:
            by_step[int(rec["wbm_step"])] += 1
            seen.add(rec["mp_id"])
            self.assertEqual(len(rec["atomic_numbers"]), int(rec["num_atoms"]))
        self.assertEqual(len(seen), 1_000)
        for k in range(1, 6):
            self.assertEqual(by_step[k], 200)

    def test_sample_crystals_and_archived_summary(self) -> None:
        crystals = json.loads((REPO_ROOT / "benchmarks" / "sample_crystals.json").read_text(encoding="utf-8"))["crystals"]
        self.assertGreaterEqual(len(crystals), 4)
        mp_ids = {c["mp_id"] for c in crystals}
        self.assertIn("mp-1097035", mp_ids)

        summary = json.loads((REPO_ROOT / "results" / "benchmark_summary_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["ablation_20k_14runs"]), 14)
        self.assertEqual(summary["mptrj_test_10273"]["small_opt_al_r3"]["num_frames"], 10_268)


if __name__ == "__main__":
    unittest.main()
