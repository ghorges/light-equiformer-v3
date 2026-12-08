# LightEquiformerV3: Millisecond-Scale Universal Equivariant Interatomic Potentials

Source code, trained `LightEquiformerV3` checkpoints (`1.07M` to `4.16M` parameters), zero-leakage `MPtrj` and `WBM-1,000` split manifests, and solid-state physical property benchmark engines accompanying the manuscript *"Millisecond-scale universal equivariant interatomic potentials via algebraic kernel fusion and iterative active multi-order knowledge distillation"*.

## 1. System Requirements

### Operating systems
* Linux (x86_64), Windows 10/11 (64-bit), or macOS 13+.

### Software dependencies
* Python `>= 3.10`
* `torch >= 2.2`, `e3nn >= 0.5`, `numpy >= 1.24`, `scipy >= 1.10`, `pyyaml >= 6.0`
* Optional for `ASE` calculator integration: `ase >= 3.22`
* Optional for reading raw `MPtrj` / `WBM` Parquet shards: `pyarrow >= 14.0`
* Optional for running tests via `pytest`: `pytest >= 7.4` (standard `python -m unittest` is also supported)

No external `fairchem-core`, `torch-scatter`, or `torch-geometric` C++ extensions are required.

### Hardware requirements
* A standard desktop CPU (8 GB RAM) is sufficient to run the algebraic equivalence checks, finite-difference conservation tests, single-crystal energy/force/stress evaluations, equation-of-state fits, and table verification scripts using the bundled checkpoints.
* Full `MPtrj` (`1.56M` frames) streaming distillation, active hard-material relabeling, and `CUDAGraph` latency benchmarks are intended for a CUDA-enabled GPU (`>= 10 GB` VRAM; all experiments in the manuscript were executed on a single NVIDIA RTX 3080 capped at `<= 200 W`).

## 2. Installation

```bash
git clone https://github.com/ghorges/light-equiformer-v3.git
cd light-equiformer-v3
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[ase,data,dev]"
```

## 3. Quick Verification on CPU

No external dataset downloads are required to verify the algebraic kernel identities, conservative gradients, unit tests, and manuscript tables:

```bash
python scripts/run_demo.py --device cpu
python scripts/verify_tables.py
pytest
```

* `scripts/run_demo.py` verifies IEEE-754 `float64` equivalence of the spherical-domain associative Grid-MLP collapse against the uncollapsed $S^2$ grid MLP (`max|dy| < 1e-12`), single-GEMM `CompactSO2Linear` fusion against per-$m$ evaluation (`< 1e-13`), polynomial Clebsch-Gordan Wigner-$D^{(l)}$ ($l \le 3$) group homomorphism (`< 1e-13`), $SE(3)$ invariance/equivariance (`< 1e-10`), central finite-difference force and virial stress conservation (`< 1e-7`), and evaluates `checkpoints/light_eqv3_small_opt_route_a.pt` on `Si`, `SrTiO3`, `MgO`, and held-out 50-atom `Li20Si3P3S23Cl` (`mp-1097035`).
* `scripts/verify_tables.py` cross-checks the parameter counts of all four bundled checkpoints, verifies disjointness and stratification across `manifests/mptrj_strat20k.npz`, `manifests/mptrj_val1k.npz`, and `manifests/wbm_1000_manifest.pt`, and checks the numerical metrics reported in Tables I-III and Supplementary Tables S1-S4 against `results/benchmark_summary_metrics.json`.

### Python and ASE interfaces

Direct NumPy / PyTorch usage (no `ase` dependency required):

```python
import json
from light_eqv3 import LightEqV3Potential

crystals = json.load(open("benchmarks/sample_crystals.json"))["crystals"]
lgps = crystals[3]  # held-out 50-atom Li20Si3P3S23Cl (mp-1097035)

pot = LightEqV3Potential(
    "checkpoints/light_eqv3_small_opt_route_a.pt",
    device="auto",
    dtype="float32",
)
res = pot.predict(
    pos=lgps["pos"],
    cell=lgps["cell"],
    atomic_numbers=lgps["atomic_numbers"],
    pbc=lgps["pbc"],
)
print(res["energy_per_atom"], res["forces"].shape, res["stress_GPa"])
```

Optional `ASE` calculator wrapper:

```python
from ase.build import bulk
from light_eqv3 import LightEqV3ASECalculator

atoms = bulk("Si", "diamond", a=5.468, cubic=True)
atoms.calc = LightEqV3ASECalculator(
    model_path="checkpoints/light_eqv3_small_opt_route_a.pt",
    device="auto",
    default_dtype="float32",
)

energy_eV = atoms.get_potential_energy()
forces_eV_A = atoms.get_forces()
stress_voigt = atoms.get_stress()
```

## 4. Repository Layout

* `src/light_eqv3/`:
  * `fast_so3.py`: Branchless edge frame construction, polynomial Clebsch-Gordan real Wigner-$D^{(l)}$ ($l \le 3$) rotation (`FastSO3Rotation`), and degree-balanced `FastEquivariantRMSNorm`.
  * `compact_ops.py`: Single-GEMM block-diagonal `CompactSO2Linear`, spherical-domain associative `FastFeedForwardNetwork`, `LowRankRadialFunction`, `FastSO3Linear`, and `FastGraphSoftmax`.
  * `pbc_graph.py`: Periodic neighbor list construction (`build_pbc_graph`) and differentiable displacement vectors (`compute_pbc_edge_vectors`).
  * `model.py`: Conservative `LightEquiformerV3` architecture, two-body `PairwiseRadialEnergyHead`, ghost-padded `CUDAGraph` single-crystal inference cache, and architecture `PRESETS`.
  * `calculator.py`: `LightEqV3Potential` and `LightEqV3ASECalculator`.
  * `distill_loss.py`: `EquivariantFeatureProjector` and `PhysicsInformedKDLoss` (hybrid DFT/teacher E/F/S Huber loss, $SO(3)$-invariant $l=0,1,2$ feature matching, directional curvature matching, and $SO(2)$ path sparsity).
  * `teacher.py`: Standalone PyTorch wrapper (`EquiformerV3Teacher`) for official `30.28M`-parameter `EquiformerV3` checkpoints.
  * `data.py`: `MPtrj` Parquet loading, element-stratified zero-leakage index generation, ridge-regression element reference fitting, and atom-budget batching.
  * `physics_benchmarks.py`: Finite-displacement harmonic phonons (`Parlinski-Li-Kawazoe` minimum-image dynamical matrix), 12-crystal third-order Birch-Murnaghan EOS, WBM-1,000 `FIRE` relaxation, and 50 ps `BAOAB` Langevin superionic MD.
* `checkpoints/`: Trained conservative models:
  * `light_eqv3_small_opt_route_a.pt` (`4,163,698` parameters, full `MPtrj` + 3-round active strained distillation).
  * `light_eqv3_small_20k_kd.pt` (`2,432,194` parameters, 20k full multi-order KD).
  * `light_eqv3_small_gate_20k_kd.pt` (`1,165,110` parameters, analytical gate activation).
  * `light_eqv3_tiny_20k_kd.pt` (`1,067,640` parameters, $m_{\max}=1$ compact model).
* `benchmarks/`: Sample periodic crystals (`sample_crystals.json`, including `Si`, `SrTiO3`, `MgO`, and held-out `mp-1097035` `Li20Si3P3S23Cl` with reference VASP-DFT labels).
* `manifests/`: Element-stratified `MPtrj` split indices (`mptrj_strat20k.npz`, `mptrj_strat50k.npz`, `mptrj_val1k.npz`), training-only element energy references (`element_energy_references.json`), and the 1,000-crystal stratified WBM benchmark (`wbm_1000_manifest.pt`, 200 crystals per substitution step 1-5).
* `configs/`: Declarative YAML architecture and training summaries for the four bundled checkpoints.
* `results/`: Archived evaluation metrics (`benchmark_summary_metrics.json`).
* `scripts/`: Command-line drivers for split construction, teacher caching, knowledge distillation, active relabeling, latency profiling, and physical property evaluation.
* `tests/`: Unit and integration test suite.

## 5. End-to-End Reproduction from Public Datasets

1. **Prepare `MPtrj` Parquet shards and official teacher weights**:
   Place the public `MPtrj` Parquet shards (`train-*.parquet`, `val-00000-of-00001.parquet`, `test-00000-of-00001.parquet`; Deng et al., *Nat. Mach. Intell.* **2023**, *5*, 1031) under `data/mptrj_parquet` (or set `MPTRJ_PARQUET_DIR`), and place the official `EquiformerV3-MP` gradient checkpoint (`mptrj_gradient.pt`) under `checkpoints/teachers/` (or pass `--teacher-ckpt`).

2. **Pre-cache frozen teacher outputs and $l = 0, 1, 2$ equivariant features on the 20k stratified split**:
   ```bash
   python scripts/cache_teacher_targets.py \
       --mptrj-dir data/mptrj_parquet \
       --teacher-ckpt checkpoints/teachers/mptrj_gradient.pt \
       --index-npz manifests/mptrj_strat20k.npz \
       --out-dir teacher_cache/mptrj_strat20k_eqv3mp
   ```

3. **Run 20k controlled multi-order distillation (or single-variable ablations)**:
   ```bash
   python scripts/train_kd.py \
       --mptrj-dir data/mptrj_parquet \
       --preset small_opt \
       --mode kd_full \
       --teacher-cache-dir teacher_cache/mptrj_strat20k_eqv3mp \
       --train-index manifests/mptrj_strat20k.npz \
       --val-index manifests/mptrj_val1k.npz \
       --bf16 \
       --out-dir runs/stage1_small_opt_20k
   ```

4. **Stream full `1.56M`-frame `MPtrj` shards with interleaved equivariant feature distillation**:
   ```bash
   python scripts/train_stream_mptrj.py \
       --mptrj-dir data/mptrj_parquet \
       --preset small_opt \
       --init-checkpoint runs/stage1_small_opt_20k/best.pt \
       --init-resume-for-projector runs/stage1_small_opt_20k/resume.pt \
       --teacher-cache-dir teacher_cache/mptrj_strat20k_eqv3mp \
       --out-dir runs/stage2_full_stream_kd
   ```

5. **Generate active strained/rattled hard-material sets and fine-tune (Rounds 1-3)**:
   ```bash
   python scripts/generate_active_data.py \
       --mptrj-dir data/mptrj_parquet \
       --student-ckpt runs/stage2_full_stream_kd/best.pt \
       --teacher-ckpt checkpoints/teachers/mptrj_gradient.pt \
       --exclude-index manifests/mptrj_strat20k.npz \
       --out-pt runs/active_round1_frames.pt

   python scripts/train_kd.py \
       --mptrj-dir data/mptrj_parquet \
       --preset small_opt \
       --mode kd_full \
       --init-checkpoint runs/stage2_full_stream_kd/best.pt \
       --teacher-cache-dir teacher_cache/mptrj_strat20k_eqv3mp \
       --extra-active-pt runs/active_round1_frames.pt \
       --broad-replay-count 25000 \
       --epochs 3 --lr 2e-4 --bf16 \
       --out-dir runs/stage3_active_round1
   ```

6. **Evaluate `10,268`-frame `MPtrj` test accuracy (`test-00000-of-00001.parquet`), single-GPU latency, and solid-state physics benchmarks**:
   ```bash
   python scripts/eval_mptrj_test.py \
       --mptrj-dir data/mptrj_parquet \
       --ckpts small_opt_route_a=checkpoints/light_eqv3_small_opt_route_a.pt \
       --nve-steps 10000

   python scripts/eval_physics_suite.py \
       --ckpts small_opt_route_a=checkpoints/light_eqv3_small_opt_route_a.pt \
       --wbm-manifest manifests/wbm_1000_manifest.pt \
       --md-steps-primary 50000

   python scripts/bench_inference_speed.py --mptrj-dir data/mptrj_parquet
   ```

## License

Released under the [MIT License](LICENSE). Third-party notices for the adapted spherical-harmonics base primitives in `src/light_eqv3/_equiformer_base/` are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
