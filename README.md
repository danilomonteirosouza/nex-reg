# NEX-REG — Nonlinear Explanatory Regimes

NEX-REG (**Nonlinear Explanatory Regimes**) is a model-agnostic research implementation for regional Explainable Artificial Intelligence (XAI). It studies how the geometry of regional partitions affects disagreement between feature-based explanation methods under a controlled regional-capacity budget.

The project reproduces the regional explanation-disagreement setting used by GRANITE and compares it with a nonlinear regionalization strategy. The central experimental question is not whether nonlinear regions are universally better than recursive trees, but **when richer regional geometry is more efficient under limited capacity and how that relationship changes as more regions become available**.

**GitHub repository:** https://github.com/danilomonteirosouza/nex-reg

---

## 1. Scientific contrast

The two regionalizers share the same predictive model, data split, explanation evidence, regional-capacity budget, and held-out evaluator.

- **GRANITE:** recursive, axis-aligned regionalization using the GRANITE-style explanation-disagreement objective.
- **NEX-REG:** nonlinear regionalization using analytic and disagreement-aware implicit fields, single/multi-threshold level sets, and multiphase combinations.

The comparison is controlled so that both methods receive the same:

- dataset and preprocessing;
- train/test split;
- seed;
- fitted predictive model;
- training and held-out backgrounds;
- explanation-response evidence;
- explanation pair;
- regional-capacity budget;
- held-out evaluation and normalization.

The methods retain their own structural regularization. Their internal objectives are therefore **not** compared directly. Scientific comparison is based on the common held-out disagreement measure, realized region count, stability, runtime, and paired statistical analysis.

---

## 2. Final study configuration

The full study uses one configuration only; there is no reduced `development` profile.

### Primary Bike Sharing benchmark

| Item | Configuration |
|---|---|
| Seeds | `0..29` — 30 paired repetitions |
| Predictive models | Gradient Boosting Trees (GBT), Multilayer Perceptron (MLP), Random Forest (RF) |
| Explanation pairs | PDP vs ICE; PureRisk vs FullRisk; PDP vs MPlot; PFI vs CFI |
| Depths | `0, 1, 2, 3` |
| Regional capacities | `K = 1, 2, 4, 8` |
| Minimum samples per region | `20` |
| GRANITE numeric split candidates | `40` |
| Primary structural coefficient | `0.01` |
| NEX-REG field-complexity weight | `0.001` |
| Maximum RBF centers | `32` |
| GBT backgrounds | `1000` training / `2000` held-out |
| RF backgrounds | `500` training / `1000` held-out |
| MLP backgrounds | `1000` training / `2000` held-out |

The four explanation pairs are:

- Partial Dependence Plot (PDP) vs Individual Conditional Expectation (ICE);
- PureRisk vs FullRisk;
- PDP vs MPlot;
- Permutation Feature Importance (PFI) vs Conditional Feature Importance (CFI).

Depth 0 is the common single-region reference and is normalized to **100% remaining disagreement**. Lower values are better at depths 1–3.

---

## 3. Experimental tracks

The complete study contains the following tracks.

| Track | Role |
|---|---|
| Bike Sharing | Main capacity-matched GRANITE vs NEX-REG benchmark |
| Kin8nm | Auxiliary regional Sobol-disagreement and stability track |
| Diabetes | Grouped-feature closed-vs-total Sobol disagreement characterization |
| Axis synthetic | Known axis-aligned explanatory regime |
| Curved synthetic | Known radial/curved explanatory regime |
| Disconnected synthetic | Known disconnected radial explanatory regime |
| Scalability | Regionalizer runtime over sample size, dimensionality, and capacity |

The auxiliary tracks do not replace the primary Bike benchmark. In particular, Diabetes is a grouped-feature characterization track rather than a direct GRANITE-vs-NEX-REG comparison.

---

## 4. Expected full-study output sizes

A successful full 30-seed run should produce the following main CSV sizes:

| Output | Expected rows |
|---|---:|
| `runs/table5/combined.csv` | 2,880 |
| `runs/kin8nm_auxiliary.csv` | 240 |
| `runs/diabetes_auxiliary.csv` | 90 |
| `runs/synthetic_controls.csv` | 540 |
| `runs/scalability.csv` | 10,800 |
| `statistics/paired.csv` | 48 contrast rows, including depth 0 |

The Bike count is:

```text
3 models × 30 seeds × 4 explanation pairs × 4 depths × 2 methods = 2,880 rows
```

The scalability count is:

```text
30 seeds × 10 sample sizes × 6 dimensions × 3 depths × 2 methods = 10,800 rows
```

These row counts are useful completion checks after a long run.

---

# Installation

## 5. Requirements

- Python `>= 3.10`
- NumPy
- pandas
- scikit-learn
- SciPy
- Matplotlib
- PyYAML
- joblib
- psutil
- pytest for development/validation

CPU execution is the reference path.

---

## 6. Local installation

### Linux/macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]" --no-build-isolation
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]" --no-build-isolation
```

After installation, the `nexreg` command is registered by `pyproject.toml`.

If the console command is not available, every command can also be executed as:

```bash
python -m nexreg.interfaces.cli <command>
```

For example:

```bash
python -m nexreg.interfaces.cli validate
```

---

# Data

## 7. Required datasets

The project does **not** silently replace a missing benchmark with synthetic data.

### Bike Sharing

Expected file:

```text
datasets/raw/bike/hour.csv
```

The loader applies the benchmark preprocessing used by the study:

- removes identifiers and leakage-related columns;
- removes `atemp` and `season`;
- multiplies `temp` by `41`;
- decrements `mnth` by `1`;
- shuffles with random state `42`;
- retains the 10 benchmark features:

```text
yr, mnth, hr, holiday, weekday, workingday, weathersit, temp, hum, windspeed
```

### Kin8nm

Expected file:

```text
datasets/raw/kin8nm/kin8nm.csv
```

### Diabetes

Loaded directly from:

```python
sklearn.datasets.load_diabetes
```

No local raw Diabetes file is required.

### Synthetic data

Axis-aligned, curved, and disconnected datasets are generated deterministically by the project loaders.

### Dataset integrity

Checksums for materialized public CSV files are stored in:

```text
datasets/CHECKSUMS.sha256
```

---

# Results directory

## 8. Where are the results written?

### Local execution and publication results

For a normal local execution, the project writes the scientific outputs to:

```text
<project>/outputs/
```

The `outputs/` directory is the canonical location of the experimental results used in the publication. It contains the raw benchmark outputs, statistical analyses, manuscript tables, vector figures, model artifacts, validation outputs, and audit evidence generated by the study.

The main publication result is:

```text
outputs/runs/table5/combined.csv
```

### Code Ocean reproduction

The directory `/results` is used **only inside Code Ocean**.

For the Code Ocean capsule, the runner sets:

```bash
export NEXREG_RESULTS_DIR=/results
```

This redirects the same experimental pipeline to the Code Ocean results area so that the platform can preserve the evidence and outputs generated by an independent reproduction run.

Therefore:

```text
Local / publication execution  ->  <project>/outputs/
Code Ocean reproduction        ->  /results/
```

The `/results` directory is the **Code Ocean reproduction artifact location**. It is not the standard result directory of a local execution and it is not the canonical location of the publication results in the repository.

The source code remains under `/code` in Code Ocean, while the reproduced CSV files, model artifacts, statistics, tables, figures, validation evidence, and audit files are written under `/results`.

> **Important:** the full `run` command starts from a clean active output directory. For a normal local execution this is `outputs/`; in Code Ocean it is `/results`. Do not store unrelated files inside the active output directory.

---

## 9. Publication results map

The primary manuscript-facing Bike benchmark is:

```text
outputs/runs/table5/combined.csv
```

The local/publication output tree is organized as follows:

```text
outputs/
├── audits/
│   └── audit.json
│
├── figures/
│   ├── bike/
│   ├── geometry/
│   ├── main/
│   ├── scalability/
│   ├── supplementary/
│   └── synthetic/
│
├── models/
│   └── bike_<model>_seed<seed>.joblib
│
├── runs/
│   ├── table5/
│   │   ├── bike_<model>_seed<seed>_<pair>.csv
│   │   └── combined.csv
│   ├── kin8nm_auxiliary.csv
│   ├── diabetes_auxiliary.csv
│   ├── synthetic_controls.csv
│   └── scalability.csv
│
├── statistics/
│   └── paired.csv
│
├── tables/
│   ├── table5_summary.csv
│   ├── granite_replication.csv
│   ├── wins_losses_summary.csv
│   ├── regional_efficiency.csv
│   ├── paired_statistics_table.csv
│   ├── statistical_tests_summary.csv
│   ├── partition_stability_bike.csv
│   ├── synthetic_region_recovery.csv
│   ├── kin8nm_summary.csv
│   ├── diabetes_group_summary.csv
│   └── scalability_summary.csv
│
└── validation/
    ├── smoke.csv
    └── matrix.csv
```

Depending on the execution path, reserved directories such as `logs/`, `metrics/`, `regions/`, `disagreements/`, and `explanations/` may also exist.

When the same workflow is executed in Code Ocean, the corresponding reproduction structure is generated under `/results/` instead of `outputs/`.

---

## 10. Primary Bike CSV: `combined.csv`

`runs/table5/combined.csv` is the main scientific result table. Each row corresponds to one dataset/model/seed/explanation-pair/depth/method condition.

Important columns:

| Column | Meaning |
|---|---|
| `dataset` | Dataset identifier |
| `model` | `gbt`, `mlp`, or `rf` |
| `seed` | Repetition seed |
| `pair` | Explanation pair |
| `depth` | Regional depth level |
| `capacity` | Maximum regional capacity `K = 2^depth` |
| `method` | `GRANITE` or `NEX-REG` |
| `realized_regions` | Number of regions actually selected |
| `remaining_disagreement` | Held-out disagreement relative to depth-0 baseline; lower is better |
| `fit_runtime_s` | Regionalizer fitting time in seconds |
| `eval_runtime_s` | Held-out evaluation time in seconds |
| `peak_rss_mb` | Process-level peak resident memory measurement |
| `partition_stability` | Adjusted Rand Index (ARI) between full and deterministic resample fits |
| `stability_resample_fraction` | Stability refit fraction, currently `0.80` |
| `alpha` | Structural coefficient passed to the regionalizer |
| `train_background` | Training-background size |
| `test_background` | Held-out-background size |
| `model_hash` | Fitted-model fingerprint |
| `evidence_hash` | Shared explanation-evidence fingerprint |
| `fairness_pass` | Result of the fairness audit |
| `diagnostics` | JSON-encoded method-specific diagnostics |

For NEX-REG rows, `diagnostics` can include selected mode, implicit field names, thresholds, candidate counts, and multiphase information.

### Interpretation rule

Use:

```text
remaining_disagreement
```

for the common head-to-head performance comparison.

Do **not** compare the raw internal `objective` values of GRANITE and NEX-REG as though they were the same quantity, because each method retains its own structural regularization.

---

## 11. Statistical results

The paired statistical output is:

```text
outputs/statistics/paired.csv
```

Each contrast is paired by seed for a fixed:

```text
model × explanation pair × depth
```

The direction is defined as:

```text
mean_diff = NEX-REG - GRANITE
```

Therefore:

- negative values favor NEX-REG;
- positive values favor GRANITE;
- zero indicates equal mean remaining disagreement.

The statistical pipeline reports:

- Shapiro-Wilk diagnostic;
- paired t-test;
- two-sided Wilcoxon signed-rank test;
- Holm-adjusted p-values;
- Cohen's paired effect size `d_z`;
- deterministic paired-bootstrap 95% confidence interval;
- seed-level wins/losses/ties in the generated summary table.

The Wilcoxon analysis is the confirmatory paired analysis; the t-test is complementary.

---

## 12. Generated tables

`nexreg tables` writes manuscript-oriented CSV summaries to:

```text
outputs/tables/
```

Generated files include:

```text
table5_summary.csv
granite_replication.csv
wins_losses_summary.csv
regional_efficiency.csv
paired_statistics_table.csv
statistical_tests_summary.csv
partition_stability_bike.csv
synthetic_region_recovery.csv
kin8nm_summary.csv
diabetes_group_summary.csv
scalability_summary.csv
```

### What each table is for

- `table5_summary.csv` — mean/std/median remaining disagreement, regions, runtime, stability, and GRANITE paper reference values.
- `granite_replication.csv` — published reference vs reproduced GRANITE values and absolute error.
- `wins_losses_summary.csv` — paired seed-level NEX-REG wins, GRANITE wins, and ties.
- `regional_efficiency.csv` — disagreement together with realized region use.
- `paired_statistics_table.csv` — full paired statistical analysis.
- `statistical_tests_summary.csv` — compact inferential summary for manuscript reporting.
- `partition_stability_bike.csv` — mean and standard deviation of Bike partition stability.
- `synthetic_region_recovery.csv` — Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), stability, and region-use summaries for synthetic controls.
- `kin8nm_summary.csv` — Kin8nm Sobol disagreement and stability summary.
- `diabetes_group_summary.csv` — grouped closed-vs-total Sobol disagreement.
- `scalability_summary.csv` — runtime summary across the scalability grid.

---

## 13. Generated vector figures

`nexreg figures` generates publication-ready PDF figures under:

```text
outputs/figures/
```

### Main figures

```text
figures/main/remaining_disagreement_overall.pdf
figures/main/gbt_remaining_disagreement.pdf
figures/main/mlp_remaining_disagreement.pdf
figures/main/rf_remaining_disagreement.pdf
```

### Bike explanation-pair figures

```text
figures/bike/pdp_vs_ice_remaining_disagreement.pdf
figures/bike/pdp_vs_mplot_remaining_disagreement.pdf
figures/bike/pfi_vs_cfi_remaining_disagreement.pdf
figures/bike/purerisk_vs_fullrisk_remaining_disagreement.pdf
```

Representative explanation profiles are also generated for temperature and humidity.

### Regional geometry

```text
figures/geometry/bike_pdp_mplot_depth1_granite_regions.pdf
figures/geometry/bike_pdp_mplot_depth1_nex_reg_regions.pdf
```

### Synthetic controls

```text
figures/synthetic/synthetic_axis_recovery.pdf
figures/synthetic/synthetic_axis_recovery_nmi.pdf
figures/synthetic/synthetic_curved_recovery.pdf
figures/synthetic/synthetic_curved_recovery_nmi.pdf
figures/synthetic/synthetic_disconnected_recovery.pdf
figures/synthetic/synthetic_disconnected_recovery_nmi.pdf
```

### Scalability

```text
figures/scalability/runtime_by_n.pdf
figures/scalability/runtime_by_dimension.pdf
figures/scalability/runtime_by_depth.pdf
```

### Supplementary figures

```text
figures/supplementary/paired_difference_distribution.pdf
figures/supplementary/wins_losses.pdf
figures/supplementary/partition_stability_bike.pdf
figures/supplementary/partition_stability_synthetic.pdf
figures/supplementary/regions_vs_capacity.pdf
figures/supplementary/runtime_ratio.pdf
figures/supplementary/kin8nm_remaining_sobol_disagreement.pdf
figures/supplementary/diabetes_group_disagreement.pdf
```

The reporting pipeline uses vector PDF output for manuscript figures.

---

# Running the project

## 14. Recommended validation sequence

Before launching the full study:

```bash
pytest -q
nexreg validate
nexreg validate-matrix
nexreg audit
```

The current test suite contains unit, mathematical, integration, fairness, and protocol-parity tests.

Validation outputs are software checks only. They are written under:

```text
outputs/validation/
```

They must **not** be used as scientific evidence for the manuscript.

---

## 15. Full study

Run the entire configured study with:

```bash
nexreg run
```

Equivalent module form:

```bash
python -m nexreg.interfaces.cli run
```

The full runtime orchestration performs:

```text
[1/8] Bike/Table-5 benchmark
[2/8] Kin8nm auxiliary experiment
[3/8] Diabetes auxiliary experiment
[4/8] Synthetic controls
[5/8] Scalability track
[6/8] Paired statistics
[7/8] Tables and figures
[8/8] Audits
```

The primary Bike benchmark is isolated by:

```text
model × seed × explanation pair
```

Each combination runs in a separate worker process. This prevents accumulated matrices, global NumPy state, and conditional-tree state from leaking across explanation pairs.

Predictive models are cached by model and seed.

---

## 16. Individual commands

```bash
nexreg run
```
Runs the complete configured study and regenerates all scientific outputs.

```bash
nexreg compare
```
Runs the main Bike benchmark for both GRANITE and NEX-REG.

```bash
nexreg reproduce-granite
```
Runs the Bike benchmark with GRANITE only.

```bash
nexreg run-nexreg
```
Runs the Bike benchmark with NEX-REG only.

```bash
nexreg scalability
```
Runs the synthetic scalability track.

```bash
nexreg statistics
```
Generates paired statistical analysis from the main `combined.csv`.

```bash
nexreg tables
```
Generates manuscript-facing CSV summary tables.

```bash
nexreg figures
```
Generates vector PDF figures.

```bash
nexreg audit
```
Runs architecture/protocol auditing and writes `audits/audit.json`.

```bash
nexreg validate
```
Runs a small software smoke test.

```bash
nexreg validate-matrix
```
Exercises multiple model/pair paths without running the full scientific profile.

The `worker` subcommand is an internal orchestration interface used to isolate Bike combinations and normally should not be called manually.

---

# Code Ocean

## 17. Recommended Code Ocean runner

For a Code Ocean capsule, keep source code in `/code` and route all outputs to `/results`.

A suitable `/code/run` script is:

```bash
#!/usr/bin/env bash
set -e

export NEXREG_RESULTS_DIR=/results
cd /code

python -m pip install -e .
python -m nexreg.interfaces.cli run
```

Before launching the full study, a useful quick check is:

```bash
cd /code
export NEXREG_RESULTS_DIR=/results
python -m pip install -e .
python -m nexreg.interfaces.cli validate
```

### Resource planning

For the current complete capsule, plan approximately:

- **40 hours of compute time**;
- **about 8 GB of storage** for models, intermediate outputs, raw result CSVs, statistics, tables, and figures.

These are operational estimates and can vary with the selected compute resource.

A default Open Science Library quota may be insufficient for the complete run, so verify the available Code Ocean compute quota before launching the study.

### Interrupted runs

The current `run` orchestration starts from a clean results directory. It is therefore designed for a complete restart rather than automatic checkpoint/resume. If a Code Ocean execution is stopped because of quota or infrastructure limits, confirm the available quota before launching another full run.

---

# Predictive models

## 18. Model training

The Bike benchmark uses:

- `HistGradientBoostingRegressor` for GBT;
- `MLPRegressor` for MLP;
- `RandomForestRegressor` for RF.

For the scientific benchmark, models are tuned using `RandomizedSearchCV` with:

- 5-fold shuffled `KFold`;
- seed-specific random state;
- negative root mean squared error scoring;
- refitting of the selected model.

Search repetitions:

| Model | Randomized-search trials |
|---|---:|
| GBT | 80 |
| RF | 20 |
| MLP | 20 |

The exact search spaces are implemented in:

```text
src/nexreg/models/training.py
```

Configuration metadata is also stored under:

```text
configs/models/
```

Fitted models are cached under:

```text
outputs/models/
```

---

# NEX-REG method

## 19. Finite-sample objective

NEX-REG uses a finite-sample Mumford-Shah/Potts-inspired fidelity-complexity formulation. It is **not** a solver for the classical continuous image functional.

For a nontrivial budget `K > 1`, the structural term is implemented as:

```text
B(Pi) = lambda * [ (K' - 1)/(K - 1) + eta * r_bar(Pi) ]
```

where:

- `K` is the maximum regional-capacity budget;
- `K'` is the number of realized regions;
- `lambda = 0.01` in the main experiment;
- `eta = 0.001` controls implicit-field complexity;
- `r_bar` summarizes the complexity of the selected fields.

The null/single-region solution has zero structural complexity cost.

The accepted NEX-REG solution is selected using the **exact training explanation-disagreement oracle plus the structural-complexity term**.

---

## 20. Implicit field bank

Training features are standardized using training-background means and population standard deviations. Near-zero scales are replaced by `1`.

The analytic field bank contains:

```text
z_j
z_j^2
z_i * z_j
z_i + z_j
z_i - z_j
z_i^2 + z_j^2
```

for valid feature indices.

It also includes one disagreement-aware Radial Basis Function (RBF) field in a Reproducing Kernel Hilbert Space (RKHS) representation.

The RBF field is a **proposal mechanism**. It cannot lower the reported objective unless the exact regional disagreement oracle accepts the partition it proposes.

---

## 21. Candidate search

The NEX-REG search follows this high-level sequence:

```text
training background
    ↓
shared explanation-disagreement oracle
    ↓
pointwise disagreement signature
    ↓
analytic + disagreement-aware field bank
    ↓
proxy screening
    ↓
exact scoring of binary candidates
    ↓
exact scoring of multi-threshold candidates
    ↓
nested multiphase combinations
    ↓
minimum exact training objective
    ↓
frozen selected partition
    ↓
held-out assignment without refitting
```

Important implementation details:

- all standardized coordinate fields are retained in the working shortlist;
- additional fields are ranked with a proposal-only disagreement-signature proxy;
- binary thresholds use empirical quantiles;
- only valid candidates satisfying minimum-region-size constraints are exact-scored;
- single-field multi-threshold solutions can create multiple ordered regions;
- multiphase solutions combine multiple binary fields;
- lower-order multiphase candidates are retained as capacity grows;
- the multiphase search is capped at three binary fields;
- unseen held-out phase codes are routed to the closest observed phase code in Hamming distance;
- held-out observations never participate in candidate selection.

Detailed mathematical documentation is available under:

```text
docs/method/
```

---

## 22. RBF/RKHS proposal field

The disagreement-aware RBF field is constructed from the norm of the training disagreement signature.

The current implementation:

- standardizes the target signature norm;
- selects at most 32 centers;
- selects the first center from the seed-driven random generator;
- adds later centers using farthest-point selection;
- sets the kernel scale from median positive center distances;
- solves a regularized linear system for the field coefficients;
- stores the RKHS quadratic form as field complexity.

Again, this field proposes geometry only; exact regional disagreement decides acceptance.

---

# GRANITE reproduction

## 23. GRANITE baseline

The repository contains a clean-room implementation of the public GRANITE regionalization protocol rather than vendoring GRANITE or PyFD source code.

The baseline uses recursive axis-aligned splitting and the stored GRANITE-style explanation-disagreement formulas.

The primary reproduction configuration uses:

```text
alpha = 0.01
```

because the published benchmark reports `0.01`.

The public benchmark script also contains a `0.05` value. This paper/code mismatch is recorded for provenance in configuration and audit output. The complete scientific `run` uses the paper-aligned `0.01`; the `0.05` value is not a second automatic phase of the full study.

See:

```text
configs/granite.yaml
docs/protocol/granite_protocol.md
```

---

# Fairness and leakage controls

## 24. Shared evidence

For each main Bike condition, both regionalizers use the same:

```text
fitted model
training background
held-out background
response tensor
training disagreement oracle
capacity
held-out evaluator
```

The output records model and evidence hashes so paired rows can be audited.

---

## 25. Architecture boundary

A core research rule is that the NEX-REG implementation cannot import the held-out evaluation package.

This is enforced by tests:

```text
src/nexreg/methods/nex_reg/**  ─X→  nexreg.evaluation
```

This reduces the risk that held-out information affects candidate selection.

The held-out background is used only after the partition has been selected and frozen.

---

## 26. Partition stability

Partition stability is evaluated separately from the fitting objective.

For each condition:

1. fit the regionalizer on the full training background;
2. create a deterministic 80% no-replacement training-background resample;
3. refit the same regionalizer on that resample;
4. apply both fitted regionalizers to the common held-out/anchor observations;
5. compare assignments using the Adjusted Rand Index (ARI).

Stability is therefore a diagnostic outcome, not a hidden optimization input.

---

# Synthetic controls

## 27. Known-region recovery

The three synthetic datasets have explicit ground-truth explanatory regimes:

- axis-aligned;
- curved/radial;
- disconnected radial.

Recovery is evaluated with:

- Adjusted Rand Index (ARI);
- Normalized Mutual Information (NMI).

These experiments distinguish **representational capacity** from **search effectiveness**. A method may be able to represent a geometry without reliably recovering the known ground-truth partition under the current search procedure.

---

# Scalability

## 28. Scalability grid

The scalability track evaluates regionalizer fitting time over:

```text
N = 100, 200, ..., 1000

d = 5, 10, 15, 20, 25, 30

depth = 1, 2, 3

seeds = 0..29

methods = GRANITE, NEX-REG
```

The timer measures regionalizer fitting. Synthetic data generation, predictive-model fitting, and response-tensor construction occur outside the regionalizer timing block.

Therefore, scalability runtime should be interpreted as **regionalization cost**, not total end-to-end experiment time.

---

# Architecture

## 29. Repository structure

```text
nex-reg/
├── configs/
│   ├── datasets/
│   ├── evaluation/
│   ├── explainers/
│   ├── models/
│   ├── experiment.yaml
│   ├── granite.yaml
│   └── nex_reg.yaml
│
├── datasets/
│   ├── raw/
│   ├── CHECKSUMS.sha256
│   └── README.md
│
├── docs/
│   ├── architecture.md
│   ├── reproducibility.md
│   ├── method/
│   │   ├── kernelized_level_sets.md
│   │   ├── mumford_shah_potts.md
│   │   └── nex_reg.md
│   ├── protocol/
│   │   ├── fairness_protocol.md
│   │   └── granite_protocol.md
│   └── research/
│       ├── hypotheses.md
│       ├── limitations.md
│       ├── novelty_audit.md
│       └── state_of_the_art.md
│
├── experiments/
│   ├── 01_granite_replication/
│   ├── 02_nexreg_vs_granite/
│   └── 03_nexreg_specific/
│
├── outputs/                    # local/publication scientific results
│   ├── audits/
│   ├── figures/
│   ├── models/
│   ├── runs/
│   ├── statistics/
│   ├── tables/
│   └── validation/
│
├── scripts/
│   ├── compare_granite_nexreg.py
│   ├── generate_figures.py
│   ├── generate_tables.py
│   ├── reproduce_granite.py
│   ├── run_audits.py
│   ├── run_full_study.py
│   ├── run_nexreg.py
│   └── run_statistics.py
│
├── src/nexreg/
│   ├── application/
│   ├── audit/
│   ├── data/
│   ├── domain/
│   ├── evaluation/
│   ├── explainers/
│   ├── infrastructure/
│   ├── interfaces/
│   ├── methods/
│   │   ├── granite/
│   │   └── nex_reg/
│   ├── models/
│   ├── protocols/
│   │   └── granite/
│   └── visualization/
│
├── tests/
│   ├── fairness/
│   ├── integration/
│   ├── mathematical/
│   ├── protocol_parity/
│   └── unit/
│
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── README.md
├── SOURCES.md
└── VALIDATION_REPORT.md
```

Result-path selection is centralized through the project path helper. Normal local executions write to `outputs/`, which is the canonical publication-results directory. The Code Ocean capsule redirects the same pipeline to `/results`, which stores the evidence and outputs produced by the independent reproduction run.

---

## 30. Source-module responsibilities

### `src/nexreg/domain/`

Core domain entities and contracts shared across the project.

### `src/nexreg/application/`

High-level study orchestration and reporting:

- main Bike worker/orchestration;
- synthetic study;
- statistics;
- tables;
- figures.

### `src/nexreg/methods/granite/`

Clean-room GRANITE regionalizer.

### `src/nexreg/methods/nex_reg/`

NEX-REG candidate fields, variational objective, candidate search, and held-out assignment logic.

### `src/nexreg/explainers/`

Shared explanation-response tensor, loss functions, binning, and variance/Sobol-related utilities.

### `src/nexreg/data/`

Dataset loaders, benchmark preprocessing, deterministic splitting, and subsampling.

### `src/nexreg/models/`

Predictive-model registry, persistence, fingerprints, training, and hyperparameter search.

### `src/nexreg/protocols/granite/`

Shared benchmark constants plus Kin8nm, Diabetes, and scalability tracks.

### `src/nexreg/evaluation/`

Held-out regional evaluation and paired statistics. This package is intentionally outside the NEX-REG method core.

### `src/nexreg/audit/`

Architecture and fairness checks.

### `src/nexreg/infrastructure/`

Runtime support, configuration helpers, progress messages, and heartbeats.

### `src/nexreg/interfaces/`

Command-line interface and isolated worker entry point.

### `src/nexreg/visualization/`

Visualization package boundary; manuscript plotting is orchestrated by the reporting layer.

---

## 31. End-to-end architecture

```text
                         ┌────────────────────────┐
                         │       Dataset          │
                         └───────────┬────────────┘
                                     │
                                     ▼
                         ┌────────────────────────┐
                         │ Deterministic split    │
                         │ + background sampling  │
                         └───────────┬────────────┘
                                     │
                                     ▼
                         ┌────────────────────────┐
                         │ Predictive model       │
                         │ train/tune/cache       │
                         └───────────┬────────────┘
                                     │
                                     ▼
                         ┌────────────────────────┐
                         │ Shared response tensor │
                         │ + disagreement oracle  │
                         └───────────┬────────────┘
                                     │
                         ┌───────────┴───────────┐
                         │                       │
                         ▼                       ▼
                ┌────────────────┐      ┌────────────────┐
                │    GRANITE     │      │    NEX-REG     │
                │ axis-aligned   │      │ implicit fields│
                │ recursion      │      │ + level sets   │
                └───────┬────────┘      └───────┬────────┘
                        │                       │
                        └───────────┬───────────┘
                                    │
                                    ▼
                         ┌────────────────────────┐
                         │ Frozen held-out        │
                         │ region assignment      │
                         └───────────┬────────────┘
                                     │
                                     ▼
                         ┌────────────────────────┐
                         │ Common held-out        │
                         │ disagreement evaluator │
                         └───────────┬────────────┘
                                     │
                    ┌────────────────┼────────────────┐
                    ▼                ▼                ▼
             statistics.csv     tables/*.csv    figures/*.pdf
                    │                │                │
                    └────────────────┴────────────────┘
                                     │
                                     ▼
                              manuscript results
```

---

# Tests and auditing

## 32. Test categories

The repository test suite covers:

### Unit tests

- dataset loaders;
- deterministic splits;
- response tensor;
- model-independent utilities;
- statistics;
- GRANITE capacity behavior.

### Protocol-parity tests

- PDP/ICE loss;
- PureRisk/FullRisk loss;
- MPlot loss;
- CFI loss;
- binning constraints;
- predictive-model configuration;
- optimized split-loss equivalence.

### Mathematical NEX-REG tests

- field-bank construction;
- axis-aligned representability;
- radial representability;
- multiphase region capacity;
- unseen-phase routing;
- nested multiphase candidate family.

### Fairness tests

- paired fairness audit;
- model fingerprint behavior;
- evidence consistency;
- prohibition of `nexreg.evaluation` imports from the NEX-REG core.

### Integration tests

- auxiliary tracks;
- CLI;
- output cleanup;
- reporting;
- one-region normalization;
- 30-seed protocol configuration;
- stability/recovery instrumentation;
- memory probe behavior.

Run all tests with:

```bash
pytest -q
```

---

## 33. Audit output

Run:

```bash
nexreg audit
```

The audit is written to:

```text
outputs/audits/audit.json
```

It records architecture checks and the GRANITE paper/script coefficient mismatch for provenance.

Main Bike rows also store `fairness_pass`, model hashes, and evidence hashes.

---

# Reproducibility rules

## 34. What counts as scientific evidence?

Scientific claims must come from the full-study outputs, especially:

```text
runs/table5/combined.csv
statistics/paired.csv
tables/*.csv
runs/synthetic_controls.csv
runs/scalability.csv
runs/kin8nm_auxiliary.csv
runs/diabetes_auxiliary.csv
```

Do **not** use:

```text
validation/*.csv
```

as manuscript evidence. Validation files exist only to verify software paths quickly.

---

## 35. What a successful full run should satisfy

At minimum, verify that:

1. `runs/table5/combined.csv` has 2,880 rows;
2. seeds `0..29` are present;
3. models are `gbt`, `mlp`, and `rf`;
4. all four explanation pairs are present;
5. depths are `0..3`;
6. capacities are `1,2,4,8`;
7. both `GRANITE` and `NEX-REG` are present;
8. depth 0 is exactly 100% remaining disagreement;
9. no realized region count exceeds capacity;
10. `fairness_pass` is true for valid main paired rows;
11. statistics, tables, figures, and audit outputs are regenerated after the raw runs.

---

# Important interpretation notes

## 36. Geometry and capacity

The intended scientific interpretation is capacity-dependent.

NEX-REG is designed to test whether oblique, radial, interaction-based, or other nonlinear implicit boundaries can represent some explanatory structures with fewer regions than recursive axis-aligned splitting.

The method should **not** be described as universally superior to GRANITE. Results must be interpreted jointly with:

- regional capacity;
- realized region count;
- explanation pair;
- predictive model;
- partition stability;
- paired statistical evidence;
- computational cost.

---

## 37. Agreement is not explanation correctness

Lower explanation disagreement means the selected explanation operators become more consistent within the discovered regions.

It does **not** establish:

- causal correctness;
- unique explanation truth;
- fairness;
- clinically or scientifically valid population subgroups.

Domain validation remains necessary before interpreting regions as substantive real-world groups.

---

## 38. Memory metric

`peak_rss_mb` is a process-level peak resident-memory measurement. Because paired methods run within the same experimental process structure, this metric should not be used as a direct per-method memory decomposition or as evidence of a memory advantage without additional instrumentation.

---

# Troubleshooting

## 39. `Bike Sharing dataset not found`

Verify:

```text
datasets/raw/bike/hour.csv
```

The project intentionally fails instead of substituting another dataset.

---

## 40. `Kin8nm dataset not found`

Verify:

```text
datasets/raw/kin8nm/kin8nm.csv
```

---

## 41. `nexreg: command not found`

Install the package in editable mode:

```bash
pip install -e .
```

or call the module directly:

```bash
python -m nexreg.interfaces.cli validate
```

---

## 42. Results are being written to the wrong directory

Check the environment variable:

Linux/macOS:

```bash
echo "$NEXREG_RESULTS_DIR"
```

Windows PowerShell:

```powershell
$env:NEXREG_RESULTS_DIR
```

For a normal local execution, leave the variable unset and the project will use:

```text
<project>/outputs/
```

For Code Ocean only, it should be:

```text
/results
```

---

## 43. `Compute Quota Exceeded` in Code Ocean

This is a platform resource/quota condition rather than a NEX-REG scientific-code error.

The complete 30-seed study is long-running. Confirm that the account/capsule has enough compute time and storage before restarting the full study.

---

## 44. Figures or tables are missing

Confirm that the local publication result exists:

```text
outputs/runs/table5/combined.csv
```

For a Code Ocean reproduction, the equivalent generated evidence is:

```text
/results/runs/table5/combined.csv
```

Then run, in order:

```bash
nexreg statistics
nexreg tables
nexreg figures
nexreg audit
```

Auxiliary figures also require the corresponding auxiliary CSVs under `runs/`.

---

# Repository

## GitHub

The official source repository for NEX-REG is:

```text
https://github.com/danilomonteirosouza/nex-reg
```

The repository contains the implementation, configurations, documentation, tests, and the `outputs/` structure used for the publication results. The Code Ocean capsule uses the same codebase but redirects the outputs of the independent reproduction run to `/results`.

---

# Documentation index

## 45. Additional documentation

Start here:

```text
docs/architecture.md
```

Method details:

```text
docs/method/nex_reg.md
docs/method/kernelized_level_sets.md
docs/method/mumford_shah_potts.md
```

Protocol and fairness:

```text
docs/protocol/granite_protocol.md
docs/protocol/fairness_protocol.md
```

Reproducibility:

```text
docs/reproducibility.md
VALIDATION_REPORT.md
```

Research context:

```text
docs/research/hypotheses.md
docs/research/limitations.md
docs/research/novelty_audit.md
docs/research/state_of_the_art.md
SOURCES.md
```

---

# Reproduction boundary

## 46. Clean-room implementation

This repository does not vendor GRANITE or PyFD.

It contains a clean-room implementation based on the public methodology and benchmark information required for protocol alignment, including:

- regional loss definitions;
- data transformations;
- split and sampling policy;
- predictive-model protocol;
- recursive regionalization behavior;
- held-out comparison logic.

Protocol-parity tests independently check important formula and implementation paths.

Therefore:

- a passing software suite establishes implementation consistency;
- close reproduction of published GRANITE values supports protocol alignment;
- scientific claims about NEX-REG must be derived from the full generated outputs.

---

# License

## 47. Current repository license status

The current repository states:

```text
Research code. Copyright (c) 2026.
All rights reserved by the project authors unless a separate license is added before public release.
```

Third-party datasets and cited algorithms retain their original licenses and terms.

Review `LICENSE` before redistribution or public release.

---

# Quick reproduction checklist

## 48. Minimal checklist

```text
[ ] Python >= 3.10
[ ] Bike dataset placed under datasets/raw/bike/hour.csv
[ ] Kin8nm dataset placed under datasets/raw/kin8nm/kin8nm.csv
[ ] Dataset checksums verified
[ ] Package installed with pip install -e ".[dev]"
[ ] pytest -q passes
[ ] nexreg validate passes
[ ] nexreg audit passes
[ ] enough compute/storage is available
[ ] NEXREG_RESULTS_DIR points to the intended output root
[ ] nexreg run completes
[ ] runs/table5/combined.csv has 2,880 rows
[ ] auxiliary CSV row counts match the expected values
[ ] statistics/paired.csv is generated
[ ] tables/ contains all manuscript summaries
[ ] figures/ contains vector PDFs
[ ] audits/audit.json is regenerated
```

---

## 49. One-command scientific reproduction

After the environment and datasets are ready:

```bash
nexreg run
```

For a normal local execution, the complete publication results are written to:

```text
outputs/
```

The primary benchmark is:

```text
outputs/runs/table5/combined.csv
```

and the manuscript-oriented statistical, tabular, graphical, and audit outputs are located under:

```text
outputs/statistics/
outputs/tables/
outputs/figures/
outputs/audits/
```

For the Code Ocean capsule only, the same workflow is redirected to:

```text
/results/
```

Thus, `outputs/` is the canonical local/publication result directory, while `/results/` contains the evidence and results produced by the Code Ocean reproduction run.
