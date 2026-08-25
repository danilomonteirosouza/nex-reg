# NEX-REG — Nonlinear Explanatory Regimes

**NEX-REG** is a clean-room Python research implementation for regional/glocal XAI. It studies the same scientific problem as GRANITE — identifying regions of input space where feature-based explanations disagree less — while replacing recursive axis-aligned partitioning with a **Mumford–Shah/Potts-inspired variational regionalizer represented by kernelized multiphase level sets**.

## Scientific contrast

- **GRANITE:** explanation disagreement + recursive axis-aligned tree regionalization.
- **NEX-REG:** the same regional disagreement target + variational fidelity/boundary energy + nonlinear implicit regions.

The comparison shares dataset, preprocessing, split, seed, predictive model, training/test backgrounds, response evidence, regional-capacity budget and held-out evaluator. An architecture audit prevents the NEX-REG core from importing `nexreg.evaluation`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell
python -m pip install --upgrade pip
pip install -e ".[dev]" --no-build-isolation
```

Python 3.10+ is supported. CPU execution is the reference path.

## Commands

There is **no development profile**. `run` is the complete configured study.

```bash
nexreg run                 # full configured study
nexreg compare             # main Bike/Table-5 NEX-REG vs GRANITE comparison
nexreg reproduce-granite   # GRANITE-only main benchmark
nexreg run-nexreg          # NEX-REG-only main benchmark
nexreg statistics          # paired secondary analysis
nexreg tables              # summary tables + paper reference column
nexreg figures             # comparison figures
nexreg scalability         # scalability track
nexreg audit               # architecture/protocol audits
```

Software-validation commands are intentionally separate from the research profile:

```bash
nexreg validate
nexreg validate-matrix
pytest -q
```

Validation outputs go to `outputs/validation/` and are never treated as scientific full-study results.

## Main benchmark

The main Table-5-style benchmark is **Bike Sharing**, with:

- seeds: `0..4`;
- models: HistGradientBoostingRegressor, MLPRegressor, RandomForestRegressor;
- depths: `0..3`;
- pairs: `PDP_vs_ICE`, `PureRisk_vs_FullRisk`, `PDP_vs_Mplot`, `PFI_vs_CFI`;
- model-specific backgrounds: GBT `1000/2000`, RF `500/1000`, MLP `1000/2000` (train/test);
- held-out remaining disagreement normalized so the single-region baseline is 100%.

Kin8nm, Diabetes, synthetic controls and scalability are **separate auxiliary tracks**, not mislabeled as Table 5.

## GRANITE paper/code mismatch

The published Table 5 reports `alpha=0.01`, while the public benchmark shell script passes `alpha=0.05`. Both are recorded in `configs/granite.yaml`. The primary reproduction policy uses the paper value; `0.05` is reserved for code-native sensitivity analysis.

## NEX-REG method boundary

The implementation uses proposal fields derived from input geometry and a disagreement signature, but proposal scores never decide the final scientific partition. Candidate partitions are accepted by:

```text
exact training regional disagreement + empirical boundary regularization
```

The held-out evaluator is outside `src/nexreg/methods/nex_reg/` and is not imported by the method.

The field bank includes standardized coordinates, squares, pair products, sums/differences, radial fields and an RBF/RKHS disagreement field. Multi-phase solutions combine binary implicit level sets into phase codes, allowing nonlinear and disconnected regimes. See `docs/method/`.

## Clean Architecture

```text
src/nexreg/
├── domain/          # entities/contracts
├── application/     # study orchestration/reporting
├── methods/         # GRANITE and NEX-REG regionalizers
├── explainers/      # shared response evidence and disagreement oracles
├── data/            # loaders, official preprocessing, splits/sampling
├── models/          # estimators, search spaces, CV
├── protocols/       # GRANITE constants and auxiliary tracks
├── evaluation/      # held-out metrics/statistics
├── audit/           # fairness/architecture checks
├── visualization/   # output plotting hooks
├── infrastructure/  # configuration/runtime support
└── interfaces/      # CLI
```

## Reproduction boundary

This repository does **not** vendor GRANITE or PyFD. It contains a clean-room translation of the public singleton anchored-decomposition formulas, loss definitions, data transformations, sampling/CV policy and regional test reconstruction. Protocol-parity tests independently check those translations.

Therefore:

- a passing software suite establishes implementation consistency;
- close values to the paper are evidence of protocol alignment;
- **exact scientific replication or NEX-REG superiority must only be claimed from the full generated study outputs**.

See `VALIDATION_REPORT.md`, `docs/protocol/granite_protocol.md`, and `docs/research/novelty_audit.md`.
