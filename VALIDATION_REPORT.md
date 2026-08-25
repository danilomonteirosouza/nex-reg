# NEX-REG packaged-artifact validation report

Date: 2026-08-22

This report records software/protocol validation performed before packaging. It is **not** a scientific results section and does not claim NEX-REG superiority.

## 1. Unit/integration/protocol suite

Command:

```bash
pytest -q
```

Result before packaging: **34 passed**.

Coverage includes:

- Bike, Kin8nm and sklearn Diabetes loaders;
- GRANITE split and NumPy subsampling protocol;
- exact unique-value response-tensor optimization vs brute-force hybrids;
- independent checks of the four central loss formulas;
- MPlot bins and CFI conditional-tree leaf counts;
- optimized PDP-vs-ICE split scoring vs brute-force loss calls;
- GRANITE capacity/axis-aligned splitting;
- NEX-REG raw, radial and RKHS field bank;
- axis-aligned and radial level-set representation;
- multi-phase routing;
- one-region held-out normalization = 100% for all four pairs;
- architecture separation (NEX-REG core cannot import evaluation);
- fitted-model fingerprinting;
- paired statistics/Holm correction;
- Kin8nm, Diabetes and scalability auxiliary validation;
- reporting/figure generation;
- installed CLI audit.

## 2. Architecture/protocol audit

Command:

```bash
nexreg audit
```

Result:

```text
architecture: PASS
NEX-REG -> evaluation imports: none
paper/code alpha mismatch: RECORDED
paper alpha: 0.01
official benchmark-script alpha: 0.05
```

## 3. Installed smoke test

The project was installed using:

```bash
pip install -e ".[dev]" --no-build-isolation
```

The console command `nexreg` was then exercised with `audit` and `validate`. The Bike GBT/PDP-vs-ICE validation returned a single-region baseline of exactly 100% and valid outputs for depths 1–3 for both regionalizers.

## 4. Cross-path validation matrix

Command:

```bash
nexreg validate-matrix
```

Produced `outputs/validation/matrix.csv` with **32 rows** and exercised:

- models: GBT, MLP, RF;
- pairs: PDP-vs-ICE, PureRisk-vs-FullRisk, PDP-vs-MPlot, PFI-vs-CFI;
- methods: GRANITE and NEX-REG;
- depths: 0–3 in each selected coverage case.

All depth-0 remaining-disagreement values were exactly **100.0**.

The validation matrix is a software-coverage fixture, not the paper benchmark.

## 5. Published-background-size path

A real Bike path was executed with GBT, seed 0, PDP-vs-ICE and the published GBT background sizes:

- training background = 1000;
- test background = 2000.

The predictive model used the validation (non-tuned) GBT configuration so this test isolates protocol/runtime correctness rather than claiming full Table-5 replication.

Observed remaining disagreement (%):

| Depth | GRANITE | NEX-REG | GRANITE K | NEX-REG K |
|---:|---:|---:|---:|---:|
| 0 | 100.0000 | 100.0000 | 1 | 1 |
| 1 | 31.1086 | 31.1086 | 2 | 2 |
| 2 | 12.6253 | 13.0606 | 4 | 4 |
| 3 | 4.1960 | 4.1274 | 6 | 8 |

The corresponding published GRANITE Table-5 means for GBT/PDP-vs-ICE are 100, 30, 12 and 4. The closeness is a useful protocol-alignment check, but it is **not presented as exact replication**, because this validation did not execute the released hyperparameter-search protocol.

End-to-end elapsed time for this 1000/2000 validation path was about **26 seconds** in the packaging environment. Peak process RSS reported by the run was about **750 MB**.

## 6. Auxiliary-track validation

Validation artifacts were generated for:

- Kin8nm: 8 rows;
- Diabetes grouped sensitivity: 3 rows;
- scalability fixture: 8 rows;
- NEX-REG synthetic controls: 18 rows.

These are stored under `outputs/validation/`.

## 7. Scientific boundary

The complete `nexreg run` configuration contains the full seeds/models/pairs/depths and auxiliary tracks. The entire 5-seed × 3-model × 4-pair benchmark with RandomizedSearchCV was **not executed during packaging**, because it is a long scientific experiment rather than a software smoke test.

Accordingly:

- the package is validated for installation, routing, formulas, data paths, full background sizes and all central XAI-pair code paths;
- the project does not ship fabricated full-study results;
- claims of statistical superiority must be made only after `nexreg run` finishes and the generated outputs are analyzed.

## 8. Environment-level dependency note

A global `pip check` in the packaging container reports an unrelated pre-existing conflict: `moviepy 2.2.1` requires `pillow<12`, while the container has Pillow 12.3. NEX-REG depends on neither MoviePy nor Pillow. Editable installation of NEX-REG and all NEX-REG imports/commands succeeded.

## 9. Final ZIP revalidation

The first packaged ZIP was extracted into a clean directory and tested from the extracted source tree. Results: **34/34 tests passed**, architecture/protocol audit passed, and the extracted `validate` smoke completed with depth-0 = 100%. After recording this result in the report, the final ZIP was rebuilt; the code and configuration were unchanged by that report-only update.
