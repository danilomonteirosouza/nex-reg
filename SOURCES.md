# Primary implementation sources

The clean-room implementation was checked against the public GRANITE repository and paper. No GRANITE/PyFD source is copied into this repository.

- GRANITE repository: https://github.com/gablabc/GRANITE
- Public loss formulas: https://raw.githubusercontent.com/gablabc/GRANITE/main/granite/losses.py
- Public effect formulas: https://raw.githubusercontent.com/gablabc/GRANITE/main/granite/experiments.py
- Benchmark utilities: https://raw.githubusercontent.com/gablabc/GRANITE/main/experiments/benchmark/utils.py
- Benchmark shell configuration: https://raw.githubusercontent.com/gablabc/GRANITE/main/experiments/benchmark/script_granite.sh
- Paper: GRANITE: A Generalized Regional Framework for Identifying Agreement in Feature-Based Explanations, AISTATS 2026, PMLR 300.

## Methodological inspiration for NEX-REG

NEX-REG uses established variational-segmentation ideas (Mumford–Shah/Potts) and level-set/RKHS representations as mathematical inspiration. The project does not claim invention of those techniques. Its research hypothesis is the use of this family to formulate regional explanation disagreement with nonlinear explanatory regimes.
