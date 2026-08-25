# Datasets

The project never silently substitutes synthetic data for a missing public benchmark.

## Bike Sharing

File: `raw/bike/hour.csv`

Public UCI Bike Sharing hourly dataset mirror used to materialize the benchmark. The loader reproduces GRANITE's released transformations: remove identifiers/leakage columns, remove `atemp` and `season`, multiply `temp` by 41, decrement `mnth`, shuffle with seed 42, and retain the ten benchmark features.

## Kin8nm

File: `raw/kin8nm/kin8nm.csv`

Public Kin8nm regression dataset materialized from a public UCI mirror used by NGBoost.

## Diabetes

Loaded from `sklearn.datasets.load_diabetes`; no local raw file is required.

Checksums for the materialized CSV files are stored in `CHECKSUMS.sha256`.
