# Reproducibility

- Dataset checksums are under `datasets/CHECKSUMS.sha256`.
- Every main output row stores dataset/model/seed/pair/depth, capacity, realized regions, alpha, background sizes, model-parameter hash, response-evidence hash and fairness result.
- Predictive models are cached under `outputs/models/` for the full benchmark.
- Each main explanation pair is designed to run in an isolated worker process.
- Validation fixtures are written only under `outputs/validation/`.
- Full scientific conclusions must be derived from `outputs/runs/table5/combined.csv` produced by `nexreg run` or `nexreg compare`, not from validation CSVs.
