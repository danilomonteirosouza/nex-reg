# NEX-REG terminal progress patch

This patch adds concise terminal progress to long runs without changing any scientific configuration.

What it shows during `nexreg run`:

- full-study stage (1/8 ... 8/8);
- Bike/Table-5 global combination counter (1/60 ... 60/60);
- model, seed and XAI pair currently running;
- percentage completed, elapsed time and approximate ETA after each combination;
- worker stages: data/split, model cache or tuning, backgrounds, response tensor/oracle, held-out baseline and depths 0-3;
- per-method realized regions and remaining disagreement after each depth;
- low-frequency heartbeat every 60 seconds during model tuning and every 45 seconds during long explanation/evaluation steps;
- progress for Kin8nm, Diabetes, synthetic controls and scalability.

The detailed scientific outputs are unchanged and continue to be written under `outputs/`.

## Apply on Windows

Extract this ZIP over the root of the existing `nex-reg` project and allow Windows to replace files.
Because the project was installed with `pip install -e`, no reinstall is required.

Then run:

```powershell
nexreg audit
pytest -q
nexreg validate
nexreg run
```

## Disable progress temporarily

PowerShell:

```powershell
$env:NEXREG_PROGRESS="0"
nexreg run
```

Re-enable:

```powershell
Remove-Item Env:NEXREG_PROGRESS
```
