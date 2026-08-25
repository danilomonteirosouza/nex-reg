# NEX-REG Windows Console ASCII Patch

Fixes a Windows PowerShell `UnicodeEncodeError` caused by the Unicode approximation symbol in the progress ETA.

Changes:
- `ETA≈...` -> `ETA~...` (ASCII only).
- Progress output is encoded using the active console encoding with replacement fallback, so display-only characters cannot abort a scientific run.
- No scientific method, dataset, seed, model, loss, region budget, or evaluation rule is changed.

Apply over the project root and allow replacement of files.
