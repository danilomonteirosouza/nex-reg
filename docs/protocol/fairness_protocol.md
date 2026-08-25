# Fairness protocol

A valid head-to-head comparison requires identical:

- dataset and preprocessing;
- train/test indices;
- seed;
- fitted predictive model;
- training/test backgrounds;
- explanation-response evidence;
- explanation pair;
- regional capacity (`2**depth`);
- held-out evaluator and normalization.

NEX-REG may realize fewer regions than its capacity if the training energy rejects an extra phase. Both capacity and realized K are persisted.
