# NEX-REG method

NEX-REG (Nonlinear Explanatory Regimes) searches for a partition of the training background that lowers the same regional disagreement studied by GRANITE while controlling regional-boundary complexity.

Conceptually:

\[
J(\Pi)=F_{\mathrm{XAI}}(\Pi)+\lambda B(\Pi).
\]

`F_XAI` is computed by the exact training disagreement oracle. `B` is a finite-sample boundary/complexity regularizer. The implementation is explicitly described as **Mumford–Shah/Potts-inspired**, not as the classical image functional itself.

## Candidate fields

Input features are standardized and transformed into implicit candidate fields:

- coordinate fields `x_j`;
- squared fields `x_j^2`;
- products `x_i x_j`;
- sums and differences;
- radial fields `x_i^2 + x_j^2`;
- an RBF/RKHS field fitted to the norm of a training disagreement signature.

The disagreement-aware RBF field proposes geometry; it does not replace the exact regional loss.

## Level-set representations

Two admissible finite representations are compared:

1. one implicit field with one or more thresholds;
2. true multi-phase coding using multiple binary implicit fields.

For `q` fields, a sample receives a phase code from the signs of the fields relative to their thresholds, allowing up to `2^q` regimes. Unseen test phase codes are routed to the closest observed code in Hamming distance.

## Selection

A fast signature-based proxy screens candidates. The accepted partition is scored again with the exact training regional disagreement and boundary energy. Held-out observations are never used to choose a partition.
