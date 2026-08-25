# Mumford–Shah/Potts inspiration

The classical variational idea combines within-region fidelity with a penalty on discontinuities/boundaries. NEX-REG transfers this principle to explanatory disagreement:

```text
regional explanation-disagreement fidelity + boundary/phase complexity
```

The implementation is a discrete empirical relaxation for tabular point clouds. It does not claim to solve the continuous classical Mumford–Shah functional, and the paper should not make that claim.
