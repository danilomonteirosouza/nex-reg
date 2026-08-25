# Architecture

## Dependency rule

The scientific method is separated from evaluation and infrastructure:

```text
domain <- application <- adapters/interfaces
```

The key research rule is enforced by test: `src/nexreg/methods/nex_reg/**` cannot import `nexreg.evaluation`.

## Shared experimental path

```text
Dataset -> split -> predictive model -> shared response evidence
                                      -> shared training disagreement oracle
                                      -> GRANITE
                                      -> NEX-REG
Both -> same held-out regional evaluator -> statistics/tables/figures/audits
```

The same fitted model and response-evidence hash are recorded for both regionalizers. Region capacity is matched as `2**depth`; realized region count is reported separately.

## Process isolation

The full Bike benchmark is orchestrated per `model × seed × explanation pair` worker. The fitted predictive model is cached by model/seed, while each pair receives a fresh process. This prevents accumulated matrices, global NumPy RNG state and conditional-tree state from leaking across explanation pairs.
