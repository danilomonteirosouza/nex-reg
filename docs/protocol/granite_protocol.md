# GRANITE protocol reproduced by this project

## Main Bike benchmark

- 80/20 split by seed.
- Seeds: 0,1,2,3,4.
- Models: HistGradientBoostingRegressor, RandomForestRegressor, MLPRegressor(max_iter=1000).
- RandomizedSearchCV with 5-fold shuffled KFold, seed-matched CV, RMSE scoring.
- Candidate repetitions: GBT 80; RF 20; MLP 20.
- Background train/test: GBT 1000/2000, RF 500/1000, MLP 1000/2000.
- Depths: 0,1,2,3.
- Minimum leaf size: 20.
- Numeric split-candidate denominator: B=40.
- Four losses: PDP vs ICE, Pure Risk vs Full Risk, PDP vs MPlot, PFI vs CFI.
- MPlot numeric bin count: 5.
- CFI conditional trees: at most 5 leaves.
- Main metric: held-out remaining disagreement, normalized to the single-region test baseline.

## Regional test reconstruction

Regions are learned on training background. Test observations are routed through the learned regionalizer. For each test region, response evidence and conditioning bins are reconstructed on that region before the loss is evaluated. The region loss is weighted according to the released benchmark aggregation. NEX-REG and GRANITE call the same evaluator.

## Bike preprocessing

Drop `dteday`, `casual`, `registered`, `instant`, `atemp`, `season`; multiply `temp` by 41; decrement `mnth`; shuffle with seed 42. The tree feature type for `weathersit` remains integer/numeric, while MPlot/CFI conditioning treats indices `[0,1,3,4,5,6]` as categorical, matching the benchmark utility.

## Paper/code alpha mismatch

The paper table uses `alpha=0.01`; the released shell passes `alpha=0.05`. The project records both. Primary paper-facing replication uses 0.01; 0.05 is a separate sensitivity setting.

## Clean-room boundary

The project implements only singleton anchored response evidence needed for the central benchmark. It does not vendor PyFD. Exact equality to the authors' serialized decompositions is therefore a result to test, not an assumption.
