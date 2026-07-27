# Iteration 011: fatal-case weighting

Objective: test whether greater optimization weight on fatal-positive observations improves the primary metric within the operational budget.

Alternatives considered: a separate fatal classifier and nonlinear learners. Sample weighting was selected as the smallest controlled change to the reference logistic regression.

Result: weighting raised default-threshold fatal recall, but also raised the fraction of segments flagged. No multiplier produced an exact score threshold satisfying every constraint. The change is rejected; see `metrics.json` and `fatal_weight_sweep.csv`.

Environment: identical to the frozen package snapshot stored in `../iter_009/requirements_frozen.txt`.
