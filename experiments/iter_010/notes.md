# Iteration 010: expanding-rate burn-in

Objective: test whether excluding immature early expanding histories repairs iteration 009 without changing the model or feature set.

Alternatives considered: Bayesian smoothing and fixed historical priors. A cutoff sweep was chosen because it isolates one assumption and does not introduce a fitted prior.

Result: none of the 2012, 2014, 2016, or 2018 cutoffs produced an exact score threshold satisfying fatal recall >= 0.50, precision >= 0.05, and flag rate <= 0.30. The change is rejected; see `metrics.json` and `burn_in_sweep.csv`.

Environment: identical to the frozen package snapshot stored in `../iter_009/requirements_frozen.txt`.
