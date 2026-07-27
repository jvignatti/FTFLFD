# Autonomous R&D Technical Report — 2026-07-26

## 1. Executive summary

Branch: `codex/autonomous-rd-20260726`

No predictive model was promoted because none satisfied all locked operational
constraints. The branch instead makes the evidence materially stronger:

- reproduced the historical baseline without overwriting it;
- proved that no exact baseline threshold is feasible;
- added dependence-aware 95% confidence intervals;
- found and corrected training-rate temporal leakage;
- found future-selection leakage in the prediction universe;
- tested burn-in and fatal-cost weighting, rejecting both with evidence;
- created a high-quality free VTrans coordinate join and rejected nine road
  attributes at Gate 2;
- added eight tests and deterministic evaluation utilities.

The strongest honest conclusion is that additional model complexity cannot
compensate for the current feature/universe design.

## 2. Baseline reproduction

| Metric | Reproduced iter_001 | 95% moving-block CI |
|---|---:|---:|
| Combined recall | 0.5688 | 0.5466–0.5865 |
| Fatal recall | 0.5080 | 0.4522–0.5659 |
| Injury recall | 0.5716 | 0.5469–0.5908 |
| Precision | 0.0521 | 0.0471–0.0563 |
| Flag rate | 0.3172 | 0.3024–0.3316 |

Training took 3.72 seconds and full scoring 0.52 seconds on the local machine.
The exact split hashes and environment freeze are in the experiment directory.

At an approximately 30% flag budget, baseline fatal recall is 0.482 and
precision is 0.0535. Thus the precision floor is met but fatal recall is not.

## 3. Experiments

| Experiment | Single change | Outcome |
|---|---|---|
| Baseline reproduction | None | Reproduced recorded metrics; infeasible |
| iter_009 | Full-period segment rates → as-of expanding rates | Fatal recall +0.128 at threshold 0.5, but 45.8% flag rate and 0.0436 precision; rejected |
| iter_010 | Earliest training year (2012/14/16/18) | No feasible cutoff; rejected |
| iter_011 | Fatal sample-weight multiplier (1/2/5/10/20) | Fatal recall up to 0.77 only at 55.9% flags; no feasible cutoff; rejected |
| Road context screen | Nine VTrans attributes | Gate 1 mostly passed; every attribute failed Gate 2 |
| Town hierarchy screen | Town historical rates | Static values appeared predictive; leakage-safe expanding fatal rate failed Gate 2 and was rejected |

No B1–B4 data influenced a decision. B4 was not read by any new experiment.

## 4. Statistical validation

Rows are not IID: 30-day outcome windows advance every seven days. The new
evaluator aggregates each weekly prediction cycle and uses a circular moving
block bootstrap with five-cycle blocks (35 days), 1,000 resamples, and seed 42.
This preserves short-range dependence induced by overlapping labels. Exact
score boundaries replace the prior coarse 0.01 threshold grid.

## 5. Research reviewed and decisions

- Scikit-learn's time-series guidance warns that future observations in lagged
  features produce optimistic evaluation and recommends time-aware splits with
  gaps. This motivated as-of expanding features and the universe audit.
- Scikit-learn's precision-recall and threshold guidance supports separating
  probability estimation from the operating decision and studying exact
  operating points under imbalance.
- Politis and Romano's stationary bootstrap motivates block resampling for
  weakly dependent observations; a fixed five-cycle block was used here to
  match the known label overlap.
- Scikit-learn documents that `class_weight` and `sample_weight` multiply in
  logistic loss. Crash-severity research also supports cost-sensitive learning.
  The tested formulation improved unconstrained recall but not ranking within
  the operational budget.
- Recent traffic-risk work emphasizes multi-granularity spatial context under
  sparse accidents. Town context was screened, but its leak-free form failed
  the project's signal gate.
- Official VTrans documentation identifies Trans_RDS as the authoritative
  statewide road-class source. A static official archive was used after the
  live ArcGIS query returned server errors.

## 6. Alternatives rejected

- Random Forest and LightGBM: previously exhausted on current features and
  violated flag/precision constraints.
- Coarse threshold search: replaced by exact unique-score search.
- AADT key join: 56.8% coverage, below the 95% gate.
- VTrans functional/road classes: adequate coordinate coverage but insufficient
  training-only MI.
- Static town aggregates: rejected after their signal disappeared when made
  temporally valid.
- Further weighting: changes recall/flag volume but not enough ranking quality.
- Deep learning: unjustified before fixing the prediction universe and adding
  high-coverage exogenous signal.

## 7. Explainability and failure analysis

The current linear model remains directly interpretable through standardized
coefficients. Permutation/SHAP analysis was not promoted because there is no
valid champion and SHAP would not resolve the framing leakage. The key failure
case is operational: at 30% capacity, more than half of fatal windows cannot be
captured with current scores. Confidence intervals also show baseline fatal
recall is not reliably above 0.50.

## 8. Risks and limitations

- Current validation selects segments using future crashes.
- The official road archive is a later vintage than early crash records.
- Fatal windows overlap; one crash can appear in multiple weekly labels.
- Serious and minor injuries cannot be separated.
- TomTom speed/road-use enrichment requires a missing `TOMTOM_API_KEY` and was
  not run.
- No final benchmark claim is made.

## 9. Required next work

1. Redesign window generation around a fixed prospective road/grid universe.
2. Rebuild all splits/features and re-establish a leakage-free baseline.
3. Add exogenous high-coverage exposure attributes (traffic volume, speed,
   weather, geometry) available at prediction time.
4. Run rolling-origin development validation and calibration.
5. Evaluate B4 once, only after the full pipeline is locked.

## 10. Reproduction

See `docs/technical/09_reproducibility.md`. All claimed numbers are stored in
machine-readable JSON/CSV files under `experiments/`.

## 11. Deployment-universe correction (2026-07-27)

This section supersedes the earlier statement that the future-selected universe
remains unresolved. Iteration 012 replaced it with 20,282 fixed cells
intersecting 78,195 official VTrans road polylines. The universe covers 99.42%
of validation crashes and 99.19% of validation fatal crashes. Training uses
10,506,076 segment-window rows and validation uses 2,048,482 rows.

The correction changes measured validation prevalence from 2.91% under the
future-selected universe to 0.56%. At the 30% budget, reference fatal recall is
0.7914 (95% moving-block CI 0.7326-0.8505), precision is 0.0165, and no exact
threshold is feasible. At the precision floor, fatal recall is 0.3977.

Iteration 013 added leakage-safe 3x3 neighborhood histories. All four features
passed Gate 2 (Spearman 0.073-0.107), but fatal recall at the precision floor
fell by 0.0214, so the group was rejected. Iteration 014 tested fatal sample
weights. The best observed gain was 0.0097, but its paired moving-block 95% CI
was 0.0000-0.0261 and the required fatal recall remained unmet; weighting was
rejected. Current historical-count features do not provide sufficient ranking
quality over the deployment universe.

The next research priority is high-coverage exogenous information available at
prediction time: traffic exposure, speed, geometry, and weather. The 5%
precision constraint should also be reviewed operationally now that prevalence
is measured against the full road inventory, without changing it for model
tuning unless stakeholders formally revise the contract.
