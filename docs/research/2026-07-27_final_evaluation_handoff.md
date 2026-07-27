# FTFLFD final evaluation handoff

## Executive result

No temporally eligible model or policy passed all three development gates.
The strongest policy is the OR of iterations 082 and 083:

| Metric | Required | Observed | Result |
|---|---:|---:|---|
| Fatal-window recall | >= 0.50 | **0.4717 (242/513)** | Fail by 15 windows |
| Precision | >= 0.05 | **0.05004** | Pass |
| Flag rate | <= 0.30 | **0.07047** | Pass |

The policy selects approximately 144,351 of 2,048,482 development rows and
captures approximately 7,223 positive rows. It must not be described as a
successful or production-approved model because fatal recall is below 0.50.

## Models in the final policy

- **Iteration 082:** eligible LightGBM binary classifier using strictly
  historical crash rates, lagged/frozen 2016 AADT, March 2018 road geometry,
  historical ARAN measurements, 2010 Census density, and USGS 3DEP terrain.
  Standalone fatal recall is 0.4542, precision 0.05002, flag rate 0.07119.
- **Iteration 083:** stride-5 Poisson severity-frequency model over the same
  eligible context, with fatal count weight 25. Standalone fatal recall is
  0.4425, precision 0.05004, flag rate 0.06887. Its value is complementary
  ranking, not standalone performance.
- The OR policy was confirmed on a 2,000x2,000 rank grid. The result is the
  development-set operating policy, not an untouched benchmark result.

## Improvement and provenance correction

The provenance-corrected reference, iteration 067, reached 0.4250 fatal recall.
The final policy improves this by 0.0468 absolute recall (11.0% relative) while
maintaining the same operational precision floor and a flag rate far below the
30% limit.

Results based on the 2024 AADT snapshot, including the former iteration-036
champion, are excluded from prospective claims for 2020-2021. The eligible
pipeline uses only covariates available before validation or temporally stable
physical data. The fixed 20,282-cell road universe is outcome-independent.

## Final run

Iteration 086 added USGS GAP/LANDFIRE 2011 forest adjacency, using four mirrored
official tiles and 25 samples per fixed cell. It tied iteration 082 standalone
recall at 0.4542 but did not improve either pairwise policy. It is rejected.
Per user instruction, no model training followed iteration 086.

## Validation and reproducibility

- Development period: 2020-2021; 2,048,482 fixed-universe rows.
- Fatal support: 513 windows; injury support: 11,017 windows.
- All 18 repository tests pass; changed-file Ruff checks pass.
- Random seed, hyperparameters, frozen Python environment, lineage, runtime,
  feature importance, validation scores, and reject/retain decisions are stored
  in each experiment directory.
- USGS terrain and GAP extractors record source URLs and SHA-256 provenance.
- Confirmation splits B1 (2022), B2 (2023), B3 (2024-2025), and B4 (2026)
  remain sealed because the development recall gate was not achieved.

## Evaluation recommendation

Evaluate the work as an evidence-backed improvement and reproducible research
pipeline, not as a passing predictive system. The strongest candidate for any
future continuation is the iteration-082/083 policy. Before deployment it still
requires a development recall pass, frozen operational threshold serialization,
cluster-aware uncertainty validation at the passing point, and untouched
confirmation evaluation.

## Integrity statement

The user's pre-existing modification to
`experiments/iter_001/feature_importance.csv` was never staged or altered by
Codex. Claude-side memory and configuration were not modified. Codex progress
was recorded only in the Codex-tagged `manual-FTFLFD` memory session.
