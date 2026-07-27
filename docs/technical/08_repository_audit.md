# Repository Audit — 2026-07-26

## Executive finding

FTFLFD has a coherent rare-event objective and unusually explicit operating
constraints, but it is not deployment-valid yet. The reproduced champion has
no threshold satisfying all three constraints, and two forms of temporal
leakage were discovered in the data construction.

## Architecture and data flow

```mermaid
flowchart LR
    A[Yearly VTrans crash CSVs] --> B[Ingestion and target mapping]
    B --> C[Chronological split plus 30-day gaps]
    C --> D[Hybrid LRS/grid assignment]
    D --> E[30-day labels every 7 days]
    E --> F[Segment and calendar features]
    F --> G[Scaler plus classifier]
    G --> H[Constrained operating point]
    H --> I[Validation and frozen benchmarks]
```

Core dependencies are pandas/numpy for data, scikit-learn for modeling,
GeoPandas/Shapely for spatial work, PyYAML for configuration, and joblib for
artifacts. Raw data is local and ignored; experiment metadata is tracked.

## Confirmed defects

### 1. Training feature temporal leakage

`compute_segment_rates` uses all 2010–2019 crashes, then attaches those rates
to every 2010–2019 training window. A window in 2010 therefore sees crashes
from later years. Validation features are forward-only, but the fitted model
learns from contaminated training features.

Iteration 009 implemented expanding, as-of-window rates. It increased fatal
recall at threshold 0.5 from 0.508 to 0.636, but failed operating constraints
(precision 0.0436; flag rate 0.4575) and was rejected as a model.

### 2. Future-selected prediction universe

Each split builds its segment universe from crashes occurring inside that
split. Validation contains exactly 4,139 segments on every cycle because those
segments are selected using 2020–2021 crash records. At a real prediction date,
future crash locations are unknown. 431 validation segments (10.4%) were not
present in training. A prospective system needs a fixed universe constructed
from the statewide road network, not future outcomes.

### 3. Historical model artifact overwrite

The tracked `iter_001/model.pkl` no longer reproduces `iter_001/metrics.json`.
It produces fatal recall 0.536, precision 0.04994, and flag rate 0.3425. A clean
reproduction was written to `experiments/baseline_reproduction_20260726`
without altering historical files.

### 4. No effective tests before this branch

All five original test files were zero bytes. Unrestricted pytest also
collected credential-dependent scratch scripts and failed. `pytest.ini` now
limits discovery to `tests/`; eight substantive tests cover constrained
evaluation, time boundaries, expanding features, hierarchical features, and
spatial joins.

### 5. Documentation drift

The README stated Random Forest was in progress at iteration 004, while the
registry already contained eight iterations and rejected LightGBM. Several
claims described iter_001 as constraint-compliant even though its 31.7% flag
rate exceeds the 30% ceiling.

## Data-quality observations

- Registered master data: 179,282 records; 123 null-date ghost rows are
  intentionally excluded from yearly files.
- 3,030 records lack usable spatial coordinates (previously documented).
- Validation prevalence is 11,555 / 397,344 = 2.91% positive windows.
- Overlapping 30-day labels at a 7-day step create serial dependence; IID
  confidence intervals are inappropriate.
- Injury severity is not granular enough to isolate serious injury.
- VTrans road geometry nearest-join coverage within 50 m is 94.61% of training
  crashes and 98.23% of fatal crashes; 96.82% of training windows receive a
  road mapping. Individual road attributes nevertheless failed Gate 2.

## Technical debt and bottlenecks

- Iteration runners duplicate loading, fitting, logging, and serialization.
- Config versions and model code contain stale hard-coded values.
- Requirements use broad ranges; experiment-level freezes now mitigate but do
  not replace a project lock file.
- Generated model artifacts lack a central registry/checksum verifier.
- Calibration, latency, peak memory, drift, and failure-case reporting are not
  integrated into one evaluator.
- The current window generator is nested Python iteration and does not accept a
  fixed external road universe.
- B4 must remain untouched until the framing and model are finalized.

## Recommended architecture

1. Construct a fixed road/grid universe from the official VTrans archive.
2. Assign crashes to that universe by nearest geometry with audited distance.
3. Generate labels against the fixed universe, including true zero-event roads.
4. Compute all history features as-of prediction time.
5. Use rolling-origin development folds with a 30-day purge.
6. Optimize a constrained ranking operating point on development data.
7. Calibrate on independent temporal data and evaluate B4 only once.

