# Deployment-Available Prediction Universe

## Problem

The legacy generator creates each split's segment set from crashes occurring
inside that split. A segment with no future crash receives no negative rows,
and a new future crash creates a prediction unit retrospectively. This leaks
future outcome location into evaluation and inflates prevalence and precision.

## Corrected design

Iteration 012 constructs a fixed grid from the official VTrans Trans_RDS road
archive. Every approximately 1 km cell intersected by a road is included,
whether or not a crash occurred there. The same 20,282 cells are evaluated in
every weekly cycle. Crash coordinates determine labels but never row existence.

```mermaid
flowchart LR
    R[VTrans road polylines] --> G[Fixed road-grid intersection]
    G --> U[20,282 prediction cells]
    C[Crash events] --> A[Coordinate assignment]
    U --> W[All cells x all weekly windows]
    A --> L[Window labels]
    W --> L
    L --> F[As-of historical features]
    F --> M[Constrained evaluation]
```

## Coverage and consequences

The fixed universe covers 99.42% of validation crashes and 123 of 124 fatal
crashes. Validation prevalence is 0.56%, compared with 2.91% in the invalid
future-selected design. This explains why legacy precision estimates do not
transfer to deployment.

The corrected reference has no operating threshold satisfying all constraints.
At 30% flags it captures 79.14% of fatal windows but precision is 1.65%. At the
5% precision floor it captures 39.77% of fatal windows and flags 6.80% of rows.

## Reproduction

Run `python -m src.training.run_iter_012`. The source archive and shapefile
hashes are registered in `data/raw/file_hashes.json`; generated score vectors
and raw geometry remain ignored.
