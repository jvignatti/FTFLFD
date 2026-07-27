# Final results and evaluation statement

## Decision

The Codex series ended at iteration 086 by user instruction. No candidate or
ensemble passed all three locked gates, so no champion was promoted.

The best eligible policy was the row-level logical OR of the operating policies
from iterations 082 and 083. A 2,000 by 2,000 rank-grid diagnostic confirmed
that this pair was the strongest evaluated combination.

| Candidate | Fatal recall | Precision | Flag rate | Decision |
|---|---:|---:|---:|---|
| Provenance-corrected reference, iter067 | 0.424951 | 0.050028 | 0.070491 | Reference only |
| Terrain LightGBM, iter082 | 0.454191 | 0.050025 | 0.071188 | Rejected standalone |
| Poisson severity-frequency, iter083 | 0.442495 | 0.050044 | 0.068869 | Rejected standalone |
| Forest-context LightGBM, iter086 | 0.454191 | 0.050014 | 0.070199 | Rejected |
| iter082 OR iter083 | **0.471735** | **0.050038** | **0.070467** | Best, but fails recall |

Relative to iteration 067, the final policy gains 0.046784 absolute fatal
recall, or approximately 11.0% relative. It remains 15 fatal windows short of
the required 257 of 513.

## Final experiment

Iteration 086 added three features derived from the USGS GAP/LANDFIRE National
Terrestrial Ecosystems 2011 product:

- forest fraction;
- whether the cell center is forest;
- forest-edge context.

Four public COG tiles supplied 25 samples per road cell and covered all 20,282
cells. The run tied iteration 082's standalone recall and did not improve the
best pair policy. It was rejected, and no later model was trained.

## Statistical and temporal validity

- The model-development set contains 2,048,482 rows and 513 fatal windows.
- Thresholds and combinations were evaluated only on the development interval.
- Confirmation sets B1-B4 remained sealed because the development gate failed.
- Metrics derived from the later-discovered 2024 AADT snapshot, including the
  former iteration-036 leader and derivatives, are disqualified from
  prospective claims.
- Iteration 067 establishes the corrected historical-covariate reference.
- A passing future candidate still requires cluster-aware uncertainty at its
  frozen operating point and untouched confirmation evaluation.

## Deployment statement

This system is research-only. It must not be represented as statistically
passing, production-ready, or suitable for automated enforcement or individual
risk decisions.

