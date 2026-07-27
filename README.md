# FTFLFD

Proactive traffic fatality and injury risk modeling for Vermont road segments.

## Objective

Identify road segments with elevated risk of fatal or injury crashes within the next 30 days using historical crash data and temporal patterns.

**Current limitation:** The source dataset does not distinguish serious from minor injuries. The model treats all injury severities as positive. Serious-injury granularity requires a future data source.

## Current Status (2026-07-26)

- **Dataset:** 179,282 Vermont crash records (2010-2026) from VTrans
- **Pipeline:** Ingestion -> splitting -> window generation -> features -> training -> constrained evaluation
- **Reference model:** Logistic regression. Its reproduced default operating point is **not deployable** because its 31.72% flag rate exceeds the 30% operational budget.
- **Validation result:** Recall 56.88%, fatal recall 50.80%, precision 5.21%, flag rate 31.72% on 2020-2021.
- **Decision:** No new champion was promoted. Leakage-safe segment rates, burn-in periods, and fatal weighting did not produce an operating point satisfying all constraints.
- **Known blocker:** The validation universe is selected using segments observed in the future evaluation period. This must be replaced with a deployment-available road inventory before predictive claims are production-ready.

These values are independently reproduced in `experiments/baseline_reproduction_20260726/metrics.json`. See the [autonomous R&D report](docs/research/2026-07-26_autonomous_rd_report.md) for confidence intervals, controlled experiments, and limitations.

## How It Works

The system uses hybrid spatial segmentation:

- **Primary:** 1-mile segments on state routes via Vermont Linear Reference System
- **Secondary:** 1 km grid cells for roads without LRS coverage

Rolling 30-day prediction windows with a 7-day step generate segment-level observations. The model trains on 2010-2019 and validates on 2020-2021, including the COVID disruption.

## Data Policy

- Raw crash data is never committed to this repository
- All data stays local on the machine running the model
- SHA-256 hashes of data files are tracked for audit and reproducibility
- Only aggregated, non-sensitive outputs appear in `data/public/`
- This data is exempt from discovery or admission under 23 U.S.C. section 409

## Methodology

- One change per iteration
- Three-gate feature acceptance test: availability, signal, incremental gain
- Fatal recall is primary; precision and flag-rate constraints are mandatory
- Frozen benchmark sets are not used for tuning decisions
- Every retained experiment records inputs, configuration, seed, and outputs

See `CLAUDE.md` for the authoritative engineering specification.

## Documentation

| Document | Purpose |
|---|---|
| `CLAUDE.md` | Authoritative project rules and constraints |
| `docs/technical/01_project_design.md` | Initial system design |
| `docs/technical/02_covid_impact.md` | Why 2020-2021 is the validation set |
| `docs/technical/03_prediction_unit.md` | Hybrid segmentation definition |
| `docs/technical/08_repository_audit.md` | Architecture, data flow, debt, and leakage audit |
| `docs/technical/09_reproducibility.md` | Exact reproduction and verification commands |
| `docs/research/2026-07-26_autonomous_rd_report.md` | Research, experiments, statistics, and decisions |
| `docs/model_card.md` | Intended use, performance, risks, and limitations |
| `experiments/engineering_journal_20260726.md` | Timestamped engineering journal |
| `data/raw/INGEST_NOTES.md` | Raw-data documentation and quality issues |

## Environment

- Python 3.11
- Install: `python -m pip install -r requirements.txt`
- Tests: `python -m pytest -q`
- Baseline reproduction: `python -m src.training.reproduce_baseline`
- Controlled experiments: `python -m src.training.run_iter_009`, `run_iter_010`, and `run_iter_011`

## License

Apache 2.0
