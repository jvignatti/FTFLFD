# Artifact manifest

This manifest separates publication documents from canonical executable and
machine-readable artifacts. Relative links resolve from this directory.

## Primary reports

- [Final evaluation handoff](../../docs/research/2026-07-27_final_evaluation_handoff.md)
- [Autonomous R&D report](../../docs/research/2026-07-26_autonomous_rd_report.md)
- [Engineering journal](../../experiments/engineering_journal_20260726.md)
- [Repository audit](../../docs/technical/08_repository_audit.md)
- [Reproducibility guide](../../docs/technical/09_reproducibility.md)
- [Model card](../../docs/model_card.md)
- [Protocol deviations](../../docs/technical/protocol_deviations.md)

## Experiment evidence

- Human baseline evidence: `experiments/iter_001` through `iter_008`; preserved
  outside this agentic archive and not modified by this publication.
- Codex evidence: `experiments/iter_009` through `iter_086`.
- Each tracked experiment directory contains the applicable combination of
  metrics, configuration, feature importance, threshold/rank searches,
  provenance, runtimes, lineage, and frozen requirements.
- Baseline reproduction evidence is in
  `experiments/baseline_reproduction_20260726`.

## Executable implementation

- Iteration entry points: `src/training/run_iter_009.py` through
  `src/training/run_iter_086.py`.
- Shared fixed-universe, feature, evaluation, and training utilities:
  `src/data`, `src/features`, `src/evaluation`, and `src/training`.
- Historical/open-data ingestion scripts: `data/raw/pull_*.py`.
- Relevant final additions include `pull_usgs_terrain.py`,
  `pull_usgs_gap_forest.py`, and the historical AADT/road/ARAN extractors.
- Tests: `tests/`.

## Commit provenance

The autonomous series was recorded in these commits before archive publication:

| Commit | Recorded work |
|---|---|
| `aa315cb` | Autonomous experiments and provenance audit |
| `8493d07` | Poisson and Census risk signals |
| `a1744ef` | Fatal ranking and calibration strategies |
| `3380ed0` | USGS terrain experiments |
| `c37e48e` | Final forest-risk evaluation |

Use `git show <commit>` and the per-iteration JSON artifacts for an immutable
audit trail. Raw source datasets, large score vectors, and model binaries are
intentionally ignored under the repository data policy; download scripts,
source URLs, hashes, and aggregated results are tracked instead.

