# FTFLFD Codex agentic iteration archive

This directory is the publication and accountability boundary for the Codex-led
autonomous research series performed on 2026-07-26 and 2026-07-27.

## Scope

- Human-authored baseline: iterations 001-008. These remain in their original
  locations and are not part of this archive.
- Codex agentic series: iterations 009-086, 78 iterations in total.
- Branch: `codex/autonomous-rd-20260726`.
- Final implementation commit before this archive: `c37e48e`.
- Prediction universe: 20,282 fixed road-grid cells derived independently from
  crash outcomes.
- Development interval: 2020-2021.
- Sealed confirmation intervals: B1 2022, B2 2023, B3 2024-2025, B4 2026.

The canonical executable code and machine-readable results remain under
`src/`, `data/raw/`, and `experiments/`. Keeping those paths stable preserves
reproducibility. This folder publishes a self-contained index and narrative
record linking every canonical artifact.

## Final outcome

No temporally eligible model satisfied every locked acceptance constraint.
The strongest development policy is the OR of iteration 082 and iteration 083.

| Metric | Required | Observed | Outcome |
|---|---:|---:|---|
| Fatal-window recall | >= 0.50 | 0.4717349 (242/513) | Fail by 15 windows |
| Precision | >= 0.05 | 0.0500378 | Pass |
| Flag rate | <= 0.30 | 0.0704673 | Pass |

This result is an evidence-backed improvement, not a passing model and not a
deployment approval. No confirmation split was opened.

## Archive contents

| Document | Purpose |
|---|---|
| [FINAL_RESULTS.md](FINAL_RESULTS.md) | Final metrics, comparison, decision, and limitations |
| [ITERATION_INDEX.md](ITERATION_INDEX.md) | Complete iteration-by-iteration accountability index |
| [ARTIFACT_MANIFEST.md](ARTIFACT_MANIFEST.md) | Canonical code, evidence, data provenance, and report locations |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Environment, verification, and rerun instructions |
| [GOVERNANCE.md](GOVERNANCE.md) | Ownership boundary, integrity guarantees, and frozen assets |

The detailed timestamped narrative is maintained in
[`experiments/engineering_journal_20260726.md`](../../experiments/engineering_journal_20260726.md).
The full technical handoff is
[`docs/research/2026-07-27_final_evaluation_handoff.md`](../../docs/research/2026-07-27_final_evaluation_handoff.md).

