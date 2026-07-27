# Reproducibility and verification

## Environment

Use Python 3.11 from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The final verification completed with 18 passing tests. Changed Codex files
also passed targeted Ruff checks. Older repository-wide lint debt is not
misrepresented as part of this series.

## Reproduce an iteration

Every numbered run has a module entry point. For example:

```powershell
.\.venv\Scripts\python.exe -m src.training.run_iter_067
.\.venv\Scripts\python.exe -m src.training.run_iter_082
.\.venv\Scripts\python.exe -m src.training.run_iter_083
.\.venv\Scripts\python.exe -m src.training.run_iter_086
```

These commands can be computationally expensive and require locally ingested
raw data. Read the corresponding `experiments/iter_NNN/metrics.json` and runner
before rerunning. Never use B1-B4 to select features, models, thresholds, or
ensembles.

## Open-data dependencies

The pipeline uses only documented public sources, including VTrans historical
road, AADT, ARAN and crash products, 2010 Census density, USGS 3DEP terrain,
and USGS GAP/LANDFIRE 2011 land cover. Downloaders record source URLs and hashes
where applicable. Raw data is not committed.

## Final-policy reproduction caveat

The iteration-082/083 OR result is a development policy discovered during
diagnostic combination analysis. It is not serialized as a deployable frozen
threshold bundle and has not been evaluated on confirmation data. Reproducing
its development metric does not convert it into an approved model.

