# Reproducibility Guide

Use Python 3.11 and the repository virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests notebooks/diagnostic
```

Reproduce the clean baseline:

```powershell
.\.venv\Scripts\python.exe -m src.training.reproduce_baseline
```

Reproduce controlled experiments:

```powershell
.\.venv\Scripts\python.exe -m src.training.run_iter_009
.\.venv\Scripts\python.exe -m src.training.run_iter_010
.\.venv\Scripts\python.exe -m src.training.run_iter_011
.\.venv\Scripts\python.exe -m src.training.run_iter_012
.\.venv\Scripts\python.exe -m src.training.run_iter_013
.\.venv\Scripts\python.exe -m src.training.run_iter_014
```

Download official road geometry and reproduce feature screens:

```powershell
.\.venv\Scripts\python.exe data/raw/pull_road_centerline_geometry.py --download-archive
.\.venv\Scripts\python.exe notebooks/diagnostic/road_geometry_join_analysis.py
.\.venv\Scripts\python.exe notebooks/diagnostic/hierarchical_feature_analysis.py
```

Do not run or inspect B4 during development. Generated raw geometry, model
binaries, score vectors, and expanding-rate matrices are ignored. Metrics,
configuration, code, hashes, and frozen environments are tracked.
