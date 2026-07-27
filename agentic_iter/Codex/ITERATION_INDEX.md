# Codex iteration index

Every Codex iteration has a canonical directory at
`experiments/iter_NNN/`, a runner at `src/training/run_iter_NNN.py`, and a
timestamped narrative in `experiments/engineering_journal_20260726.md` unless
the experiment is explicitly described as an evaluation correction or sweep.
Machine-readable `metrics.json` files are authoritative for numerical claims.

| Iteration | Change investigated | Outcome |
|---:|---|---|
| 009 | Leakage-safe expanding training histories | Rejected |
| 010 | Earliest leakage-safe burn-in year | Rejected |
| 011 | Fatal-positive weighting sweep | Rejected |
| 012 | Fixed, outcome-independent road universe | Accepted evaluation correction |
| 013 | 3x3 spatial history | Rejected |
| 014 | Corrected-universe fatal weighting | Rejected |
| 015 | Full road geometry/topology | Rejected |
| 016 | Histogram gradient boosting | Rejected |
| 017 | Direct fatal-window target | Rejected |
| 018 | Official AADT exposure | Rejected |
| 019 | Prior 30/90/365-day histories | Rejected |
| 020 | Nonlinear AADT LightGBM | Rejected |
| 021 | Road peer-group composition | Rejected |
| 022 | Official road class and speed | Rejected |
| 023 | Fatal-window LightGBM target | Rejected |
| 024 | Fixed spatial coordinates | Rejected |
| 025 | Fatal loss multiplier 10 | Rejected |
| 026 | More expressive LightGBM trees | Rejected |
| 027 | Two-stage severity model | Rejected |
| 028 | Geometry/topology bundle | Rejected |
| 029 | Historical ARAN measurements | Rejected |
| 030 | Historical high-crash-location inventory | Rejected |
| 031 | Centerline curvature | Rejected |
| 032 | Curvature-model fatal weighting | Rejected |
| 033 | Lane, median, and shoulder design | Rejected |
| 034 | CatBoost with ordered cell statistics | Rejected |
| 035 | Cell-by-calendar-month histories | Rejected |
| 036 | ARAN terrain measurements | Rejected; later provenance-disqualified |
| 037 | Pre-2020 roadway design bundle | Rejected |
| 038 | ARAN elevation range | Rejected |
| 039 | Urban/one-way/truck/surface context | Rejected |
| 040 | Recent training window | Rejected |
| 041 | Pre-2020 speed-limit geometry | Rejected |
| 042 | Seasonal and holiday features | Rejected |
| 043 | Fatal loss multiplier 2 | Rejected |
| 044 | 5x5 spatial history | Rejected |
| 045 | Length-weighted curvature | Rejected |
| 046 | Prior nonfatal histories | Rejected |
| 047 | Prior fatal histories | Rejected |
| 048 | Stronger tree regularization | Rejected |
| 049 | Fewer boosting rounds | Rejected |
| 050 | Fixed 40x positive weight | Rejected |
| 051 | Ordinal severity regression | Rejected |
| 052 | Lower ordinal fatal score | Rejected |
| 053 | XGBoost histogram learner | Rejected |
| 054 | 2017 horizontal-curve inventory | Rejected |
| 055 | Curve-only length and sharpness | Rejected |
| 056 | Historical vertical-curve inventory | Rejected |
| 057 | Historical intersection structure | Rejected |
| 058 | Pruned intersection features | Rejected |
| 059 | Traffic-research intersection exposure | Rejected |
| 060 | Town-route corridor pooling | Rejected |
| 061 | Signed-route corridor pooling | Rejected |
| 062 | Multi-scale crash-density surfaces | Rejected |
| 063 | Pruned broad density surfaces | Rejected |
| 064 | Fatal-aware LambdaRank | Rejected |
| 065 | Short LambdaRank screen | Rejected |
| 066 | Higher LambdaRank fatal gain | Rejected |
| 067 | Replace future 2024 AADT with historical 2016 AADT | Accepted provenance correction; model rejected |
| 068 | Lagged historical AADT panel | Rejected |
| 069 | Lagged AADT trajectory | Rejected |
| 070 | Archived March 2018 centerline | Accepted provenance correction; model rejected |
| 071 | Historical-road AADT trajectory | Rejected |
| 072 | Stride-5 Poisson severity count | Rejected |
| 073 | Fatal-only Poisson target | Rejected |
| 074 | Historical speed limits on corrected pipeline | Rejected |
| 075 | 2010 Census population density | Rejected |
| 076 | Prior crash-context fractions | Rejected |
| 077 | Direct fatal LightGBM target | Rejected |
| 078 | Conditional fatal-vs-injury target | Rejected |
| 079 | Larger LightGBM trees | Rejected |
| 080 | Gradient-based one-side sampling | Rejected |
| 081 | USGS 3DEP terrain | Rejected |
| 082 | USGS terrain plus Census density | Rejected standalone; final-policy component |
| 083 | Stride-5 Poisson severity-frequency | Rejected standalone; final-policy component |
| 084 | Poisson fatal weight 10 | Rejected |
| 085 | Poisson fatal weight 50 | Rejected |
| 086 | USGS GAP/LANDFIRE forest adjacency | Rejected; final run |

Totals: 78 documented agentic iterations; zero models passed all deployment
gates; three material evaluation/provenance corrections were retained (012,
067, and 070); all model promotions were rejected.

