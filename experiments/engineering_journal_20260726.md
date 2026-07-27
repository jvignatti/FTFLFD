# Engineering Journal — 2026-07-26

All times America/New_York. Existing history was treated as immutable.

| Time | Objective and reasoning | Implementation / files | Evidence and next decision |
|---|---|---|---|
| 23:48 | Establish safe branch and baseline | Created `codex/autonomous-rd-20260726`; preserved user's modified iter_001 CSV | Full pytest exposed credential-dependent scratch collection |
| 23:55 | Repair measurement layer before modeling | Added pytest config, constrained evaluator, moving-block CI, initial tests | Tests pass; exact search enforces all constraints |
| 00:10 | Verify historical champion | Added isolated baseline reproduction | Exact metrics reproduced; no feasible threshold; tracked model artifact is stale |
| 00:22 | Correct future-in-training rate leakage | Added expanding segment rates and iter_009 | Fatal recall improved to 0.636 but constraints failed; reject model |
| 00:34 | Reduce train/deploy history mismatch | iter_010 burn-in sweep | No cutoff feasible; reject |
| 00:47 | Obtain authoritative road geometry | Live ArcGIS query failed; added official static archive fallback | 78,195 polylines downloaded locally; no tracked raw data |
| 01:03 | Screen free structural features | Added nearest-road join and Gate 1/2 audit | High join quality; all nine attributes fail Gate 2; no training |
| 01:18 | Screen multi-granularity context | Added town feature diagnostic and leak-free implementation | Static signal vanished as-of-window; reject |
| 01:32 | Align loss with fatal priority | iter_011 severity-aware weight sweep | Recall increases only by over-flagging; no feasible cutoff; reject |
| 01:40 | Finalize evidence and handoff | Audit, report, model card, reproducibility, changelog | Recommend fixed prospective universe plus new exogenous signal |
| 01:55 | Remove outcome-selected validation units | Added official geometry-derived road grid and iter_012 | 20,282 fixed cells; >99% coverage; corrected precision 1.65% at budget; no feasible point |
| 02:12 | Test multi-scale sparse-risk context | Added 3x3 expanding neighborhood rates and iter_013 | Gate 2 passed, but fatal recall at precision floor fell 2.14 points; reject |
| 02:25 | Re-test fatal weighting under valid universe | iter_014 plus paired block bootstrap | Observed +0.97 points; CI includes zero and fatal floor still fails; reject |

## Autonomous continuation: iterations 015-038

All results below use the corrected 20,282-cell road-derived universe, the
2010-2019 training period, the 2020-2021 validation period, exact threshold
search, and the locked constraints: fatal recall >= 0.50, precision >= 0.05,
and flag rate <= 0.30. Every iteration has its own `metrics.json`, validation
scores, frozen environment, lineage, runtime, and explicit retain/reject result.

| Iteration | Controlled change | Fatal recall at precision/budget floor | Precision | Flag rate | Decision / next conclusion |
|---|---|---:|---:|---:|---|
| 015 | Fully covered road geometry/topology | 0.3041 | 0.05002 | 0.06161 | Reject; linear static geometry degraded ranking |
| 016 | Logistic to histogram gradient boosting | 0.3801 | 0.05004 | 0.06873 | Reject; nonlinear baseline did not generalize |
| 017 | Train directly on fatal windows | 0.4094 | 0.05017 | 0.06643 | Reject; rare-target objective insufficient |
| 018 | Official AADT exposure and coverage indicator | 0.4269 | 0.05002 | 0.06634 | Reject; observed gain not statistically supported |
| 019 | Strictly as-of 30/90/365-day counts | 0.4035 | 0.05015 | 0.06749 | Reject; recent history added no stable lift |
| 020 | AADT LightGBM interactions | 0.3977 | 0.05006 | 0.06833 | Reject |
| 021 | Full-grid functional-class peer features | 0.4035 | 0.05036 | 0.06264 | Reject |
| 022 | Road class/speed in AADT LightGBM | 0.3957 | 0.05012 | 0.06924 | Reject |
| 023 | Fatal-target LightGBM | 0.0994 | 0.05000 | 0.02126 | Reject; severe rare-class overfit |
| 024 | Fixed grid coordinates for spatial smoothing | 0.4250 | 0.05007 | 0.06982 | Reject, but retain hypothesis as stronger parent |
| 025 | Fatal loss multiplier 10 | 0.4230 | 0.05002 | 0.06985 | Reject |
| 026 | 127 leaves / smaller minimum leaves | 0.4035 | 0.05002 | 0.06862 | Reject; higher capacity overfit |
| 027 | Conditional two-stage fatal severity model | 0.0370 | 0.05218 | 0.00257 | Reject; severity relation unstable across time |
| 028 | Geometry/topology bundle in spatial model | 0.4133 | 0.05004 | 0.06980 | Reject |
| 029 | Official 2015 ARAN grade/crossfall/lane width | 0.4191 | 0.05000 | 0.06986 | Reject alone |
| 030 | Official 2012-2016 high-crash inventory | 0.4133 | 0.05001 | 0.06888 | Reject; trained only on post-availability rows |
| 031 | Centerline-derived horizontal curvature | 0.4542 | 0.05004 | 0.07046 | Reject constraints; strongest new physical feature |
| 032 | Fatal weighting on curvature model | 0.4444 | 0.05007 | 0.06924 | Reject |
| 033 | Explicitly pre-2020 lane/median/shoulder data | 0.4483 | 0.05006 | 0.06999 | Reject |
| 034 | CatBoost ordered road-cell statistics | 0.3918 | 0.05011 | 0.06669 | Reject; 596.7-second fit materially worse |
| 035 | Expanding cell-by-calendar-month histories | 0.4444 | 0.05004 | 0.07003 | Reject |
| 036 | Curvature plus official ARAN terrain | **0.4581** | 0.05001 | 0.07025 | Reject constraints; best standalone candidate to date |
| 037 | Add pre-2020 width design to iter_036 | 0.4503 | 0.05000 | 0.06962 | Reject |
| 038 | Add ARAN elevation level/range | 0.4386 | 0.05000 | 0.07028 | Reject |

### Policy and ensemble diagnostics

- Exact/quantile-assisted OR unions of two and three model rankings did not
  pass; best observed fatal recall was 0.4698 at precision 0.05001.
- AND/intersection gates peaked at 0.4678 fatal recall at precision 0.05004.
- Continuous percentile-rank blends did not reach 0.48 fatal recall.
- No model has been promoted: every candidate remains below the locked 0.50
  fatal-recall floor, despite all operating points staying far below the 0.30
  flag-rate ceiling.

### External evidence and data provenance

- FHWA Highway Safety Manual guidance motivated traffic exposure, road class,
  geometry, intersection, lane, median, and shoulder variables.
- VTrans 2015 ARAN measurements were downloaded from the official
  `AMP/ARAN_Roadway_Data` FeatureServer; raw GeoPackage remains ignored.
- VTrans 2012-2016 High Crash Location intersection/segment layers came from
  official `Master/General` layers 47 and 48.
- Road-width records came from official `Master/vtrans` layer 22 and were
  filtered to explicit `ProjectYear <= 2019` records.
- Horizontal curvature proxies are derived deterministically from the tracked
  VTrans centerline geometry. The 2017 VTrans statewide curve-inventory report
  supports curvature as a systemic safety-planning variable.

### Accountability checkpoint

The user's pre-existing modification to
`experiments/iter_001/feature_importance.csv` remains untouched and unstaged.
No Claude-side memory records or configuration were modified. Work continues
from iteration 036/031 evidence; no success claim is authorized yet.

## Autonomous continuation: iterations 039-053

These runs retain the corrected universe, temporal split, and locked operating
constraints above. Each directory contains the exact configuration, metrics,
validation scores, runtime/lineage metadata, environment snapshot, and the
retain/reject outcome. Changes were controlled against iteration 036 unless
the row explicitly identifies another parent.

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision / evidence |
|---|---|---:|---:|---:|---|
| 039 | Add urban, one-way, truck-route, and surface context | 0.4464 | 0.05005 | 0.06985 | Reject; context bundle degraded ranking |
| 040 | Restrict learner fit to 2015-2019 while retaining older rate history | 0.3840 | >=0.05 | <=0.30 | Reject; shorter regime lost too much sample support |
| 041 | Add certified speed limits dated no later than 2019 | 0.4542 | >=0.05 | <=0.30 | Reject; no improvement over parent |
| 042 | Add cyclic week/year and major-holiday calendar terms | 0.4581 | >=0.05 | <=0.30 | Reject; exact tie with iteration 036 |
| 043 | Moderate fatal-example weight of 2 | 0.4581 | >=0.05 | <=0.30 | Reject; exact tie with iteration 036 |
| 044 | Leakage-safe 5x5 neighborhood histories | 0.4522 | >=0.05 | <=0.30 | Reject; spatial history degraded ranking |
| 045 | Length-weighted robust centerline curvature | 0.4327 | >=0.05 | <=0.30 | Reject; proxy was less predictive |
| 046 | Add strictly prior 30/90/365-day nonfatal counts | 0.4561 | >=0.05 | <=0.30 | Reject; marginal degradation |
| 047 | Add strictly prior rolling fatal counts | 0.4561 | >=0.05 | <=0.30 | Reject; near-zero importance and no lift |
| 048 | Smaller LightGBM: 15 leaves, 1,000 minimum leaf rows | 0.4366 | >=0.05 | <=0.30 | Reject; underfit |
| 049 | Limit boosting to 100 rounds | 0.4133 | >=0.05 | <=0.30 | Reject; underfit |
| 050 | Fixed positive-class weight 40 instead of balanced weighting | 0.4288 | >=0.05 | <=0.30 | Reject |
| 051 | Ordinal severity regression, injury=1 and fatal=5 | 0.4133 | >=0.05 | <=0.30 | Reject; regression objective ranked fatalities poorly |
| 052 | Ordinal severity regression, injury=1 and fatal=2 | 0.4308 | >=0.05 | <=0.30 | Reject |
| 053 | XGBoost histogram benchmark on iteration-036 features | 0.4327 | >=0.05 | <=0.30 | Reject; LightGBM remains materially stronger |

### Decision checkpoint after iteration 053

- Iteration 036 remains the standalone champion at 0.4581 fatal recall,
  0.05001 precision, and 0.07025 flag rate.
- At exactly 0.50 fatal recall, its precision is only 0.04130 at a 0.09249
  flag rate; success therefore requires better ranking rather than threshold
  adjustment or use of the available flag-rate budget.
- Weighting, capacity, recent-event histories, neighborhood histories,
  alternate objectives, CatBoost, and XGBoost have not supplied that lift.
- The strongest evidence remains the curvature family. The next data-search
  decision is to locate the official VTrans statewide horizontal-curve GIS
  inventory described in its 2017 report and benchmark it as an independent,
  historically available physical signal.
- The user-owned `experiments/iter_001/feature_importance.csv` remains
  untouched and unstaged. No Claude-side memory or configuration was changed.

## Iteration 054: official 2017 horizontal-curve inventory

| Time | Objective and reasoning | Implementation / files | Evidence and next decision |
|---|---|---|---|
| 2026-07-27 | Replace centerline-derived curve proxies with an independently produced, pre-validation physical inventory | Located and downloaded official `Curves_ARNOLD_2017_09.gdb.zip`; added `pull_curve_inventory.py`, SHA-256 `ebb910e5a5113dd3170688f977a765bc2ca735c0b91bb4c467ec5248c643c5ed`; added leakage-invariant grid aggregates and `run_iter_054.py` | 558,540 source pieces; schema/lint passed. Fatal recall 0.4269 at precision 0.05001 and flag rate 0.06968. Reject: 3.12 points below iteration 036. The process wrapper timed out after metrics/artifacts were successfully written; model execution itself reports 85.32 seconds. |

Decision: retain the official inventory and reproducible provenance as research
evidence, but do not promote its features. Its many micro-segments and source
straight-line pieces add noisy granularity at the current 500 m grid scale.
Iteration 036 remains champion; a future controlled follow-up may gate the
inventory to substantive curves or aggregate length-weighted exposure, but it
must beat the frozen parent before retention.

## Autonomous continuation: iterations 055-058

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision / evidence |
|---|---|---:|---:|---:|---|
| 055 | Exclude straight micro-segments; curve-only degree, radius, length, and sharpness | 0.4211 | 0.05005 | 0.06901 | Reject; curve-only cleanup did not recover ranking |
| 056 | Add quality-controlled 2012-2013 vertical curves, grade change, K-value, and length | 0.4288 | 0.05000 | 0.07015 | Reject; historical vertical geometry degraded parent |
| 057 | Add March 2018 statewide intersection structure | 0.4308 | 0.05002 | 0.06991 | Reject; sparse interchange/control flags unused |
| 058 | Prune intersection bundle to node density and approach angles | 0.4405 | 0.05003 | 0.06954 | Reject; pruning recovered part of loss but remained 1.75 points below iteration 036 |

### Provenance and execution accountability

- `RoadwayInventoryData.gdb.zip` was downloaded from the official VTrans
  Roadway Safety Data Assessment directory. HTTP last-modified was 2018-05-08;
  archive SHA-256 is
  `dea4daf63b01007888bedff06056d796f54dd60e05a0fd64170baf2c5dc7971c`.
- `Intersections.zip` came from the same official directory, last-modified
  2018-05-08; archive SHA-256 is
  `d58510a30cb13c328d31a6546c80ea32cdf9b5c600485e6234378f3193fa08bc`.
- The first iteration-057 invocation stopped before training because the
  vertical-feature merge was nested under the new intersection branch. The
  orchestration was corrected and linted; because the failed attempt produced
  no model metrics, it is logged here but is not counted as an experiment.
- Iteration 036 remains the frozen champion at 0.4581 fatal recall. No model
  has met the 0.50 recall constraint, and none is promoted.

### Iteration 059

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision / evidence |
|---|---|---:|---:|---:|---|
| 059 | Add the May 2018 VTrans traffic-research intersection roster | 0.4269 | 0.05034 | 0.06945 | Reject; roster count was weak and master-schedule flag had zero importance |

The first iteration-059 invocation also stopped before model training because
the intersection merge was inadvertently nested beneath the new traffic-roster
condition. Independent merge blocks were restored and linted before the
successful recorded run. No metric or artifact from the failed invocation is
treated as experimental evidence. Iteration 036 remains champion.

## Autonomous continuation: iterations 060-063

FHWA network-screening guidance and the Highway Safety Manual motivate
Empirical Bayes pooling of site history with safety-performance estimates.
Network KDE literature further supports smoothing crash events along roadway
space, with bandwidth controlling hotspot scale. These sources motivated two
leakage-safe historical-risk families rather than additional static bundles.

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision / evidence |
|---|---|---:|---:|---:|---|
| 060 | Expanding severity rates along the dominant clipped-length town-route corridor | 0.4425 | 0.05008 | 0.07043 | Reject; meaningful features but below iteration 036 |
| 061 | Pool signed roads end-to-end while retaining town scope for local roads | 0.4444 | 0.05017 | 0.06996 | Reject; broader pooling remained below champion |
| 062 | Strictly prior fatal KDE at 1.5/3/6-cell bandwidths plus all-crash KDE | 0.4366 | 0.05001 | 0.07055 | Reject; narrow surfaces displaced useful ranking capacity |
| 063 | Retain only broad fatal and all-crash KDE surfaces | 0.4483 | 0.05002 | 0.07029 | Reject; recovered most loss but remained 0.97 points below champion |

Exact policy diagnostics also reject these families:

- iteration 036 OR 060: fatal recall 0.4659, precision 0.05001,
  flag rate 0.07001;
- iteration 036 OR/AND 061: no improvement beyond 0.4581;
- iteration 036 OR/AND 062 or 063: no improvement beyond 0.4581;
- percentile-rank blends did not reach the diagnostic 0.48 recall threshold.

Implementation validation: corridor assignment uses projected clipped road
length and covers all 20,282 cells; signed-route pooling uses `ETE_LR`, while
local roads remain `TWN_LR` scoped. KDE updates counts only for event dates
strictly earlier than each window start. Targeted leakage/coverage tests and
lint pass (`9 passed`). Iteration 036 remains champion; no statistical success
claim is authorized.

## Ranking-objective cycle: iterations 064-066

Problem: binary log-loss optimizes average classification rather than the
top-ranked statewide list governed by the flagging policy. A fatal-aware
LambdaRank objective was evaluated with deterministic three-way cell
partitions inside each prediction window because LightGBM enforces a maximum
of 10,000 rows per query (the fixed universe contains 20,282 cells).

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Runtime / decision |
|---|---|---:|---:|---:|---|
| 064 | 300-tree LambdaRank, fatal gain 5 | 0.4211 | 0.05012 | 0.06915 | 1,157.3 s total; reject. The tool wrapper was terminated after >15 minutes, but the underlying process survived and later wrote complete artifacts |
| 065 | 50-tree partitioned LambdaRank, fatal gain 5, truncation 1,500 | 0.3938 | 0.05007 | 0.06890 | 165.5 s total; reject |
| 066 | 100-tree partitioned LambdaRank, fatal gain 20, truncation 1,500 | 0.4230 | 0.05002 | 0.06878 | 256.0 s total; reject |

The initial unpartitioned iteration-064 invocation failed before fit at
LightGBM's 10,000-row query cap. Its partitioned retry appeared terminated at
the wrapper level, but a later artifact audit found that the underlying process
survived and completed: 0.4211 recall with a 1,157.3-second runtime. The higher
fatal-gain iteration 066 reached 0.4230 but remained below the then-reference
model. The ranking objective is both slower and less accurate under the locked
policy, so no longer run is justified. The earlier checkpoint describing 064
as metric-free is superseded by this audited correction.

## Exposure provenance correction: iterations 067-071

Audit finding: `vtrans_aadt_geometry.gpkg`, used beginning with iteration 018,
contains only `Year=2024` records. Therefore iteration 036's former 0.4581
result and every derivative using that snapshot are post-validation covariate
experiments, not eligible prospective models for the 2020-2021 evaluation.
They remain frozen as audit history but are disqualified from promotion.

The official VTrans archive published in May 2018 contains
`AADT_2016_Updated_JoinOID`, including annual `AADT1990` through `AADT2016`
fields, plus the March 2018 `rdsmall` centerline. The fixed 20,282-cell universe
is unchanged; only predictive covariates were replaced.

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision / evidence |
|---|---|---:|---:|---:|---|
| 067 | Replace 2024 AADT with static official 2016 AADT | 0.4250 | 0.05003 | 0.07049 | Eligible but reject; establishes provenance-corrected reference |
| 068 | One-year-lagged annual AADT, frozen at 2016 for 2017 onward | 0.4288 | 0.05005 | 0.07034 | Eligible leader at this point, still below gate |
| 069 | Add lagged three-year AADT mean, range, and log change | 0.4250 | 0.05003 | 0.07045 | Reject; trajectory adds noise |
| 070 | Replace current road attributes/curvature with March 2018 centerline | **0.4444** | 0.05003 | 0.07122 | New temporally eligible standalone leader; below gate |
| 071 | Combine historical centerline with AADT trajectory | 0.4425 | 0.05000 | 0.07078 | Reject; below iteration 070 |

Exact eligible-model policy diagnostics across iterations 067-070 peak at
0.4503 fatal recall for the OR of iterations 068 and 070 (precision 0.05013,
flag rate 0.07031). No eligible standalone model or policy reaches 0.50.

Untouched confirmation splits remain sealed: B1=2022, B2=2023, B3=2024-2025,
and B4=2026. They will not be opened for model selection; a development-set
pass must occur first. Future metrics include explicit AADT source, temporal
panel status, panel start year, road-feature source, and fixed-universe source.

## Autonomous continuation: iterations 072-075

The next cycle tested an HSM-motivated crash-frequency objective and an
independent, pre-validation rurality signal. FHWA's SPF guidance motivates
Poisson/negative-binomial frequency models, separate severity outcomes, AADT,
and roadway exposure. The Census feature source is the official 2015 TIGER
tract geometry joined to the official 2010 Census Gazetteer (POP10/ALAND), not
a current or validation-period estimate.

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision / evidence |
|---|---|---:|---:|---:|---|
| 072 | Non-overlapping stride-5 Poisson severity count; fatal weight 25 | 0.4172 | >=0.05 | <=0.30 | Reject standalone; useful score diversity |
| 073 | Non-overlapping fatal-only Poisson count | 0.4035 | >=0.05 | <=0.30 | Reject; also adds no useful union lift |
| 074 | Add historically certified speed features to eligible parent | 0.4172 | >=0.05 | <=0.30 | Reject |
| 075 | Add 2010 Census tract population, density, area, and rural flag | 0.4522 | 0.05005 | 0.07092 | New standalone leader but below 0.50 gate |

Iteration 075 used all 184 Vermont tracts (2010 population 625,741). The first
Census API route required a key and produced no artifact; the reproducible
downloader was switched to official no-key TIGER/Gazetteer files. Before model
fit, inspection caught and corrected an accidentally nested traffic-research
merge. Ruff and all 17 tests passed afterward, so no failed wiring attempt is
counted as an experiment.

Exact eligible score diagnostics show that iteration 070 OR 072 remains the
best development policy: fatal recall 0.4600, precision 0.05015, flag rate
0.07021. Pairing 075 with 070 reaches 0.4503 and pairing it with 072 reaches
0.4561; a three-model OR reaches only 0.4444 on the diagnostic grid. Thus the
Census hypothesis improves the standalone ranker but does not close the gate.
No confirmation split has been opened and no success claim is authorized.

Accountability: the user-owned `experiments/iter_001/feature_importance.csv`
remains untouched and unstaged. No Claude-side memory record or configuration
was modified.

## Autonomous continuation: diagnostics and iterations 076-080

Error analysis showed missed fatal windows have much less prior site history
and lower AADT than captured windows. Two policy diagnostics tested whether
the model had usable scores that were merely miscalibrated:

- separate thresholds below/above Census density cutoffs of 25, 50, 100, and
  250 persons/km2 peaked at 0.4600 fatal recall (iteration 072, cutoff 25), no
  better than the existing iteration 070 OR 072 policy;
- within-cycle, month, and year percentile normalization did not improve any
  of iterations 070, 072, or 075. Cycle/month normalization reduced recall.

These diagnostics reject subgroup thresholding and temporal score-scale drift
as explanations for the remaining gap. The limitation is missing ranking
signal, not the statewide numeric threshold.

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision / evidence |
|---|---|---:|---:|---:|---|
| 076 | Five strictly-prior segment crash-context fractions (night, impairment, head-on, single vehicle, vulnerable users) | 0.4464 | 0.05001 | 0.07136 | Reject; predictive splits but redundant, no union lift |
| 077 | Direct full-panel fatal-window binary classifier | 0.1053 | 0.05005 | 0.02150 | Reject; severe rare-target generalization failure and no rescue lift |
| 078 | Independent fatal-vs-injury conditional classifier | 0.0000 | 0.14286 | 0.00001 | Reject; conditional severity score does not transfer to the full universe or rescue the leader |
| 079 | Moderate capacity: 63 leaves and 250-row minimum leaves | 0.4230 | 0.05014 | 0.07066 | Reject; confirms geometry model overfits above 31 leaves |
| 080 | Gradient-based one-side sampling (GOSS) | 0.4347 | 0.05006 | 0.07025 | Reject; hard-gradient sampling did not improve rare-fatal ranking |

Iteration 076 added a dedicated leakage test: a crash exactly at prediction
time is excluded from every profile fraction. All 18 tests and Ruff pass.
Iterations 077 and 078 distinguish direct fatal-vs-all learning from the
previous Poisson fatal-count model and from the earlier multiplied two-stage
score; neither independent severity score adds value under exact OR/AND policy
diagnostics. Iteration 080 was motivated by Ke et al., *LightGBM: A Highly
Efficient Gradient Boosting Decision Tree* (NeurIPS 2017), which retains
large-gradient examples during split estimation, and by LightGBM's official
`goss` parameter documentation. Its empirical result rejects the hypothesis
for this task.

The eligible development leader remains iteration 075 standalone at 0.4522
fatal recall and iteration 070 OR 072 as policy leader at 0.4600 recall,
0.05015 precision, and 0.07021 flag rate. Confirmation splits B1-B4 remain
sealed. No success claim is authorized.

## USGS terrain cycle: iterations 081-085

Problem: missed fatal windows are disproportionately sparse-history, low-AADT
rural cells, and ARAN grade measurements do not provide complete statewide
terrain coverage. FHWA rural-road guidance identifies high speeds, steep
pavement drop-offs, and roadside geometry as contributors to severe rural
crashes. The Highway Safety Manual project-development worksheets also include
grade among rural two-lane crash modification factors. This motivated a
temporally stable topography signal rather than another current road snapshot.

Source and implementation:

- official USGS 3DEP 1-arc-second seamless DEM tiles from The National Map:
  `https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/`;
- 12 one-degree tiles cover the fixed road cells plus the northern sampling
  boundary; the generated manifest records URL, byte count, and SHA-256 for
  every tile;
- nine samples per fixed road cell produce mean elevation, within-cell relief,
  elevation standard deviation, and a geodesic local-grade proxy;
- all 20,282 road cells have complete features. Elevation spans 29.6-1,093.4 m,
  relief 0-553.0 m, and grade proxy 0-50.8%; raw rasters and generated features
  remain ignored while the downloader/extractor is tracked;
- Rasterio was added to reproducible dependencies. The initial extractor run
  downloaded the expected nine tiles, then disclosed that edge samples north
  of 45 degrees require three adjacent tiles. The deterministic tile list was
  corrected before any model fit; no partial extraction is experimental data.

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision / evidence |
|---|---|---:|---:|---:|---|
| 081 | Add USGS terrain to eligible iteration 070 | 0.4366 | 0.05017 | 0.07039 | Reject standalone and ensemble; terrain alone displaces stronger features |
| 082 | Add terrain to Census-density iteration 075 | **0.4542** | 0.05002 | 0.07119 | New eligible standalone leader, still below gate |
| 083 | Change enriched binary model to stride-5 Poisson severity, fatal weight 25 | 0.4425 | 0.05004 | 0.06887 | Reject standalone; retain as complementary score |
| 084 | Poisson fatal weight 25 -> 10 | 0.4094 | 0.05002 | 0.06973 | Reject |
| 085 | Poisson fatal weight 25 -> 50 | 0.4269 | 0.05012 | 0.06736 | Reject |

Exact policy evidence materially improves: iteration 082 OR 083 reaches fatal
recall **0.4717** (242/513 fatal windows), precision 0.05009, and flag rate
0.07040. This exceeds the prior 070 OR 072 leader by six fatal windows. A
2,000x2,000 rank-grid confirmation reproduces 0.4717 (precision 0.05004,
flag rate 0.07047), showing the result is not an artifact of the earlier
500-bin diagnostic. Poisson weights 10 and 50, their pairwise unions, and
three-model unions do not improve it.

The target remains unmet: success requires at least 257/513 fatal windows and
the leader captures 242. Confirmation splits B1-B4 remain sealed. No success
claim is authorized. The user-owned iteration-001 feature-importance file and
Claude-side memory/configuration remain untouched.

## Final user-requested run: iteration 086

The user requested that the next model be the last training run and asked for
an evaluation handoff. The planned NLCD 2016 canopy source was provenance
audited before use. Current USDA/MRLC services reprocess historical years in
post-validation product generations, while the original 2019 national archive
was temporarily unavailable during USDA's announced infrastructure upgrade.
Neither source was allowed into the eligible benchmark.

The provenance-safe fallback is USGS GAP/LANDFIRE National Terrestrial
Ecosystems 2011, hosted as unchanged public COGs through Microsoft Planetary
Computer. Four tiles intersect Vermont; the tracked extractor records original
asset URLs, item timestamps, byte counts, SHA-256 hashes, the full forest-code
mapping, and 25 sampling points per fixed road cell. Forest/woodland/swamp and
related treed classes produce three features: forest fraction, center forest
indicator, and edge heterogeneity. Coverage is 20,282/20,282 cells; mean forest
fraction is 0.696. The first download attempt received HTTP 409 because the
mirror requires short-lived signed URLs. Signing support was added before
extraction; no partial artifact or model was produced by that attempt.

| Iteration | Controlled change | Fatal recall | Precision | Flag rate | Decision |
|---|---|---:|---:|---:|---|
| 086 | Add pre-validation USGS GAP 2011 forest adjacency to iteration 082 | 0.4542 | 0.05001 | 0.07020 | Reject; ties parent recall and adds no policy lift |

High-resolution 2,000-bin comparisons confirm:

- iteration 082 OR 083: recall 0.4717, precision 0.05004, flag 0.07047;
- iteration 082 OR 086: recall 0.4620, precision 0.05003, flag 0.07053;
- iteration 083 OR 086: recall 0.4620, precision 0.05002, flag 0.07023.

No further model was trained. The final eligible development leader remains
iteration 082 OR 083 at 242/513 fatal windows, 15 short of the 257 required
for 0.50 recall. It satisfies precision and flag-rate limits but fails the
primary recall gate, so it is not an approved successful model. Confirmation
splits remain sealed because the development gate was not met.
