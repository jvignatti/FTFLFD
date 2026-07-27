# Model Card: FTFLFD Logistic Baseline (Research Only)

## Status

Not approved for deployment. No operating threshold satisfies fatal recall
≥0.50, precision ≥0.05, and flag rate ≤0.30 simultaneously.

## Intended use

Research decision support for prioritizing Vermont road locations for proactive
safety review. It must not be used as an automated enforcement or individual
risk system.

## Inputs and output

Eight historical segment/calendar features produce a binary FSI risk score for
a 30-day horizon. The source data does not distinguish serious from minor
injury.

## Performance

Reproduced validation fatal recall is 0.508 (95% dependence-aware CI
0.452–0.566), precision 0.0521, and flag rate 0.3172 at threshold 0.5. At the
30% operational budget, fatal recall is 0.482.

## Known invalidities

Training aggregate features use future-in-training information in the legacy
pipeline, and validation prediction units are selected from future crash
locations. Use `iter_009` only as evidence about the feature correction, not as
a deployable replacement.

## Ethical and operational limitations

Predictions reflect reporting practices and historical infrastructure. Low
scores do not imply safety. Human review, geographic equity analysis, and
transparent resource-allocation policy are mandatory before any field use.

