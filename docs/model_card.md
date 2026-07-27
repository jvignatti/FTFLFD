# Model Card: FTFLFD Corrected Logistic Reference (Research Only)

## Status

Not approved for deployment. No operating threshold satisfies fatal recall
>=0.50, precision >=0.05, and flag rate <=0.30 simultaneously.

## Intended use

Research decision support for prioritizing Vermont road locations for proactive
safety review. It must not be used for automated enforcement or individual
risk decisions.

## Inputs and output

Eight as-of historical road-cell and calendar features produce a binary risk
score for a 30-day horizon. Predictions cover a fixed 20,282-cell universe
derived from official VTrans road geometry. The source data does not distinguish
serious from minor injury.

## Performance

At the 30% operational budget, fatal recall is 0.7914 (95% moving-block CI
0.7326-0.8505), but precision is only 0.0165. At the 5% precision floor, fatal
recall is 0.3977 and flag rate is 0.0680. Exact threshold search found no point
satisfying every locked constraint.

## Known invalidities and limitations

The legacy pipeline uses future-in-training aggregates and selects validation
units from future crash locations. Iteration 012 corrects both issues using
expanding histories and a fixed official-road universe. The corrected model is
still research-only because it fails the precision/fatal-recall combination.
One of 124 validation fatal crashes lacks a usable road-grid coordinate.

## Ethical and operational limitations

Predictions reflect reporting practices and historical infrastructure. Low
scores do not imply safety. Human review, geographic equity analysis, and a
transparent resource-allocation policy are mandatory before any field use.
