# Model Card: FTFLFD Final Agentic Candidate (Research Only)

## Status

Not approved for deployment. No operating threshold satisfies fatal recall
>=0.50, precision >=0.05, and flag rate <=0.30 simultaneously.

## Intended use

Research decision support for prioritizing Vermont road locations for proactive
safety review. It must not be used for automated enforcement or individual
risk decisions.

## Inputs and output

The final development policy is the logical OR of two eligible rankings:
iteration 082, a LightGBM classifier using historical crash, road, AADT, ARAN,
Census, and terrain context; and iteration 083, a stride-5 Poisson
severity-frequency model. Predictions cover a fixed 20,282-cell universe
derived from official VTrans road geometry. The source data does not distinguish
serious from minor injury.

## Performance

On the 2020-2021 development interval, the policy reaches fatal recall 0.4717
(242/513), precision 0.05004, and flag rate 0.07047. It passes precision and
operational budget but misses the 0.50 recall floor by 15 fatal windows. These
are development results, not untouched confirmation results.

## Known invalidities and limitations

The legacy pipeline used future-in-training aggregates and selected validation
units from future crash locations. Iteration 012 corrected both issues. Later
provenance review also disqualified models using a 2024 AADT snapshot for
2020-2021 predictions. The final eligible pipeline uses historical or stable
physical covariates, but remains research-only because fatal recall fails.
Confirmation periods B1-B4 remain sealed.

## Ethical and operational limitations

Predictions reflect reporting practices and historical infrastructure. Low
scores do not imply safety. Human review, geographic equity analysis, and a
transparent resource-allocation policy are mandatory before any field use.
