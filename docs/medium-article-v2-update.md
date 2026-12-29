# Medium article v2 — update sections (draft, do not publish)

**Draft — do not publish until Pranshul approves the exact text.**
This file contains updated/new sections to merge into `medium-article.md`
for the v2 release. The original draft is unchanged.

GitHub: `https://github.com/pranshulp/asset-intelligence-predictive-maintenance`

---

## Suggested new opening paragraph (replaces/extends the intro)

When I first published this project, it was a single logistic-regression
model that turned motor sensor windows into evidence-backed maintenance
tickets. That was the right starting point, but it left the questions a
senior reviewer would ask unanswered. Why this model and not another? Why
this threshold? Do the probabilities mean what they say? What happens when
the fleet drifts, a sensor misbehaves, or the service has to run somewhere
real? Version 2 is my answer to those questions — still synthetic data,
still Python standard library only, but with the ML rigour and deployment
engineering around the model that a production system would need.

## New section: Comparing models honestly

Instead of defending one model, I implemented three candidates from scratch
in the standard library — logistic regression, bagged decision trees
(random-forest style) and gradient-boosted decision stumps — and compared
them on grouped 5-fold out-of-fold predictions. Grouped by motor matters:
windows from the same motor are near-duplicates, so a random window split
would leak and flatter every model.

On out-of-fold predictions the bagged trees actually rank best (ROC AUC
0.9885, Brier 0.0248), ahead of gradient-boosted stumps (0.9852) and
logistic regression (0.9757). But ranking is not the decision. I selected by
expected cost at each model's cost-tuned threshold, and there logistic
regression wins narrowly: EUR 97,850 vs EUR 98,800 and EUR 99,750 — about
one false alarm. I kept the stated rule, selected logistic regression, and
documented the small margin in the model card rather than quietly picking
the model with the prettiest AUC. With more data, that choice should be
revisited, and the pipeline makes revisiting it a one-command job.

## New section: The threshold is an economics decision

A default 0.50 threshold is a coin flip dressed as a policy. I made the
economics explicit instead: a planned or unnecessary inspection costs an
illustrative EUR 950, a missed failure EUR 20,000 in unplanned downtime and
repair. Tuning the threshold to minimise expected cost on out-of-fold
predictions gives 0.17, not 0.50. On the held-out split that moves recall
from 0.70 to 0.95 — ten fewer missed failures — at the price of more
inspections. The chosen threshold is stable across missed-failure costs
from EUR 6,400 to EUR 50,000, because recall is already maxed out there.
The numbers are assumptions, and the repository says so; the point is that
the assumption is visible and replaceable, not buried in a default.

## New section: Probabilities that mean what they say

Class weighting helps recall but distorts probabilities, and a risk score
that says 80 should fail about 80% of the time if a technician is going to
trust it. So the serving model is Platt-calibrated on out-of-fold
predictions — never on the test split — and checked with reliability bins,
expected calibration error and Brier score. On held-out data: ECE 0.035,
mean predicted probability 0.1223 against an observed failure rate of
0.1235. Close, on synthetic data. On a real fleet I would recalibrate
against actual maintenance outcomes, and the monitoring to notice when
calibration decays is part of the repo.

## New section: Watching for drift and bad data

Models rarely fail loudly; the world changes quietly. Version 2 monitors
every feature (and the predicted probability itself) with population
stability index and a two-sample Kolmogorov-Smirnov test against the
training distribution, with stable/moderate/significant alert levels. A
simulated hotter, higher-vibration live fleet alerts significant, as it
should. More interesting: even the unshifted held-out motors trigger a
significant PSI on mean temperature, because different motors have
different baselines and PSI is sensitive with small fleets. That is exactly
why the alert says "investigate" and not "auto-retrain".

Data quality gets the same treatment at scoring time: missing or
non-finite values, out-of-range readings and duplicate timestamps reject
the window with a structured report; sampling gaps and stale windows warn
instead of silently scoring old data. One poison event in the streaming
demo lands in a dead-letter topic with its error attached, while the rest
of the fleet keeps scoring.

## New section: From demo to deployable service

The serving layer grew up too. The API now has liveness and readiness
probes, Prometheus metrics, structured JSON logs with request IDs,
optional API-key auth, batch scoring alongside online scoring, and JSON
errors with proper status codes. There is a Kafka-style local streaming
simulator — topics, key-based partitioning, offsets, consumer groups,
dead-letter handling — clearly labelled as a simulator, with the
environment variables documented for wiring a real broker behind the same
interfaces. Docker and Docker Compose run it locally (with an optional
Prometheus profile), Kubernetes manifests cover probes, resource limits,
security context and autoscaling, and GitHub Actions runs the tests,
training, smoke test and a container build on every push. A generated
model card and registry file trace the deployed artifact back to its
experiment: data, split, threshold, cost matrix, calibration, metrics.

## Updated limitations paragraph

None of this changes the core honesty statement: the data is synthetic, the
degradation pattern is cleaner than any real bearing, and no metric here is
field performance. What version 2 demonstrates is the engineering around
the model — comparison, calibration, threshold economics, monitoring,
deployment — that would carry over when the synthetic generator is replaced
by labelled failure history from a real fleet. That replacement, plus
CMMS integration and the technician-feedback loop, is the production path,
and it needs site-specific validation and safety review before anyone
trusts a score with real downtime money.

## Suggested closing line

A model score by itself is still not very useful. A calibrated,
cost-aware, monitored score — with evidence, an approval gate, and a
deployment story — is the beginning of a system an operations team can
actually use.
