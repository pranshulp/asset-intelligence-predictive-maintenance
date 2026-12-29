# I Built a Predictive Maintenance Demo That Creates Evidence-Backed Tickets

**Draft — do not publish until the GitHub link is added and Pranshul approves the exact text.**

GitHub: `https://github.com/pranshulp/asset-intelligence-predictive-maintenance`

I have spent the last few years building analytics software for operational
systems. One thing I keep coming back to is that a model score by itself is
not very useful to the person who has to act on it.

If a dashboard simply turns red, the next questions are obvious. Which asset
is at risk? What changed? How urgent is it? What will the repair cost? And
who needs to approve the work?

So I built a small asset-intelligence project that tries to answer those
questions end to end.

## The problem I wanted to model

Conveyor and warehouse motors are a useful example because the physical story
is easy to understand. When a bearing starts to degrade, vibration rises.
Temperature and current often drift with it. The challenge is to spot that
pattern early enough to plan maintenance instead of reacting to unplanned
downtime.

The same pattern applies beyond warehouses: transport assets, energy
equipment and public-sector infrastructure all produce sensor data, and all
of them need a safe path from an alert to a maintenance decision.

## What I built

The project generates a reproducible synthetic fleet of motors. I want to be
clear about that choice: this is not field data, and I am not claiming
real-world equipment performance. I used generated data so anyone can run
the project, inspect the assumptions and reproduce the results.

For each motor, the system takes 30-minute sensor windows and calculates
features such as:

- mean, spread and maximum vibration;
- vibration, temperature and current slopes;
- mean temperature and current;
- a vibration-to-temperature ratio.

Those features go into a logistic-regression model that estimates the
probability of failure in the next 45 minutes.

I implemented the model with the Python standard library. That was a
deliberate choice for this demo. It keeps the project dependency-free and
makes the training maths easy to inspect. In production, the same feature
contract could be handed to a standard ML platform.

## The part I cared about most: evaluation without leakage

It is very easy to make a time-series model look better than it is. If windows
from the same motor appear in both training and test data, the model can
learn that motor instead of learning the failure pattern.

So I split the data by motor. No motor appears in both the training and test
sets.

On the synthetic held-out split, the model reached:

- accuracy: 0.9321;
- precision: 0.6667;
- recall: 0.9000;
- F1: 0.7660;
- ROC AUC: 0.9732.

The confusion matrix was 36 true positives, 18 false positives, 266 true
negatives and 4 false negatives.

I like reporting precision and recall together here. Missing a failure is
expensive, but false alarms also create work. A maintenance team will stop
trusting a system that cries wolf too often.

Again, these numbers describe my generated test split. They show that the
pipeline works and that the evaluation is honest. They do not prove how the
model would perform on a real fleet.

## From a score to a ticket

When risk is low, the system keeps monitoring. When risk crosses the ticket
threshold, it creates a maintenance ticket containing:

- the asset identifier;
- severity and risk score;
- the latest measured sensor values;
- the top model signals;
- a suggested action;
- an illustrative cost estimate;
- the approval status.

Low-cost work can be auto-approved in the demo. Expensive work requires
human approval. That approval gate matters to me because enterprise AI should
not silently turn a probability into a costly operational decision.

The project also includes a CLI, an HTTP API, a static HTML dashboard, a
Dockerfile and unit tests.

## What I would do next in production

The production version would look different in important ways:

1. Replace synthetic data with labelled maintenance and failure history.
2. Ingest sensor streams through Kafka or a cloud pub/sub service.
3. Version datasets, features and models.
4. Serve scoring on Kubernetes with shadow or canary releases.
5. Monitor drift, calibration, alert precision and technician outcomes.
6. Integrate tickets with the maintenance system and close the feedback loop.

That roadmap is part of the point. A pilot should be small enough to build,
but honest enough to show what scaling would really require.

## What I learned

The model was not the hardest part. The harder design questions were about
trust: how to evaluate without leakage, how to show evidence instead of only
a score, and where a human should stay in the loop.

That is the direction I want to keep building in: applied AI for operational
systems, where the output is not just a prediction, but a decision someone
can inspect and act on.

Code: `https://github.com/pranshulp/asset-intelligence-predictive-maintenance`
