---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:09:00Z
title: "ML System Design, Part 9: Scaling, Monitoring and Keeping the Model Current"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - monitoring
  - production-ml
description: "What happens after launch: scaling the serving system and the training, what to log and monitor, the three kinds of distribution shift and how to detect them, the quiet ways ML systems fail, how often to retrain, and where bias, freshness, diversity and privacy come in."
track: ML System Design
series_id: mlsd-formula
series_order: 9
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*How a launched model keeps working as traffic grows and the world changes, and how to notice when it stops.*

---

Three months after launch, the homepage recommender is serving every user. Dashboards are green: latency is inside budget, error rates are flat, no alarm has fired. Yet watch time per user has slipped a little each week. Nobody can say when it started, because nothing broke. The model is doing exactly what it was trained to do, on a world that no longer matches its training data.

This is the normal way ML systems degrade. Ordinary software fails loudly, with a crash or a timeout. Models usually fail quietly, by becoming slowly less right. Step 9 is the plan for both kinds of failure: scaling so the system survives growth, monitoring so you notice decay, and continual training so the model keeps up.

This post covers each in turn for the video recommender, then the cross-cutting concerns an interviewer may raise near the end: bias, freshness, diversity and privacy.

## The idea in one picture

```mermaid
flowchart LR
  S["Serve"] --> L["Log features,<br/>predictions, outcomes"]
  L --> M["Monitor<br/>system and ML metrics"]
  M --> D{"Drift or<br/>decay?"}
  D -->|"no"| S
  D -->|"yes"| R["Retrain<br/>fine-tune or from scratch"]
  R --> V["Validate offline,<br/>then test online"]
  V --> S
```

*The production loop. Logging feeds monitoring, monitoring decides when to retrain, and every retrained model goes back through the offline and online checks from Parts 6 and 8. Many teams also retrain on a fixed schedule, so the loop turns even when no alarm fires.*

## Scaling the software and the learning

Growth hits two different systems, and they scale differently.

The serving system scales like any distributed service. A load balancer spreads requests across many stateless replicas of the recommendation service, and you add replicas as traffic grows. The stateful parts are harder. The feature store and the ANN index are too large or too hot for one machine, so they are sharded (split across machines, for example by user ID for user features, or by video ID range for the index) and replicated (copied, so a failed machine or a hot shard doesn't take the service down). Caching absorbs repeated reads, as covered in [Part 7](/posts/ml-system-design/mlsd-7-serving). The trade-off with sharding is fan-out: a query that touches every index shard is only as fast as the slowest shard, which is why tail latency grows with shard count.

Training scales differently. When the data or the model outgrows one GPU, you distribute it.

```mermaid
flowchart TB
  subgraph DP["Data parallel"]
    direction LR
    B1["Batch slice 1"] --> W1["Full model copy"]
    B2["Batch slice 2"] --> W2["Full model copy"]
    W1 --> AR["Average gradients"]
    W2 --> AR
  end
  subgraph MP["Model parallel"]
    direction LR
    X["Whole batch"] --> L1["Layers or tables<br/>on GPU 1"] --> L2["Layers or tables<br/>on GPU 2"]
  end
```

*Data parallelism copies the model and splits the data; model parallelism splits the model itself. Recommenders often need both, because their embedding tables for 100 million videos and users can be too big for one device while the dense layers are small.*

In data parallelism each worker trains a full copy of the model on a different slice of the batch, and gradients are averaged. In synchronous SGD every worker waits for the others before each update, which keeps the copies identical but runs at the pace of the slowest worker. In asynchronous SGD workers update a shared set of parameters whenever they finish, which is faster but means some updates are computed on stale weights and convergence gets noisier. Model parallelism splits the model across devices, by layers or by sharding the large embedding tables, and is needed when the model doesn't fit at all. The site's post on [distributed training](/posts/mlops/hidden-engine-of-ai) covers DDP, ZeRO and FSDP in more depth, and the [Ray field guide](/posts/mlops/ray-field-guide-core-to-production) shows one way to run it on a cluster.

The data pipeline has to scale too. Logging billions of impressions a day, joining them with point-in-time features and producing training sets is often a bigger job than the training itself. Partitioning the training data (by date, so each day's retrain reads only new partitions) keeps it manageable.

## What to log and what to watch

You can only monitor what you log. For each request, log the features the model actually saw at serving time, the scores and the final list, the model version, and later the outcome (watched half or not). Logging serving-time features matters more than it seems: it is the only reliable way to detect training-serving skew (below), and it lets the next training set use exactly the features the model will see, instead of recomputing them offline.

Monitoring then splits into two layers.

System metrics are the ones any service has: request rate, latency at p50 and p99, error and timeout rates, CPU, GPU and memory use, cache hit rate, and the freshness of each pipeline (when did the feature store last update?). These catch loud failures.

ML metrics catch quiet ones, and they come at three delays. Outcome metrics such as half-watch rate, watch time and "not interested" rate are the truth, but they arrive minutes to days late and move for many reasons besides the model. Prediction metrics, such as the distribution of scores and the share of recommendations going to new or niche videos, are available immediately. Feature metrics, such as the distribution of each input, missing-value rates and out-of-range values, are also immediate and often show the cause before the outcome metrics show the effect.

A dashboard that puts offline evaluation results next to online metrics for each model version helps answer the first question after any drop: did the model change, or did the world?

## Distribution shift and how to detect it

Distribution shift is the umbrella term for the world moving away from the training data. Writing the model as learning $P(y \mid x)$ from data drawn from $P(x, y)$, there are three kinds.

| Shift | What changes | Homepage example | How you tend to notice |
|---|---|---|---|
| Covariate shift | Inputs $P(x)$, with the input-label relationship fixed | A new market launches and many users have no history | Feature distributions move |
| Label shift | Outcome rates $P(y)$ | A holiday raises the overall half-watch rate | Positive rate and score averages move |
| Concept shift | The relationship $P(y \mid x)$ itself | A format falls out of fashion, so the same features now predict fewer watches | Calibration and accuracy decay while inputs look normal |

*Concept shift is the hardest to catch, because nothing in the inputs looks unusual. It shows up only once outcomes arrive and the model's calibration drifts.*

Detection compares a recent window against a reference window, usually the training data or last month. For individual features, simple statistics go a long way: changes in mean, variance and missing rate, and two-sample tests such as Kolmogorov-Smirnov. Many teams use the population stability index (PSI) as a single drift score per feature:

$$
\text{PSI} = \sum_{i} (a_i - e_i) \ln \frac{a_i}{e_i}
$$

where $e_i$ and $a_i$ are the fractions of the reference and current data in bucket $i$. In words: bucket the feature, and add up how much each bucket's share has moved, weighting large relative moves more. A common rule of thumb treats values above about 0.2 as worth investigating, but thresholds should be tuned per feature.

The honest limit is volume. With hundreds of features and 100 million users, some test will flag drift every hour, and most of it doesn't matter. Prioritise by feature importance, alert on predictions and outcomes, and use feature drift mainly to explain an alert, not to raise one. Correction, once drift is real, is usually retraining on recent data; reweighting old examples toward the new distribution is a lighter fix.

## How ML systems fail quietly

Software failures still happen and still need on-call: a dependency goes down, a bad deploy, a hardware fault. The ML-specific failures are the ones to name in an interview.

Training-serving skew is when the model sees different inputs in production than in training. The typical cause is two code paths computing the same feature, one in the batch pipeline and one in the online service, with a small difference such as a time zone or a default value. The model's offline metrics look fine and its online behaviour is slightly wrong. Logging serving-time features and computing training features from those logs is the main defence.

Feedback loops are built into recommenders. The model chooses what users see, users can only watch what they see, and those watches become the next training set. Popular videos get more exposure, earn more watches, and get recommended more. Over time the system narrows, and the logs can no longer show whether anything else would have done better. Reserving a small share of traffic for exploration (randomised or bandit-chosen recommendations) keeps some unbiased data flowing, at a small cost in short-term engagement.

Junk and edge-case input is the third. A client bug sends empty histories, a bot watches thousands of videos an hour, a video has no title. The model will score all of these confidently. Input validation (schema checks, range checks, bot filters) in front of the model is cheaper than making the model handle every case.

```mermaid
flowchart TB
  M["Model chooses<br/>what users see"] --> W["Users watch<br/>only what they see"]
  W --> T["Watches become<br/>training labels"]
  T --> M
  E["Exploration slice<br/>a few percent"] -.-> W
```

*The feedback loop that makes recommenders narrow over time. A small exploration slice is the cheapest way to keep learning about videos the model wouldn't have chosen.*

Alarms tie this together. Alert on pipeline failures (a training job didn't run, a feature table didn't refresh), deployment failures, guardrail breaches and sustained drops in ML metrics. Each alert should have an owner and a first action, often "roll back to the previous model version," which [Part 8](/posts/ml-system-design/mlsd-8-online-testing) set up as a configuration change.

## Keeping the model current

Continual training is the answer to drift you can't prevent. Two choices define it.

The first is from scratch versus fine-tuning. Fine-tuning yesterday's model on today's data is cheap and adapts fast, which suits a catalogue that turns over daily. The risk is that small errors accumulate, and that a changed feature or architecture can't be fine-tuned in. A common pattern is frequent fine-tuning with a periodic full retrain from scratch.

The second is cadence. Monthly is too slow for a video homepage where trends last days. Daily fine-tuning of the ranker is a reasonable default here, with the embedding tables for new videos updated more often, since a video that can't be recommended for its first day loses most of its audience. Faster isn't free: every retrain needs validation and a rollout, and a cadence faster than your evaluation can keep up with ships unvalidated models. Measuring how quickly offline accuracy decays as the model ages, by evaluating last month's model on each subsequent week, gives an evidence-based cadence. Automating the whole loop (train, validate against the current model, canary, promote) is what makes a daily cadence safe.

Labels for this problem arrive on their own, but for tasks like policy or quality classification they don't. There, active learning picks the examples the model is least sure about for human labelling, so each label teaches more, and human-in-the-loop review handles cases the model shouldn't decide alone. The [harmful content case study](/posts/ml-system-design/mlsd-case-harmful-content) leans on both.

Four other concerns tend to come up near the end of the interview, and each deserves a sentence.

- Bias: training data reflects past exposure, and human labels reflect their labellers. Measure metrics by user group and creator group, not only in aggregate.
- Freshness: new videos have no engagement history, so they need a boost, content-based features or an exploration budget to be seen at all.
- Diversity: a page of twenty near-identical videos can score well per item and badly as a page. Re-ranking enforces variety across channels and topics.
- Privacy and security: minimise and anonymise logged data, honour deletion requests in training sets, and watch for manipulation such as fake views aimed at gaming the ranker.

## In an interview

*"Watch time is slowly declining and nothing alarmed. What do you check?"* Model age and retrain logs first, then prediction and feature drift by importance, then outcome metrics by slice, especially new users and new videos.

*"How often would you retrain?"* Measure how fast accuracy decays with model age; for this homepage, daily fine-tuning with a periodic full retrain.

*"How do you detect training-serving skew?"* Log serving-time features, recompute the same features offline for the same requests, and compare. Any systematic difference is a bug.

## What I'd remember

**ML systems fail quietly.** Monitor predictions, features and outcomes, not only latency and errors.

**Log what the model saw at serving time.** It catches skew and gives the next training set the right inputs.

**Concept shift hides behind normal-looking inputs.** Only outcomes and calibration reveal it, so watch them by slice.

**Recommenders train on their own output.** Keep a small exploration slice so the data can still show what the model is missing.

**Set retraining cadence from measured decay.** Daily fine-tuning with periodic full retrains is a sensible default for a fast-moving catalogue.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
