---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:02:00Z
title: "ML System Design, Part 2: Offline and Online Metrics"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - evaluation-metrics
description: "How to decide whether an ML system is good before and after launch: classification and ranking metrics with a worked nDCG example, normalized cross entropy, latency as a metric, the online metrics that matter, why offline and online results disagree, and how to pick one north star with guardrails."
track: ML System Design
series_id: mlsd-formula
series_order: 2
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*Step two of the formula: choose offline metrics that match each stage of the system, online metrics that match the business goal, and know why the two will sometimes disagree.*

---

A new ranking model for the homepage improves offline nDCG by a clear margin on last week's logs. The team ships it to 5% of users. After two weeks, watch time per user is flat, and the rate of "not interested" taps is slightly up. Nobody made an arithmetic mistake. The offline metric measured something real, just not the thing the business cared about, on data the old system had chosen.

Metrics are where the objective from [Part 1](/posts/ml-system-design/mlsd-1-problem-framing) becomes testable. You need two kinds. Offline metrics are computed on held-out logged data before launch; they are cheap, fast and repeatable, and they decide which model is worth testing. Online metrics are measured on real users in an experiment; they are slow and expensive, and they decide what ships. This post covers both for the running homepage recommender (about 100M videos, about 100M daily users, a funnel of roughly 1,000 candidates, 100 ranked and 20 shown), and spends time on the gap between them, which is where interviews tend to go.

## The idea in one picture

```mermaid
flowchart TB
  subgraph OFF["Offline: on logged data, before launch"]
    direction LR
    R["Retrieval<br/>recall@k"] --> K["Ranking<br/>nDCG, mAP, log loss"] --> S["System<br/>latency, cost"]
  end
  subgraph ON["Online: on live users, in an A/B test"]
    direction LR
    N["North star<br/>watch time per user"] --- G["Guardrails<br/>not interested, latency,<br/>retention"]
  end
  OFF -->|"picks which model to test"| ON
  ON -.->|"disagreement teaches<br/>you to fix offline"| OFF
```

*Offline metrics choose candidates for testing; online metrics choose what ships. When they disagree, the fix usually belongs on the offline side.*

## Classification metrics, and why imbalance changes the choice

Our ranker is trained as binary classification: will this impression become a half-watch? So the classification toolkit applies, with one complication. Positives are rare. As an illustrative figure, say 5% of homepage impressions lead to a half-watch.

Precision is the share of predicted positives that are real. Recall is the share of real positives the model catches. F1 is their harmonic mean, useful when you need one number and care about both. All three need a threshold, and a ranker doesn't really have one: it sorts. That makes threshold-free metrics more natural here.

ROC-AUC is the probability that a random positive is scored above a random negative. It is threshold-free and easy to explain, but with heavy imbalance it can look excellent while the top of the list is poor, because it gives equal credit for correctly ordering the huge pile of easy negatives at the bottom. PR-AUC, the area under the precision-recall curve, focuses on how well positives are found among the top-scored items, so it reacts to imbalance the way you want. For rare-positive problems, I would report PR-AUC beside ROC-AUC, and trust PR-AUC more.

Log loss (cross entropy) scores the predicted probabilities themselves. It punishes confident wrong answers heavily, and unlike AUC it cares about calibration: whether a predicted 0.2 really means a 20% half-watch rate. Calibration matters whenever scores feed something downstream, such as a re-ranker that combines several model outputs, or an ads auction that multiplies probability by bid.

Ads teams often normalise log loss so it is comparable across datasets with different base rates. He et al. (2014), "Practical Lessons from Predicting Clicks on Ads at Facebook", call this normalized entropy:

$$
\mathrm{NE} = \frac{-\frac{1}{N}\sum_{i=1}^{N}\big(y_i \log p_i + (1-y_i)\log(1-p_i)\big)}{-\big(\bar{p}\log\bar{p} + (1-\bar{p})\log(1-\bar{p})\big)}
$$

In words: the model's average log loss divided by the log loss of a trivial model that always predicts the background rate $\bar{p}$. Below 1 means the model beats "always guess the average"; lower is better. The normalisation means a model on a 1% base rate and one on a 10% base rate can be compared on the same scale.

## Retrieval and ranking metrics, with a worked example

Classification metrics score each impression on its own. Ranking metrics score the order of a list, which is what the user actually sees. Each stage of the funnel cares about a different property.

| Metric | Measures | Uses order? | Relevance type | Best fit in our system |
|---|---|---|---|---|
| Recall@k | Share of all relevant items found in the top k | No | Binary | Candidate generation: did the 1,000 contain the good videos? |
| Precision@k | Share of the top k that are relevant | No | Binary | Quick sanity check on the shown 20 |
| MRR | How high the first relevant item appears | First hit only | Binary | Search or "one right answer" tasks |
| mAP | Precision averaged at each relevant position | Yes | Binary | Ranking with half-watch labels |
| nDCG | Graded gain discounted by position, normalised | Yes | Graded | Ranking when some watches are better than others |

*Recall@k suits retrieval because order inside the candidate set barely matters; the ranker will re-sort it. The ranking stage needs a metric that rewards putting the best items at the top.*

Here is one user's homepage, cut to the top five for the arithmetic. Suppose the user had three videos they would half-watch in the candidate set, and the model's top five look like this. For graded relevance, a full watch with a like counts 2, a half-watch counts 1, nothing counts 0.

```mermaid
flowchart LR
  P1["Rank 1<br/>skipped<br/>rel 0"] --> P2["Rank 2<br/>full watch, liked<br/>rel 2"] --> P3["Rank 3<br/>skipped<br/>rel 0"] --> P4["Rank 4<br/>half-watch<br/>rel 1"] --> P5["Rank 5<br/>skipped<br/>rel 0"]
```

*A small ranked list. Two of the user's three relevant videos made the top five, and neither is at rank 1.*

With binary relevance (anything with rel above 0 counts), the list is 0, 1, 0, 1, 0, and there are three relevant items in total.

- **Precision@5** is 2 relevant out of 5 shown, so 0.4.
- **Recall@5** is 2 found out of 3 relevant, so about 0.67.
- **Reciprocal rank** is 1 over the rank of the first hit, so 1/2 = 0.5. MRR averages this across users.
- **Average precision**: precision at rank 2 is 1/2, at rank 4 is 2/4. Averaging over the three relevant items (the missed one contributes 0) gives (0.5 + 0.5 + 0) / 3, about 0.33. Some libraries divide by the hits found instead, giving 0.5, so state the convention you use. mAP is the mean of this across users.

For graded relevance, DCG (discounted cumulative gain) adds up each item's relevance, discounted by how far down it sits:

$$
\mathrm{DCG@k} = \sum_{i=1}^{k} \frac{rel_i}{\log_2(i+1)}, \qquad \mathrm{nDCG@k} = \frac{\mathrm{DCG@k}}{\mathrm{IDCG@k}}
$$

In words: an item at rank 1 counts in full, rank 2 is divided by about 1.58, rank 4 by about 2.32, and so on, because users look at the top more than the bottom. IDCG is the DCG of the best possible ordering, so nDCG lands between 0 and 1. (A common variant uses $2^{rel_i}-1$ as the gain, which rewards highly relevant items more sharply.)

For our list, DCG@5 = 2 / 1.58 + 1 / 2.32, about 1.26 + 0.43 = 1.69. The ideal order of these same five puts the rel-2 video first and the rel-1 video second: 2 / 1 + 1 / 1.58, about 2.63. So nDCG@5 is about 1.69 / 2.63, roughly 0.64. Swapping ranks 1 and 2 alone would lift it to about 0.92, which is the point: nDCG cares a lot about the very top.

A limit worth stating: all of these can only score videos that were shown and have labels. A video the old system never showed has no label, so a new model that ranks it highly gets no credit offline, even if it is a great pick. Hold that thought for the section on disagreement.

## Regression, latency and compute

If you add a second head that predicts watch duration, regression metrics apply. Mean squared error penalises large misses heavily, so a few very long sessions dominate it. Mean absolute error treats all misses linearly and is less sensitive to those outliers. For skewed targets like watch time, many teams predict the log of the duration, or report both.

Latency and compute are metrics too, and in a funnel they are often the binding ones. The homepage has roughly 200 ms end to end; after network, feature fetches and business logic, the ranker might get tens of milliseconds to score about a thousand candidates (illustrative). So for each candidate model, report p50 and p99 latency at the expected batch size, and serving cost, for example cost per thousand requests. A model that improves nDCG slightly but doubles p99 latency may lose online, because slower pages lose users. On-device models add memory, battery and model size to the list.

```mermaid
quadrantChart
  title Model candidates by quality and cost
  x-axis Cheap to serve --> Expensive to serve
  y-axis Lower offline nDCG --> Higher offline nDCG
  quadrant-1 Worth it only if online confirms
  quadrant-2 Ship candidate
  quadrant-3 Baseline territory
  quadrant-4 Discard
  Popularity: [0.05, 0.2]
  Logistic regression: [0.2, 0.45]
  GBDT: [0.35, 0.6]
  Deep ranker: [0.6, 0.75]
  Huge ensemble: [0.9, 0.8]
```

*Offline quality is only one axis. A model in the top right has to earn its serving cost in the online test; positions are illustrative.*

## Online metrics and counter-metrics

Online metrics come from live traffic, so they measure what users actually did on the page the system built. For the homepage, the useful set looks like this:

- **CTR:** clicks over impressions. Fast and sensitive, but easy to inflate with clickbait, which is exactly why it isn't our label.
- **Half-watch rate:** the online version of our training label. Should move with the offline metrics if offline is trustworthy.
- **Watch time per daily active user:** closest to the business goal among fast metrics.
- **Session success rate:** share of homepage sessions that end in at least one satisfying watch. Catches the case where engagement rises for heavy users while casual users find nothing.
- **Retention:** whether users come back after 7 or 28 days. The truest signal, and the slowest.
- **Counter-metrics:** "not interested" taps, hides, reports, and quick bounces (a play abandoned within a few seconds). These are direct negative feedback, and a rise in them is a red flag even when engagement grows.

Conversion rate and revenue lift take the place of watch time in commerce and ads systems. The structure is the same: one metric close to money, one close to the label, and some that capture harm.

## Why offline and online disagree

This is the part interviewers probe, because it separates people who have read about metrics from people who have used them. The main causes, roughly in order of how often I'd expect them:

```mermaid
flowchart TB
  G["Offline gain,<br/>online flat"] --> A["Logged data only covers<br/>what the old model showed"]
  G --> B["Position bias:<br/>top slots get watched<br/>regardless of quality"]
  G --> C["Proxy mismatch:<br/>label is not the<br/>business goal"]
  G --> D["Page effects:<br/>per-item scores ignore<br/>diversity and fatigue"]
  G --> E["Serving differences:<br/>latency, stale features,<br/>training-serving skew"]
  G --> F["Novelty and<br/>short test windows"]
```

*Most gaps come from the data offline evaluation is run on, not from the metric formula.*

The first two are about the data. Offline evaluation replays logs from the old system, so it only has labels for videos the old system chose and placed. A new model that surfaces different videos is judged mostly on the overlap. Position bias makes it worse: a video at rank 1 gets watched partly because it is at rank 1. [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels) covers corrections for both.

Proxy mismatch is the Part 1 problem again: a model can get better at predicting half-watches without making anyone's evening better. Page effects arise because offline metrics score items independently, while users experience a page; twenty near-identical videos can each score well and still make a dull homepage, which is why diversity is often tracked offline as its own metric. Serving differences show up when features at serving time differ from those at training time, a problem [Part 5](/posts/ml-system-design/mlsd-5-features) returns to. And short tests can be fooled by novelty: users click on anything new for a few days.

The practical response is to treat offline metrics as a filter, never a verdict, and to track how well offline gains have predicted online gains over past launches. If that correlation is weak, improve the offline setup before trusting it.

## Choosing a north star and guardrails

An experiment with ten primary metrics will always find one that moved. So choose one north star metric that the launch decision rests on, and a short list of guardrails that must not get worse.

```mermaid
flowchart LR
  NS["North star<br/>watch time per DAU<br/>from homepage"] --> D{"Ship?"}
  G1["Not interested rate"] --> D
  G2["p99 page latency"] --> D
  G3["7-day retention"] --> D
  G4["Creator and topic diversity"] --> D
```

*The north star decides direction; guardrails can veto. A launch needs the north star up and no guardrail meaningfully down.*

For the homepage, a reasonable north star is homepage-attributed watch time per daily active user. It is close to the business goal, sensitive enough to move in a two-week test, and harder to game than CTR. Guardrails cover the ways it can be gamed or cause harm: the "not interested" rate, page latency, short-term retention, and diversity across creators and topics, so the system doesn't collapse onto a few popular channels.

The trade-off is that a north star bakes in a value judgement. Watch time favours long videos, as Part 1 noted. If the product cares about satisfaction more than hours, a survey-based metric or session success may be the better north star, with watch time as a guardrail. I don't think there is a universal right answer; what matters is that the choice is explicit and someone owns it. [Part 8](/posts/ml-system-design/mlsd-8-online-testing) covers how to run the experiment itself.

## In an interview

**Which offline metric for candidate generation?** Recall@k with k around the candidate set size, because the ranker will re-order everything; missing a good video there can't be fixed later.

**Why nDCG over mAP for ranking?** nDCG handles graded relevance, so a liked full watch can count more than a half-watch. With purely binary labels, mAP is fine.

**ROC-AUC is 0.85. Is the model good?** It depends on the base rate and on the top of the list. I'd check PR-AUC, calibration and nDCG@20 before saying anything.

**Offline up, online flat. What do you check first?** Whether the new model's top items were ever shown under the old policy, and whether serving features match training features.

## What I'd remember

**Match the metric to the funnel stage.** Recall@k for retrieval, nDCG or mAP for ranking, latency and cost for everything.

**With rare positives, trust PR-AUC and log loss over ROC-AUC.** Calibration matters whenever a score feeds something else.

**nDCG is about the top of the list.** One swap at rank 1 can move it more than everything below rank 5.

**Offline metrics only see what the old system showed.** That is the main reason offline and online disagree.

**One north star, a few guardrails.** The north star decides direction; guardrails such as "not interested" rate and latency can veto.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
