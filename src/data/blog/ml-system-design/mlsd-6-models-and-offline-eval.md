---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:06:00Z
title: "ML System Design, Part 6: Models, Training and Offline Evaluation"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - recommender-systems
  - model-training
description: "How to choose a model for each stage of the funnel, starting from a baseline you can beat: matrix factorisation versus two towers for retrieval, GBDTs, wide-and-deep and DCN for ranking, how to build a training set that doesn't leak the future, which loss fits which job, and how to evaluate, tune and calibrate before anything reaches users."
track: ML System Design
series_id: mlsd-formula
series_order: 6
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 12
---

*By Gopi Krishna Tummala*

*How to choose, train and evaluate a model for each stage of the funnel, climbing from a baseline you can beat to the model you can justify.*

---

By step 6 of the homepage design, most of the hard thinking is done. There is an objective (score candidate videos by the probability that the user watches at least half), a label from impression logs, a three-stage funnel and a feature list. This is the step many answers rush to, and where they go wrong: a transformer ranker named in the first sentence, and no answer when the interviewer asks what it beats.

The model is the part of the system with the most options and, early on, the least effect on the outcome. A good step 6 answer is a ladder. Start with something so simple it can't fail in an interesting way, measure it, and climb one rung only when the measurement says the next rung pays for what it costs.

This post walks that ladder for the video recommender running through the series (about 100 million videos, 100 million daily users, a 200 ms page budget, and a funnel of roughly 1,000 candidates, 100 ranked and 20 shown). It covers the baseline, the model for each funnel stage, how to build the training set, which loss to use, and how to evaluate, tune and calibrate offline.

## The idea in one picture

```mermaid
flowchart LR
  H["Heuristic<br/>popular in your region"] --> S["Simple model<br/>logistic regression or GBDT"]
  S --> C["Deep model<br/>two towers, DCN"]
  C --> E["Ensemble<br/>only if it pays"]
  H -.-> V["Offline evaluation<br/>one split, one metric set"]
  S -.-> V
  C -.-> V
  E -.-> V
```

*Climb one rung at a time and score every rung on the same time-based split with the same metrics. Each rung has to beat the one below by enough to pay for its extra training, serving and debugging cost.*

## Start with a baseline you can beat

For the homepage, the heuristic baseline is "the most-watched videos in the user's country over the last day," perhaps mixed with new uploads from channels the user follows. It needs no training, it rarely breaks, and it is surprisingly strong for brand-new users. Its job is to set the bar. If a deep model beats popularity by only a sliver offline, either the features are weak or the evaluation is broken, and you want to know which before spending a week of GPU time.

The next rung is a simple learned model: logistic regression on hand-built features, or a gradient-boosted decision tree (GBDT, an ensemble of small trees where each new tree fits the errors of the ones before it). These train in minutes, explain themselves through weights or feature importances, and give you a second checkpoint. Then the deep model. An ensemble comes last, because it usually buys a small offline gain for a large operational cost: two models to train, serve, monitor and keep in sync.

Which family fits depends on a handful of factors: how complex the task is, what kind of data you have (tabular versus text, images, sequences) and how much of it, how fast training needs to be, what inference can afford in latency and memory, whether the model must update often, and whether someone needs to explain its decisions.

| Family | Works well with | Data it wants | Serving cost | Interpretability | Frequent updates |
|---|---|---|---|---|---|
| Logistic regression | Sparse, hand-crossed features | Thousands to millions of rows | Tiny | High, read the weights | Easy, online gradient steps |
| GBDT | Dense tabular features: counts, ratios, recency | Up to tens of millions of rows | Low, grows with tree count | Medium, feature importances | Usually retrained from scratch |
| Feed-forward and two-tower networks | IDs as embeddings, many sparse features | Hundreds of millions of rows | Moderate | Low | Warm-start from yesterday's weights |
| Sequence models such as transformers | Watch history as an ordered sequence | Billions of events | Highest | Low | Possible, but expensive |

*Rough tendencies, not rules. CNNs and pretrained vision or text encoders usually appear inside these models as feature extractors for thumbnails and titles rather than as the recommender itself.*

For the homepage, two factors decide almost everything: data volume and latency. With billions of impressions a day, models that learn embeddings for video and user IDs pull ahead of hand-built features. With 200 ms for the whole page, the expensive models have to sit at the narrow end of the funnel. That is why the answer is a different model per stage, not one model.

## Retrieval and ranking need different models

Retrieval has to pick about 1,000 videos from 100 million in a few milliseconds. The only way to do that is to make the score a dot product between a user vector and a video vector, so that video vectors can be computed ahead of time and searched with an approximate nearest-neighbour index ([Part 7](/posts/ml-system-design/mlsd-7-serving) covers the index). Two models fit that shape.

Matrix factorisation treats the user-by-video interaction matrix as the product of two thin matrices, one row of embedding per user and one per video. It trains fast, since there are only two tables to learn, and serving is a lookup. But it sees nothing except interactions. A user who signed up an hour ago, or a video uploaded this morning, has no row, so it fails exactly where a recommender most needs help: cold start.

A two-tower network replaces the lookup tables with two encoders. The user tower turns watch history, language, device and time of day into a user embedding; the video tower turns the video ID, title embedding, channel and upload age into a video embedding. Because the towers read features, a new user with a language and a few clicks still gets a sensible vector. The cost is heavier training and a user-tower forward pass on every request, a few milliseconds. YouTube's 2016 paper ([Covington et al.](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)) is the standard reference for this split.

```mermaid
flowchart TB
  subgraph U["User tower, runs per request"]
    direction TB
    UF["Watch history, language,<br/>device, time of day"] --> UE["User embedding"]
  end
  subgraph I["Video tower, runs offline"]
    direction TB
    IF["Video ID, title, channel,<br/>upload age"] --> IE["Video embedding"]
  end
  UE --> D["Dot product score"]
  IE --> D
  IE --> X["ANN index<br/>~100M vectors"]
```

*The two sides meet only at the dot product. That is what lets 100 million video vectors be precomputed, and it is also the limit: the model cannot learn features that depend on the pair, such as "this user has watched this channel ten times."*

Ranking sees only the 1,000 survivors, so it can afford what retrieval can't: cross features and a deeper model that reads user, video and context together. The usual options, in rough order of complexity:

- A GBDT on tabular features (watch counts, channel affinity, video age) is a strong ranking baseline and often hard to beat by much on dense features. Facebook's 2014 ads paper (He et al., "Practical Lessons from Predicting Clicks on Ads at Facebook") famously fed GBDT leaf outputs into a logistic regression.
- [Wide and deep](https://arxiv.org/abs/1606.07792) pairs a linear model on crossed features (the wide part, good at memorising specific combinations) with a deep network on embeddings (good at generalising to unseen ones).
- [DCN v2](https://arxiv.org/abs/2008.13535) replaces hand-built crosses with cross layers that learn feature interactions explicitly, so you stop guessing which pairs matter.

In practice the ranker predicts several things at once. Optimising for half-watches alone drifts toward long, easy videos; optimising for clicks alone drifts toward clickbait. A multi-task model shares the lower layers and puts a separate head on each signal, and the final ordering uses a weighted combination.

```mermaid
flowchart TB
  X["User, video, context<br/>and cross features"] --> B["Shared layers<br/>DCN or MLP"]
  B --> H1["P click"]
  B --> H2["P half-watch"]
  B --> H3["Expected watch time"]
  B --> H4["P not interested"]
  H1 --> S["Weighted score<br/>used for ordering"]
  H2 --> S
  H3 --> S
  H4 --> S
```

*Shared layers learn from every signal, which helps sparse ones such as "not interested." The weights in the final score are a product decision, tuned in A/B tests rather than learned.*

The trade-off is that heads can compete: a gradient that helps click prediction can hurt watch-time prediction. Architectures with per-task gating (mixture-of-experts style) soften this, at the cost of more parameters to tune.

## Building the training set

Every impression is a candidate row, and the homepage produces billions a day, so you will sample. Non-probabilistic sampling (taking whatever is convenient, such as last Tuesday's logs) is easy and biased. Probabilistic methods are the defaults: random sampling; stratified sampling, which keeps the proportions of groups such as countries or new versus returning users; reservoir sampling, which keeps a uniform sample from a stream whose length you don't know in advance; and importance sampling, which draws from an easier distribution and reweights each example to correct for it. A common move for this problem is to keep every positive and a fraction of the negatives, then undo that skew at calibration time (below).

The split is where the most damaging mistakes happen. Viewing data is correlated in time: trends, weekends, a video going viral on Thursday. A random split puts Thursday's viral video in both train and test, and the model looks better offline than it ever will online.

```mermaid
flowchart LR
  T1["Weeks 1 to 4<br/>train"] --> T2["Week 5<br/>validation"] --> T3["Week 6<br/>test"] --> T4["Week 7 onward<br/>production"]
```

*Split by time so the model is always evaluated on a future it hasn't seen, which is the only situation it will face in production. Include at least one full weekly cycle in each split if seasonality matters.*

**Leakage** is any information in training that won't exist at prediction time. The classic case here is a feature like "total views of this video" computed today and joined to an impression from three weeks ago; it quietly includes the views caused by the very recommendation you're trying to predict. The fix is point-in-time feature joins, where each row gets feature values as they were at the moment of the impression. Two quieter cases: computing normalisation statistics or missing-value fills on the whole dataset instead of the training split, and re-uploads of the same video landing on both sides of the split.

Class imbalance follows from the label. If only a small share of impressions end in a half-watch (say a few percent, illustratively), a model can score well by predicting "no" everywhere. The tools are resampling (downsample negatives or upsample positives), a weighted loss that charges more for missing a positive, and occasionally merging rare classes. For ranking, imbalance hurts calibration more than ordering, which is another reason the calibration step exists.

## Choosing the loss

The loss should match what the stage is for.

For pointwise prediction, where each candidate gets its own score, binary cross-entropy fits "probability of a half-watch," and mean squared error or Huber loss fits watch time. Huber behaves like squared error for small mistakes and like absolute error for large ones, which matters when a few sessions are videos left playing overnight.

For retrieval, the usual choice is a contrastive loss in the form of a sampled softmax: push the user embedding toward the video they watched and away from a set of negatives, often the other videos in the same training batch.

$$
\mathcal{L} = -\log \frac{\exp(s(u, v^{+})/\tau)}{\exp(s(u, v^{+})/\tau) + \sum_{j=1}^{K} \exp(s(u, v_j^{-})/\tau)}
$$

In words: treat the watched video $v^{+}$ as the correct answer in a multiple-choice question against $K$ negatives, and minimise the log-loss of picking it. The temperature $\tau$ controls how sharply the model separates near misses. In-batch negatives are cheap, but popular videos appear as negatives more often, so the model learns to push them down; the standard fix subtracts the log of each video's sampling probability from its score (often called the logQ correction).

For ranking, where only order matters, pairwise losses (BPR, RankNet) train on pairs and ask the model to score the watched video above the skipped one, and listwise losses (LambdaRank, softmax over the whole list) optimise something closer to nDCG directly. My rule of thumb: use pointwise cross-entropy when the scores must mean something, for example to combine multi-task heads or to bid in an auction, and pairwise or listwise when they don't.

Optimisers deserve one sentence: Adam or AdamW for the deep parts, with Adagrad-style per-parameter learning rates a common choice for sparse embedding tables, where rare IDs get few updates. The text and image encoders usually start pretrained, and the recommender is warm-started from yesterday's weights rather than trained from scratch; [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) covers retraining cadence. The cheapest debugging step comes first, though: overfit a tiny batch and confirm the loss goes to near zero.

## Evaluating, tuning and calibrating offline

Offline evaluation runs on the test week, with metrics per stage ([Part 2](/posts/ml-system-design/mlsd-2-metrics) defines them). For retrieval, recall@1000: of the videos the user went on to half-watch, how many did the candidate set contain. For ranking, nDCG and AUC. Always report the baseline next to the model, and always slice: new versus returning users, countries, devices, long versus short videos. An average gain that hides a loss for new users is a regression waiting to be noticed in the A/B test. The honest limit of all offline numbers is that the logs only show what the old system chose to show, so they reward models that agree with it.

For hyperparameter tuning, grid search is easy to explain and wasteful, since most of its trials vary settings that barely matter. Random search, Bayesian optimisation and early-stopping schemes such as successive halving all spend the budget better. Tune on validation, then touch the test set once.

Then calibration: a predicted 0.1 should mean that about 10% of such impressions end in a half-watch. It matters here because the multi-task heads are added together, and a head whose probabilities are inflated will dominate the weighted score. Negative downsampling inflates them by design. If you kept negatives at rate $w$, a model output $q$ maps back to a calibrated probability:

$$
p = \frac{q}{q + (1 - q)/w}
$$

In words: put back the negatives you threw away. Check calibration with a reliability plot (predicted versus observed rate per bucket) and fix what remains with Platt scaling or isotonic regression fitted on validation data.

Finally, iterate. After the first model, error analysis on the worst slices usually points to data or features before architecture: a missing signal for new users, a label that rewards long videos, a stale feature. Iteration also covers how often the model is retrained, which can be worth more than any architectural change for a catalogue that turns over daily.

## In an interview

*"Why not one model for the whole funnel?"* Latency. A model that reads user-video cross features must run once per candidate, which is fine for 1,000 videos and impossible for 100 million.

*"How do you pick negatives for the two-tower model?"* In-batch negatives with a popularity correction as the default, plus some random negatives from the full catalogue and possibly hard negatives (shown but not watched). Shown-but-skipped alone is too narrow, because it only covers what the old system already liked.

*"Offline AUC went up, the A/B test was flat. Why?"* Leakage or a random split inflating offline numbers, a metric that doesn't track the online goal, or a gain concentrated in slices the online metric barely weighs.

*"Why calibrate if you only rank?"* Because the final score combines several heads, and downstream systems (re-ranking, ads blending) read the numbers as probabilities.

## What I'd remember

**Name the baseline before the model.** A popularity heuristic sets the bar, and a model that barely beats it tells you something is wrong.

**Retrieval and ranking are different problems.** Retrieval needs a dot product so it can be indexed; ranking can afford cross features because it sees a thousand items, not a hundred million.

**Split by time, join features point-in-time.** Most offline wins that vanish online came from the future leaking into training.

**Match the loss to the job.** Sampled softmax for retrieval, cross-entropy when scores must be probabilities, pairwise or listwise when only order counts.

**Calibrate whenever scores get combined.** Downsampling and multi-task heads both distort probabilities, and the weighted score inherits the distortion.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
