---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:06:00Z
title: "ML System Design Case Study: Design Ads Click-Through Prediction"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - ads-ranking
  - calibration
description: "How to design click-through prediction for an ads system: why the ranking score is bid times predicted CTR, why calibration matters when money depends on the probability, how normalized cross entropy measures it, how to handle billions of sparse feature values, which models fit, and why ads models train continuously and wait for delayed conversions."
track: ML System Design
series_id: mlsd-case-studies
series_order: 6
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*In ads, the predicted click probability sets prices as well as order, so a model that ranks well and is badly calibrated still loses money.*

---

A user scrolls past an ad slot in a feed. In the few tens of milliseconds before the slot renders, the ads system has to pick one ad out of thousands that are eligible, from advertisers who each said how much they'd pay for a click. Advertiser A bids two dollars a click, advertiser B bids fifty cents. Which one should win?

The answer depends on how likely the user is to click each one. If A's ad has a 1% chance and B's a 5% chance, B is worth more to show, even at a quarter of the bid. So the whole auction rests on one number per ad: the predicted click-through rate, pCTR. Get it wrong by a factor of two and the wrong advertiser wins, the winner pays the wrong price, and the user sees a worse ad.

That makes ads click prediction look like ranking and behave like accounting. This post walks the [formula](/posts/ml-system-design/ml-system-design-formula) in compressed form for one running example: the ads in the feed of a large consumer app, with billions of ad requests a day (illustrative), a few thousand candidate ads per request after targeting, and a latency budget of a few tens of milliseconds for the ads call.

## The idea in one picture

```mermaid
flowchart TB
  R["Ad request<br/>user, context, slot"] --> T["Targeting<br/>advertiser rules, budget left"]
  T -->|"~thousands of ads"| M["pCTR model<br/>sparse and dense features"]
  M --> CAL["Calibration<br/>predicted matches observed"]
  CAL --> AU["Auction<br/>rank by bid times pCTR"]
  AU --> S["Ad shown"]
  S --> L["Impression and click logs"]
  L -->|"minutes to hours"| TR["Continual training"]
  TR --> M
```

*Targeting narrows the inventory, the model predicts a probability, calibration makes that probability honest, and the auction multiplies it by the bid. The loop at the bottom runs constantly, because ads and users change faster than a weekly retrain can follow.*

## Framing: the score is bid times probability

The business goal is revenue, balanced against user experience and advertiser return. The ML objective is narrow: given a user, an ad and a context, predict the probability that the impression leads to a click. That is a binary classification problem, trained on impressions, used pointwise for ranking.

The ranking score that combines the model with the business is expected revenue per impression, usually expressed per thousand impressions (eCPM).

$$
\text{eCPM} = \text{bid} \times \text{pCTR} \times 1000
$$

In words, an ad's value for this slot is what the advertiser pays per click times the chance of a click. Real systems add a quality or relevance term, and many charge the winner a second-price style amount based on the runner-up's score, but the product of bid and probability is the core.

**This is why calibration matters more here than anywhere else in the series.** In a video recommender, if every prediction is inflated by 30%, the ranking doesn't change and nobody notices. In an ads auction, pCTR multiplies a bid that differs across advertisers, so an inflated estimate for one kind of ad changes who wins and what they pay. Calibration means a predicted 2% click rate turns into clicks about 2% of the time, checked in buckets of predictions and across slices (ad format, country, new advertisers).

So the offline metric has to reward good probabilities, not only good ordering. ROC AUC only measures ordering. The usual choice is log loss, normalized so it can be compared across days with different base rates. He et al.'s 2014 paper "Practical Lessons from Predicting Clicks on Ads at Facebook" called this normalized entropy (NE), also known as normalized cross entropy.

$$
\text{NE} = \frac{\text{average log loss of the model}}{\text{log loss of always predicting the average CTR}}
$$

In words, NE asks how much better the model is than a constant guess at the background click rate. A value of 1 means no better; lower is better. Teams typically report NE together with a calibration ratio (sum of predicted clicks over observed clicks, which should be near 1) and AUC. Online, the primary metric is revenue per thousand requests, with CTR, conversion rate, advertiser return and the ad hide rate as secondary metrics and guardrails. [Part 2](/posts/ml-system-design/mlsd-2-metrics) covers metric design in general.

## Features: billions of sparse values

Ads features are dominated by IDs: user ID, ad ID, advertiser ID, campaign ID, creative ID, page or app ID, plus categorical context such as country, device model and hour of day. Each has millions or billions of possible values, and most values appear only a handful of times. A one-hot vector over all of them would have more dimensions than there are training rows.

Three tools handle this.

**Hashing:** map each raw value to one of a fixed number of buckets with a hash function. The feature space stays bounded, new IDs need no dictionary update, and the cost is collisions, where two unrelated values share a bucket. With enough buckets the collisions mostly hit rare values, which had little signal anyway.

**Embeddings:** learn a dense vector for each bucket, so similar ads end up near each other and the model can generalise from one to another. Each ID type gets its own embedding table. In large ads models these tables hold most of the parameters, often far more than the dense layers, and they shape the training infrastructure (sharded parameter servers or embedding-sharded GPUs).

**Feature crosses:** combine two features into one, for example "user's country × ad's language" or "user's past clicks on this advertiser." A linear model can't learn that a feature matters only in combination with another, so crosses hand it the interaction directly. Hand-crafted crosses work and need domain knowledge; much of the history of ads models is about learning them automatically.

```mermaid
flowchart LR
  ID["Raw IDs<br/>user, ad, advertiser"] --> H["Hash to buckets"]
  H --> E["Embedding tables"]
  D["Dense features<br/>historical CTR, counts"] --> N["Normalize"]
  E --> MD["Model"]
  N --> MD
  X["Crosses<br/>country x language"] --> MD
```

*Sparse IDs become hashed buckets and then embeddings, dense counters get normalized, and crosses supply interactions. The embedding tables are where most of the memory goes.*

The dense features that matter most are historical rates: this ad's CTR over the last day, this user's CTR on ads of this category, this advertiser's CTR overall. They're computed by streaming pipelines and are a common source of leakage: if the "last day CTR" feature includes the impression being predicted, offline metrics look excellent and online results don't. [Part 5](/posts/ml-system-design/mlsd-5-features) covers these representation choices more generally.

## Models: from logistic regression to cross networks

The model history of ads click prediction is a sequence of answers to one question: how do we learn feature interactions without hand-crafting them?

| Model | How it gets interactions | Continual training | Notes |
|---|---|---|---|
| Logistic regression | Hand-crafted crosses only | Easy, fast online updates | Strong baseline, naturally calibrated, cheap |
| GBDT + LR | Trees build crosses, LR scores them | Trees retrained in batch, LR updated often | The 2014 Facebook paper's design |
| Factorization machines | Dot products of per-feature embeddings | Easy | Learns pairwise interactions, not higher order |
| DeepFM, Wide & Deep | FM or wide part plus a deep network | Easy | Pairwise plus implicit higher-order |
| DCN v2 | Explicit cross layers plus a deep network | Easy | Bounded-degree crosses learned automatically |

*Each row adds a way to learn interactions automatically. Gradient-boosted trees are interpretable and strong on dense features, but they can't learn embedding tables and are awkward to update incrementally, which is why they ended up as feature generators rather than the final model.*

Logistic regression deserves more respect than it gets in interviews. It trains fast on enormous data, updates online easily (McMahan et al.'s 2013 paper "Ad Click Prediction: a View from the Trenches" describes this kind of large-scale online logistic regression), and its outputs are close to calibrated out of the box. It is the right baseline.

GBDT plus LR, from the Facebook paper, uses each tree's leaf as a binary feature for a logistic regression. The trees learn which combinations matter; the LR combines them and is cheap to update. Factorization machines go further: each feature gets an embedding, and every pair of features interacts through the dot product of their embeddings, which works even for pairs that rarely appear together in training.

Modern systems are deep models with embedding tables and an explicit interaction component. [Wide & Deep](https://arxiv.org/abs/1606.07792) pairs a linear model on crosses with a deep network. DeepFM swaps the hand-crafted wide part for an FM. [DCN v2](https://arxiv.org/abs/2008.13535) adds cross layers, each of which multiplies the input with the current representation, so a stack of a few layers learns bounded-degree interactions without anyone listing them. A two-tower model can serve as a retrieval stage when the ad inventory is very large, but it can't use user-ad crosses, so it doesn't replace the ranker. My suggestion in an interview: LR as the baseline, DCN v2 or DeepFM as the main model, and say why. [Part 6](/posts/ml-system-design/mlsd-6-models-and-offline-eval) covers model selection and offline evaluation.

Whatever the model, add a calibration layer after it. Two common sources of miscalibration are negative downsampling (training on a fraction of non-clicks inflates predictions in a known way, so you correct with the sampling rate) and model changes that shift the score distribution. Platt scaling or isotonic regression, fitted on recent held-out traffic, then maps raw scores to probabilities.

## Running it: continual training and delayed feedback

Ads churn fast. Campaigns start and stop daily, creatives are swapped, budgets run out by mid-afternoon, and a new ad has no history. A model retrained weekly spends most of the week predicting for ads it has never seen. Ads systems therefore train continually: a batch model is retrained periodically on a long window, and between retrains it's updated incrementally on fresh impressions, every few minutes to every few hours. The monitoring that goes with it is strict, because a bad update reaches the auction quickly: track NE and the calibration ratio on the latest traffic, and roll back automatically when either drifts. [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) covers retraining and monitoring.

Labels need a time window. A click usually comes within seconds of the impression, so an impression with no click after a short window (a few minutes, say) is labelled negative. Conversions are harder: a user might click an ad today and buy next week.

```mermaid
sequenceDiagram
  participant U as User
  participant S as Ads system
  participant T as Trainer
  U->>S: Sees ad, impression logged
  U->>S: Clicks within seconds
  S->>T: Click label ready in minutes
  Note over S,T: Conversion window still open
  U->>S: Purchases days later
  S->>T: Conversion label arrives late
```

*Clicks arrive fast and conversions arrive late. If the trainer waits for every conversion it trains on stale data; if it doesn't wait, recent impressions look like non-conversions that later turn positive.*

This is the delayed feedback problem. If you train a conversion model on today's impressions, some of today's negatives will become positives next week, so the model learns to underpredict for fresh ads. Common responses: wait for a fixed attribution window before labelling (simple, stale); train on recent data anyway and correct for the expected late conversions with a model of the delay (Chapelle, KDD 2014, "Modeling Delayed Feedback in Display Advertising" is the usual reference); or emit an early negative and correct it with a positive when the conversion arrives, weighting examples to stay unbiased.

**Serving** has the tightest budget of any case in this series. Thousands of candidates have to be scored in a few tens of milliseconds, so embedding lookups are cached, the model is kept small enough for CPUs or batched on accelerators, and a cheap first-stage model sometimes prunes candidates before the main one. [Part 7](/posts/ml-system-design/mlsd-7-serving) covers the patterns.

## Where this question bends the formula

**The probability is the product.** In most ranking problems, a model that orders items well is good enough. Here, the absolute value is used to set prices and pick winners, so calibration is a first-class requirement with its own monitoring, not a footnote.

**There are three parties, not two.** Users want relevant ads and not too many of them, advertisers want a return on their spend, and the platform wants revenue. A model that maximises short-term clicks with clickbait creatives raises CTR, annoys users and lowers advertisers' conversion rate. Guardrails on hide rate and advertiser return keep the auction honest.

**New ads need exploration.** A fresh ad with no history gets a prior prediction from its advertiser, category and creative features, and a small exploration budget so it collects enough impressions to be judged. Without that, the system keeps showing the same established ads.

**Privacy shapes the feature set.** Which user signals can be used, for how long and in which regions is decided by regulation and platform policy as much as by modelling, and the design should name that constraint rather than assume every signal is available.

## In an interview

**Why not optimise AUC?** AUC ignores calibration, and the auction needs calibrated probabilities. Report NE and the calibration ratio alongside it.

**How do you handle a brand-new ad ID?** Hashing gives it a bucket immediately, the content and advertiser features give it a reasonable prior, and continual training updates it within hours.

**Why did GBDT fall out of favour as the main model?** It can't learn embedding tables for sparse IDs and is awkward to update incrementally, both of which ads need.

**What breaks if you downsample negatives?** Predictions are inflated by a known factor. Correct them with the sampling rate, then recalibrate.

## What I'd remember

**Rank by bid times pCTR.** The model supplies the probability, the advertiser supplies the bid, and the auction multiplies them.

**Calibration is a requirement, not polish.** Measure it with normalized entropy and the predicted-to-observed ratio, and monitor both on live traffic.

**Sparse IDs dominate.** Hash them, embed them, and give the model a way to learn crosses, either by hand or with FM-style or cross layers.

**Start with logistic regression, then add learned interactions.** LR is fast, nearly calibrated and easy to update; DCN v2 or DeepFM earn their cost by learning crosses automatically.

**Train continually and respect the clock.** Ads churn by the hour, clicks arrive in seconds and conversions in days, and the labelling window has to account for both.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
