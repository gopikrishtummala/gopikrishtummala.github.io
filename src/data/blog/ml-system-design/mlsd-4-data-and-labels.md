---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:04:00Z
title: "ML System Design, Part 4: Data, Labels and Logging Bias"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - training-data
description: "Where training examples come from and what their labels really mean: data sources and types, natural labels and the missing-negative problem, negative sampling, what to do when labels run out (annotation, weak supervision, semi-supervised, transfer and active learning), the pipeline that joins logs into training rows, and the exposure and position bias built into logged data."
track: ML System Design
series_id: mlsd-formula
series_order: 4
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*Step four of the formula: say where every training row comes from, what its label means, which negatives are real, and how the system's own past choices bias what it can learn.*

---

A cooking channel uploads an excellent video on Monday. The homepage model has never seen it shown, so there are no impressions and no watches. On Tuesday the model is retrained on Monday's logs. The video still has no positives, so the model still scores it low, so it still isn't shown. By Friday, it has been learned as uninteresting without a single user ever having the chance to decide.

That loop is the most important thing about data for a recommender, and it's easy to miss because the logs look abundant. There are billions of rows a day. But every row exists because a previous model chose to show something, and the new model learns that model's blind spots along with everything else.

This post covers the data step for the running homepage recommender: what data is needed and where it comes from, how labels are made, why negatives are the hard part, what to do when labels are scarce, how the pipeline produces training rows, and how to deal with the bias that logging only what you showed builds in. The label, from [Part 1](/posts/ml-system-design/mlsd-1-problem-framing), is "watched at least half of the video after an impression".

## The idea in one picture

```mermaid
flowchart TB
  M["Current model"] -->|"chooses what to show"| I["Impressions"]
  I --> W["User actions<br/>play, watch time, like, hide"]
  W --> L["Labels<br/>half-watch or not"]
  I --> J["Joiner"]
  L --> J
  FS[("Features as of<br/>impression time")] --> J
  J --> TS["Training set"]
  TS --> N["Next model"]
  N -.->|"replaces"| M
  X["Exploration traffic,<br/>negative sampling,<br/>bias correction"] -.-> TS
```

*Training data is produced by the model it will train. The dotted box is what you add so the next model can learn about things the last one never showed.*

## What data we need, and where it comes from

Start from the actors, the entities whose properties predict the label. For the homepage there are four.

- **Users:** profile (country, language, age band where allowed, account type), and history (what they watched, liked, searched, hid).
- **Videos:** metadata (title, description, tags, duration, upload time, language, creator), content (thumbnail, frames, audio, transcript), and aggregate stats (views, half-watch rate).
- **Interactions:** impressions, plays, watch durations, likes, shares, "not interested", each with user, video, timestamp, position on the page and request ID.
- **Context:** time of day, day of week, device, network type.

Interaction data comes in two kinds. Implicit feedback is what users do: plays, watch time, skips. It is plentiful, available for every user and free, but noisy: a long watch may be a video left playing. Explicit feedback is what users say: likes, ratings, survey answers, "not interested". It is closer to intent but sparse and skewed toward people who bother to give it. Most production recommenders train mostly on implicit signals and use explicit ones as extra labels, as counter-metrics, or to check that the implicit label means what you think.

It also helps to name the data types, because they decide the processing in [Part 5](/posts/ml-system-design/mlsd-5-features). Structured data is numerical (discrete counts like number of likes, continuous values like watch fraction) or categorical (nominal, such as country, with no order; ordinal, such as an age band, with an order). Unstructured data (thumbnails, frames, audio, titles) needs an encoder before a model can use it.

Then size it. With about 100M daily users each seeing, say, fifty homepage impressions a day, that is on the order of five billion impressions per day (illustrative). At a 5% half-watch rate, a couple of hundred million positives per day. Volume is not the constraint here; quality and coverage are. Logs land in a data lake or warehouse, partitioned by date, with retention limits set by privacy policy.

## Natural labels and the missing negatives

Our label is natural: it comes from user behaviour, with no annotation. An impression followed by watching at least 50% is a positive. Natural labels are the main reason recommenders are practical: millions of fresh labels a day, at no cost.

They have two catches. The first is label delay. Whether a user will watch half of a 40-minute video isn't known until 20 minutes have passed, and they might come back to it tomorrow. So the pipeline waits for an attribution window (for example, a few hours) before finalising a label, and accepts that a few late positives will be counted as negatives.

The second is negatives. What counts as a negative depends on what you logged and which stage you're training.

```mermaid
flowchart TB
  NEG["Where negatives come from"] --> A["Shown, not watched<br/>impression logged"]
  NEG --> B["Never shown<br/>no evidence at all"]
  A --> A1["Ranker training<br/>use as real negatives"]
  B --> B1["Retrieval training<br/>sample as negatives"]
  B1 --> R["Random from catalogue"]
  B1 --> IB["In-batch negatives"]
  B1 --> H["Hard negatives<br/>similar but not watched"]
```

*Shown-but-not-watched is a real, if noisy, negative. Never-shown is not evidence of anything, so it has to be sampled and corrected.*

For the ranker, impressions without a half-watch are decent negatives, provided impressions are logged reliably. Even so, they're noisy: a user may have scrolled past without looking, which is why some teams only count impressions that were on screen for at least a second or so.

For candidate generation, the model has to tell the user's videos apart from the whole catalogue, most of which was never shown to them. Not having watched a video is not the same as not wanting it. The standard answer is negative sampling: pair each positive with videos drawn at random from the catalogue, or reuse the other positives in the same training batch as negatives (in-batch negatives, which are cheap). Both over-sample popular videos as negatives, because popular videos appear more often, so a correction is applied: each sampled negative is reweighted by how likely it was to be sampled, a form of importance sampling. Hard negatives, videos similar to the positive that the user didn't watch, teach finer distinctions but can include videos the user would have liked.

## When natural labels aren't enough

The homepage has plenty of behaviour labels. Some parts of the system don't: "is this video safe for a child account", "is this thumbnail misleading", "how good was this recommendation, really". Those need other sources, each with a cost.

| Method | How it works | Cost and noise | Where it fits here |
|---|---|---|---|
| Human annotation | Trained raters label examples | Expensive, slow, privacy limits on what raters may see | Policy labels, recommendation quality ratings for evaluation |
| Weak supervision | Heuristic rules, keyword lists or other models vote on a label | Cheap and adaptable, noisy | Bootstrapping topic or content-type labels |
| Semi-supervised | A model trained on a small labelled set labels the rest; keep confident labels | Cheap, can reinforce its own mistakes | Extending a small rated set to the catalogue |
| Transfer learning | Pretrain on large cheap data, fine-tune or use embeddings | Pretraining is costly but often already done | Thumbnail, title and transcript encoders |
| Active learning | Send raters the examples the model is least sure about | Fewer labels for the same gain, needs a labelling loop | Policy classifiers, borderline content |

*Each method trades label cost against label noise. For a recommender, behaviour labels carry the main model; these methods feed side models and evaluation.*

Transfer learning matters most for the main recommender. Nobody trains a thumbnail encoder from scratch on watch labels; a pretrained image or video model provides embeddings, and the recommender learns how to use them. That is also how brand-new videos get useful features before anyone watches them.

Data augmentation creates extra training examples by transforming existing ones: crops and colour changes for images, paraphrases for text. It's central for vision and less so for behaviour logs. The recommender versions are things like truncating or masking a user's watch history so the model learns to cope with short histories, which helps new users.

A trade-off that applies to all of these: labels you make yourself encode your assumptions. A weak-supervision rule for "cooking video" will miss whatever its author didn't think of, and a model trained on it inherits the gap.

## The data generation pipeline

Training rows don't exist in the logs. They are assembled by a pipeline that runs every few hours or daily.

```mermaid
flowchart LR
  subgraph IN["Ingest"]
    direction TB
    S["Event stream<br/>impressions, plays"] 
    B["Batch tables<br/>users, videos"]
  end
  IN --> FG["Feature generation<br/>and transforms"]
  IN --> LG["Label generation<br/>half-watch, after window"]
  FG --> JN["Joiner<br/>point-in-time on<br/>request ID and time"]
  LG --> JN
  JN --> OUT[("Training rows<br/>features, label, weight")]
```

*Ingest, features, labels, join. The joiner is where most silent bugs live, because it decides which feature values a training row sees.*

- **Ingest:** a streaming path for events and a batch path for slower tables. Deduplicate events, drop bot traffic, and handle client clocks that disagree.
- **Feature generation:** compute features per actor and transform them (normalise, bucket, look up embeddings). Part 5 covers what and how.
- **Label generation:** for each impression, wait out the attribution window, then compute the half-watch label and any extra labels (like, hide).
- **Joiner:** attach to each impression the features as they were at the moment of the impression, plus its label.

That "as they were" is the important part. If the joiner uses today's video statistics for an impression from last week, the features include information from after the impression, and the model learns from the future (label leakage). It will look great offline and disappoint online. A point-in-time join, reading each feature as of the impression timestamp, or simply logging the features the ranker actually used at serving time, prevents it. Logging served features is more expensive but also removes most training-serving skew.

## Exposure bias, position bias and the feedback loop

Back to the cooking video. Two biases are built into logged data, and both come from the system itself.

Exposure bias (also called selection bias) means the logs only contain outcomes for videos the old model chose to show. Whole regions of the catalogue have no labels, and the new model can't learn they're good. Position bias means that, among shown videos, those placed higher are watched more because they're higher. A rank-1 video's half-watch label is partly a vote for rank 1.

```mermaid
flowchart LR
  A["Model favours<br/>popular videos"] --> B["Popular videos<br/>shown more, higher"]
  B --> C["More positives<br/>for popular videos"]
  C --> D["Retrained model<br/>favours them more"]
  D --> A
```

*A feedback loop. Without intervention, the system becomes more confident about what it already shows and stays ignorant about everything else.*

The usual fixes, and what each costs:

- **Exploration traffic:** serve a small share of impressions with some randomisation, for example swapping one slot for a random eligible candidate. This gives labels for videos the model wouldn't pick. It costs some engagement on that traffic, so it's kept small.
- **Inverse propensity weighting:** log the probability that each video was shown (its propensity) and weight training examples by its inverse, so rarely shown videos count more. It's unbiased in theory but high-variance when propensities are tiny, so weights are usually clipped.
- **Position as a training feature:** include rank position as an input during training so the model can attribute part of each label to position, then set it to a fixed value at serving time. Simple and widely used, though it assumes the position effect is separable from relevance.
- **Freshness boosts:** give new uploads guaranteed impressions through a trending or new-content source, as described in [Part 3](/posts/ml-system-design/mlsd-3-architecture).

None of these removes the bias completely. They reduce it enough that the model keeps learning about the parts of the catalogue it doesn't show. This bias is also the main reason offline metrics can mislead ([Part 2](/posts/ml-system-design/mlsd-2-metrics)), and it is worth monitoring over time ([Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring)) as a narrowing of what gets recommended.

## In an interview

**Is "not clicked" a negative?** For the ranker, a logged impression without a half-watch is a noisy negative. For retrieval, unseen videos aren't negatives; sample them and correct for popularity.

**How do you avoid label leakage?** Point-in-time joins, or log the features the model used at serving time, and split train and test by time.

**How do you break the feedback loop?** A small exploration slice, propensity logging with clipped inverse weights, and a guaranteed path to impressions for new videos.

**You have no labels for a policy classifier. What now?** Weak supervision to bootstrap, a pretrained encoder, then active learning to spend rater time on the uncertain cases.

## What I'd remember

**Logs are produced by the model they will train.** Say this before the interviewer does, and say what you'd add: exploration, propensities, freshness.

**Shown-and-ignored is a noisy negative; never-shown is no evidence.** Ranker training uses the first, retrieval samples the second and corrects for popularity.

**Labels arrive late.** Wait out an attribution window, and accept a few mislabelled late positives.

**The joiner is where leakage happens.** Read features as of the impression time, or log what was served.

**Behaviour labels carry the main model; other label sources feed side models and evaluation.** Pick annotation, weak supervision or active learning by how much noise you can afford.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
