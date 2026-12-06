---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:01:00Z
title: "ML System Design Case Study: Design a Video Recommendation System"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - recommender-systems
description: "A YouTube or Netflix style video recommender, past the basics: content-based versus collaborative versus hybrid, several candidate sources, two-tower retrieval with in-batch negatives and sampling correction, what the ranker should optimise, re-ranking rules, cold start, exploration, and position and selection bias."
track: ML System Design
series_id: mlsd-case-studies
series_order: 1
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*The homepage video recommender from the formula series, taken one level deeper: where candidates come from, how the retrieval model is trained, what the ranker should optimise, and the biases that come from learning only on what you showed.*

---

A new show lands on the platform on Friday. By Sunday it has two million views, and the recommender still barely shows it, because its embedding was trained on Thursday's logs. Meanwhile a user who watched one cooking video last month gets a homepage that is wall-to-wall cooking. And the ranking team's offline nDCG went up last quarter while watch time per session went down.

None of these are failures of the basic funnel. They are what happens after the basic funnel works. The [formula series](/posts/ml-system-design/ml-system-design-formula) already uses this system as its running example, so the assumptions are fixed: about 100 million videos, 100 million daily users, a 200 ms page budget, a label of "watched at least half of the video" after an impression, and a funnel of candidate generation (~1,000), ranking (~100) and re-ranking (~20 shown). This post doesn't repeat [framing](/posts/ml-system-design/mlsd-1-problem-framing), [metrics](/posts/ml-system-design/mlsd-2-metrics) or [the funnel](/posts/ml-system-design/mlsd-3-architecture). It goes into the decisions an interviewer probes once you've drawn the boxes.

## The idea in one picture

```mermaid
flowchart TB
  U["User and context"] --> S1["Two-tower retrieval<br/>personal relevance"]
  U --> S2["Item-to-item<br/>from recent watches"]
  U --> S3["Trending and popular<br/>by region"]
  U --> S4["Fresh uploads<br/>exploration pool"]
  S1 --> M["Merge and dedupe<br/>~1,000 candidates"]
  S2 --> M
  S3 --> M
  S4 --> M
  M --> R["Multi-task ranker<br/>several heads, one score"]
  R -->|"~100"| RR["Re-ranker<br/>policy, diversity, freshness"]
  RR -->|"~20"| H["Homepage"]
```

*Real recommenders are not one model but several candidate sources feeding one ranker. Each source covers a weakness of the others: the two-tower model finds personal matches, item-to-item catches what you're into right now, trending covers new users and news, and the fresh pool gives new videos a chance to collect data.*

## Content-based, collaborative, or both

There are two families of signal, and the choice between them is really a choice of which cold start you can tolerate.

Content-based filtering recommends videos that resemble what the user liked, using what the videos are: titles, descriptions, tags, thumbnails, audio and frames run through pretrained encoders. It works for a video uploaded a minute ago, because it needs no interaction history for the item. It is weak in two ways. It can only recommend more of the same, and similarity in content is a poor proxy for taste (two cooking videos can look alike and appeal to entirely different people).

Collaborative filtering learns from behaviour alone: people who watched what you watched also watched this. It needs no understanding of content and finds surprising links that content never would, like a documentary about chess and a thriller about a heist that share an audience. Its weakness is the mirror image. A new video has no co-watches, so it can't be recommended, and a new user has no history, so there's nothing to compare against.

```mermaid
quadrantChart
  title Which signal covers which case
  x-axis Little item history --> Rich item history
  y-axis Little user history --> Rich user history
  quadrant-1 Collaborative works well
  quadrant-2 Content features for the item
  quadrant-3 Popularity and onboarding
  quadrant-4 Profile features for the user
  Regular user and catalogue video: [0.85, 0.85]
  Regular user and new upload: [0.12, 0.8]
  New user and popular video: [0.8, 0.15]
  New user and new upload: [0.12, 0.12]
```

*Each family fails in a different corner. Hybrids exist so that no corner is empty.*

Production systems are hybrids, and the useful distinction is how they combine. A parallel hybrid runs both and merges the lists. A feature-level hybrid, which is what the two-tower model below is, feeds content features and ID embeddings into the same network, so the model leans on content when IDs are untrained and on IDs once data arrives. That second form is what I'd propose, and it's the reason the item tower should take more than the video ID as input.

## Two-tower retrieval and how it is trained

The two-tower model has a user tower and a video tower, each producing an embedding, and scores a pair by their dot product. Because the video tower doesn't see the user, all 100 million video embeddings can be computed offline and loaded into an [ANN index](/posts/ml-system-design/mlsd-7-serving). At request time you run only the user tower and do one nearest-neighbour lookup. Matrix factorization is the special case where each tower is a lookup table; the towers earn their cost by accepting features, which is what lets them handle new users (profile, language, region) and new videos (content embeddings).

The interesting part is training. Treat retrieval as extreme classification: given the user, which of 100 million videos did they watch? A full softmax over the catalogue is far too expensive per example, so you approximate it. The common approach is in-batch negatives: in a batch of, say, 4,096 (user, watched video) pairs, each user's positive is scored against the other 4,095 videos in the batch as negatives. The cost is one matrix multiply, and the negatives are real videos people watch.

The catch is that popular videos appear in many batches, so they are used as negatives far more often than rare ones, and the model learns to push them down too hard. The fix, described by Yi et al. in their 2019 RecSys paper on sampling-bias-corrected retrieval at YouTube, is to subtract the log of each item's sampling probability from its logit:

$$
s(u, v) = \langle e_u, e_v \rangle - \log Q(v)
$$

In words: a video that shows up as a negative very often gets its score adjusted up before the softmax, so it isn't punished just for being popular. $Q(v)$ is estimated from how frequently the video appears in training batches.

In-batch negatives are easy negatives: mostly unrelated videos. Adding a few hard negatives (videos the user was shown and skipped, or close neighbours in embedding space) sharpens the model, but too many teach it to separate things that are genuinely similar. I'd mix a small fraction. The [models post](/posts/ml-system-design/mlsd-6-models-and-offline-eval) covers loss choices more generally.

Two details from Covington et al.'s [YouTube paper](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) are worth repeating because interviewers like them. Feed the user tower a summary of recent watches and searches (averaged embeddings, or a small sequence model) so it reflects this session. And add the example's age as a feature during training, then set it to zero at serving, which lets the model learn that fresh videos get a bump in watches without baking a stale snapshot into it.

## What the ranker should optimise

The ranker sees about a thousand candidates, so it can afford rich user-video cross features: how often this user finishes this channel's videos, how long since they last watched the creator, overlap between the video's topics and their recent history. The [features post](/posts/ml-system-design/mlsd-5-features) lists the toolkit. The bigger decision is the target.

| Objective | What it rewards | Where it goes wrong |
|---|---|---|
| P(click) | Attractive thumbnails and titles | Clickbait: users click, leave in ten seconds, and trust drops |
| P(watch at least half) | Videos people actually stay with | Favours short videos, where half is easy to reach |
| Expected watch time | Long sessions | Favours long videos and can crowd out quick, satisfying ones |
| Multi-task with weighted heads | A balance the product team chooses | Weights are a product decision that must be tuned online |

*Every single objective has a failure mode that someone will exploit or the model will drift into. The multi-task row is a way to make the trade-off explicit, not to escape it.*

The series label, watched at least half, is a reasonable start. Expected watch time is usually trained with weighted logistic regression: positives are weighted by how long they were watched, so the model's odds approximate expected watch time (Covington et al. use this trick). The multi-task version, close to what Zhao et al. describe in their 2019 paper on ranking what to watch next on YouTube, has a shared bottom and several heads: P(click), P(half-watch), expected watch time, P(like), P(dismiss). The final score is a weighted combination, for example a positive weight on watch time and like, a negative weight on dismiss. The heads learn from the same data, so rare signals like likes borrow strength from common ones like clicks.

The weights are not learned by the model. They encode what the product wants, and they are tuned through [A/B tests](/posts/ml-system-design/mlsd-8-online-testing) against session-level metrics. In an interview, say who owns them.

For architecture, a deep network with explicit feature crossing such as [DCN v2](https://arxiv.org/abs/2008.13535) or [Wide & Deep](https://arxiv.org/abs/1606.07792) is a sensible default, with a gradient-boosted tree model as the baseline it must beat.

## Re-ranking, cold start and exploration

The re-ranker is where rules live, and that is a feature, not a weakness. Policy filters (age restrictions, regional licensing, content flagged by a [harmful content classifier](/posts/ml-system-design/mlsd-case-harmful-content)) must be hard constraints that no score can override. Then come softer goals: drop near-duplicates and reuploads, limit any one channel to two or three slots, insert a fresh upload or two, and avoid a page that is all one topic. Diversity is commonly done with a greedy pass that penalises each item by its similarity to items already chosen. Each rule costs a little predicted engagement on that page; the bet is that it earns more over weeks.

Cold start has two sides. A new user has no history, but the user tower takes features that exist from the first request (region, language, device, time of day, sign-up answers), so it produces something better than global popularity. Trending-by-region candidates fill the rest, and the first few sessions are the most valuable data you'll ever get from that user.

A new video has no co-watches. Its content features give the item tower an embedding immediately, so it can be retrieved at all. But a decent embedding isn't enough, because the ranker has no engagement features for it, and it will lose to established videos every time. That is why the fresh-uploads candidate source exists. It guarantees each new video some impressions with a small slice of suitable users, and the outcomes become its first training data.

This is the exploration versus exploitation trade-off. Showing only what the model is confident about maximises today's watch time and starves the model of data about everything else, so its view of the world narrows. Some share of traffic, a few percent is a common illustrative figure, should go to items with uncertain scores. Bandit methods make this principled: Thompson sampling or upper confidence bounds favour items whose upper estimate is high, which naturally spends exploration on items that might be good, not on random ones. [Part 8](/posts/ml-system-design/mlsd-8-online-testing) covers bandits next to A/B tests.

```mermaid
flowchart LR
  M["Model ranks<br/>what it knows"] --> S["Shown items"]
  S --> L["Logged watches"]
  L --> T["Training data"]
  T --> M
  E["Exploration slots"] --> S
```

*The feedback loop. Without exploration, the model only learns about what it already chose to show. The exploration slots are the only way new information enters the loop.*

## Position and selection bias

Everything the model learns comes from the logs, and the logs are shaped by the previous model. Two biases matter most.

Position bias: items in the first row get watched more partly because they are in the first row. If you train on raw outcomes, the model learns "whatever was shown at the top is good", which reinforces the old ranking. A common fix is to add position as a feature during training and set it to a fixed value at serving, so the model attributes part of the outcome to placement. A shallow side-tower that predicts the position effect separately, added to the main logit in training and dropped at serving, does the same thing more cleanly; Zhao et al. use this. You can measure position bias directly with a small amount of randomised ordering, at a cost in engagement.

Selection bias: you only ever observe outcomes for videos you chose to show. The model never learns that a video it ranked low would have been loved, because nobody saw it. Exploration traffic helps, and inverse propensity weighting (weighting each logged example by one over the probability the old policy showed it) corrects the training objective, at the cost of higher variance. The [data and labels post](/posts/ml-system-design/mlsd-4-data-and-labels) treats both biases in general terms.

These biases also explain the opening puzzle about nDCG rising while watch time fell. Offline metrics are computed on logs from the old policy, so a new model that agrees with the old one scores well offline even when it is not better for users. Only an online test settles it.

## In an interview

**"Why not one model for everything?"** Latency. A model rich enough to rank well can't score 100 million videos in 200 ms. Two-tower retrieval exists because its item side can be precomputed.

**"How do you know retrieval is good?"** Recall@k on held-out watches, measured per candidate source, plus how much each source contributes to what the ranker finally shows.

**"Your recommendations became repetitive. Why?"** Probably a feedback loop plus missing diversity. Check exploration share, the per-channel cap, and whether the user embedding over-weights the last few watches.

**"How often do you retrain?"** The ranker daily or more often, since engagement shifts quickly; the item embeddings for new videos must refresh within hours, or new videos stay invisible. [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) covers the cadence.

## What I'd remember

**Several candidate sources, one ranker.** Each source covers a gap: personal relevance, current session, trending, fresh items.

**In-batch negatives need a popularity correction.** Otherwise popular videos are punished for being sampled often.

**The ranker's objective is a product decision.** Every single target has a failure mode; a weighted multi-task score makes the trade-off visible and tunable.

**New videos need guaranteed exposure.** A good content embedding gets them retrieved; only exploration traffic gets them the data to compete in ranking.

**The logs reflect the old model.** Correct for position, plan for selection bias, and trust online tests over offline gains.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
