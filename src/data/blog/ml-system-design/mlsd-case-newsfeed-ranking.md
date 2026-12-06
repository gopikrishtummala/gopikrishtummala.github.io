---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:05:00Z
title: "ML System Design Case Study: Design a Social Newsfeed"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - recommender-systems
  - ranking
description: "How to design the ranked feed of a social app: a candidate pool from connections and suggestions, one multi-task model that predicts several reactions, a weighted score that turns them into a single ranking, and the freshness, diversity, integrity and position-bias rules that sit around the model."
track: ML System Design
series_id: mlsd-case-studies
series_order: 5
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*A newsfeed ranker predicts several reactions at once and then multiplies them by weights that someone chose, and most of the interesting design lives in that choice.*

---

A user opens a social app on the train. Since their last visit, their friends, the groups they joined and the pages they follow have produced a few thousand new posts between them. The screen fits about five. Whatever the app shows in those first five slots decides whether the user scrolls on or closes the app, and whether they come back tomorrow.

"Design the newsfeed" sounds like the video recommendation question with a different coat of paint, and the skeleton is the same: a funnel, a ranker, a re-ranker. Two things make it its own problem. First, there is no single label. A user can click, like, comment, share, hide or scroll past, and those reactions mean very different things. Second, the inventory is social. Most candidates come from people the user chose to connect with, the content is minutes old, and some of it is harmful in ways a model trained on engagement will happily reward.

This post walks the [formula](/posts/ml-system-design/ml-system-design-formula) in compressed form for one running example: the home feed of a large social app, with on the order of a billion daily users (illustrative), a few app opens per user per day, and roughly 200 ms to assemble a page of ranked posts.

## The idea in one picture

```mermaid
flowchart TB
  A["Posts from connections<br/>friends, groups, pages"] --> C["Candidate pool<br/>~thousands, unseen, recent"]
  B["Suggested content<br/>retrieved by embeddings"] --> C
  C --> I["Integrity filters<br/>policy, spam, blocked authors"]
  I --> R["Multi-task ranker<br/>p click, p like, p comment,<br/>p share, p hide"]
  R --> S["Weighted score<br/>one number per post"]
  S --> RR["Re-ranker<br/>freshness, diversity, ads slots"]
  RR --> F["Feed page<br/>~10 to 20 posts"]
```

*The model does not produce the ranking directly. It produces a vector of reaction probabilities, a hand-tuned weighted sum turns that vector into a score, and rules after the score shape the final page. Each of those three layers is a separate design decision.*

## Framing: what "engaging" should mean

The business goal is engagement, but "engagement" is a family of behaviours, and they are not equally valuable. A click is cheap and plentiful. A comment or a share is rare and signals much stronger interest. A hide is rare and signals the opposite. If you train on clicks alone you get a lot of data and a feed full of bait. If you train on shares alone you get a strong signal and too few positives to learn from.

The standard answer is to predict each reaction separately and combine them afterwards. The ML objective becomes: given a user and a candidate post, predict the probability of each reaction type, then rank by a weighted sum.

$$
\text{score}(u, p) = \sum_{k} w_k \cdot P(\text{reaction}_k \mid u, p)
$$

In words, each predicted reaction contributes in proportion to how much the product values it. A share might be worth several likes, and a hide gets a negative weight so that posts likely to annoy the user sink. Meta has described its feed in roughly these terms publicly: many predicted actions, combined with weights into a single value per post.

That framing changes what you say in the metrics step. Offline, each head is a binary classifier, so you report per-head ROC AUC and, because the heads get added together, per-head calibration (whether a predicted 5% actually happens about 5% of the time). Offline ranking quality of the combined score can be checked with nDCG against logged sessions, but treat it as a sanity check. Online, the primary metric is usually something like daily active users or sessions per user, with reaction rates (likes, comments, shares per impression) and time spent as secondary metrics, and hide rate, report rate and survey-based satisfaction as guardrails. [Part 2](/posts/ml-system-design/mlsd-2-metrics) covers the gap between offline and online metrics in general.

The weights are the part people skip. They are not learned by the ranker. They encode a product position (how much is a comment worth compared with a like?), and they are tuned through online experiments. When you say this out loud, you've shown you understand that the model answers "what will happen" and the weights answer "what do we want."

## Building one model for many reactions

You could train five independent classifiers, one per reaction. That is easy to reason about and expensive to run: five feature pipelines, five models to retrain and monitor, and the rare reactions (shares, hides) each learning from scratch on little data.

**A multi-task network shares what the reactions have in common.** The bottom of the network turns user, post, author and context features into a shared representation. Small task-specific heads on top each predict one reaction. The shared layers learn from every reaction, so the share head benefits from the millions of clicks that taught the network what this user tends to care about.

```mermaid
flowchart TB
  U["User features<br/>history, demographics"] --> SH["Shared layers"]
  P["Post features<br/>text, image, age, counts"] --> SH
  A["User and author affinity<br/>past reactions to author"] --> SH
  X["Context<br/>device, time of day"] --> SH
  SH --> H1["Click head"]
  SH --> H2["Like head"]
  SH --> H3["Comment head"]
  SH --> H4["Share head"]
  SH --> H5["Hide head"]
  SH --> H6["Dwell time head<br/>regression"]
```

*One shared trunk, one head per reaction. The loss is the sum of the per-head losses, cross-entropy for the binary heads and a regression loss for dwell time. The cost of sharing is that tasks can pull the trunk in opposite directions, which is what mixture-of-experts variants such as MMoE (Ma et al., KDD 2018) try to soften.*

The dwell-time head deserves a sentence. Many users rarely like or comment on anything. For them every explicit head predicts tiny probabilities and the ranking collapses into noise. Time spent on a post (or a "skipped" label for posts scrolled past in under a second or two) is an implicit signal that every user produces, and it gives the ranker something to work with for passive users.

**Data and labels.** Every impression becomes a training row, with one label per head: did the user click, like, comment, share, hide, and how long did they stay. Positives for rare heads are scarce, so negatives are usually downsampled, and the predictions have to be corrected for that sampling before they're used in the weighted sum (otherwise every head is inflated by a different factor and the weights stop meaning what you think). [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels) covers sampling and the correction.

**Features.** The feature that matters most in a social feed is the user's affinity with the author: how often this user reacted to this author's posts, whether they message each other, whether the author is a close friend or a page they followed once. Then post content (text through a pretrained language model, images through a pretrained vision encoder), post age, and the engagement the post has already collected. That last group is computed by a streaming pipeline, because a post's like count five minutes after publishing is very different from its count an hour later. [Part 5](/posts/ml-system-design/mlsd-5-features) covers representation choices.

The limit here is honest: everything this model learns comes from impressions the previous feed chose to show. Posts that never got shown never got labels. That loop is the subject of the section after next.

## Running it: candidates, rules and freshness

**Candidate generation is mostly not ML.** For the connection part of the pool, you fetch recent posts from the user's friends, groups and followed pages that the user hasn't seen, within some time window. The hard part is fan-out (a celebrity's post has to reach millions of feeds), which is a systems problem: precompute feeds for ordinary authors at write time, and merge high-follower authors in at read time. Suggested content, from accounts the user doesn't follow, comes from an embedding-based retrieval stage much like the one in the [video recommendation case](/posts/ml-system-design/mlsd-case-video-recommendation).

**Integrity filters run before ranking.** Posts that violate policy, come from blocked or muted authors, or are flagged as spam or misinformation are removed or demoted before the ranker sees them. Running them early is cheaper and safer than relying on the ranker to push them down, because an engagement model has every reason to rank outrage highly. The classifiers behind those filters are their own design problem, covered in the [harmful content case](/posts/ml-system-design/mlsd-case-harmful-content).

**The re-ranker turns a sorted list into a page.** Sorting by score alone produces pages that are technically optimal and unpleasant to read: four posts from the same chatty friend in a row, or three reshares of the same viral video.

```mermaid
flowchart LR
  S["Scored posts"] --> D["Diversity<br/>cap posts per author,<br/>dedupe reshares"]
  D --> FR["Freshness<br/>boost recent,<br/>decay older posts"]
  FR --> SL["Slotting<br/>ads, suggested posts,<br/>at fixed positions"]
  SL --> F["Final page"]
```

*Rules after the model. None of them is learned end to end, and that's fine: they are easy to explain, easy to change, and they protect the page from a ranker that only sees one post at a time.*

Freshness gets special treatment because a feed is a news product. A good post from yesterday may still be worth showing, but a mediocre one from a week ago almost never is. Post age goes into the model as a feature, and a time decay is usually applied on top, because the model alone tends to under-weight recency for posts with a strong engagement history.

**Serving.** The 200 ms budget covers candidate fetch, feature lookup, ranking a few thousand candidates and re-ranking. Static features (user profile, author embeddings) come from a feature store refreshed in batch; dynamic ones (counts in the last hour) come from a streaming store. Ranking a few thousand posts with a mid-sized network is feasible within budget on CPUs or GPUs, but it's the stage you would split into a light first ranker and a heavy second one if the pool grows. [Part 7](/posts/ml-system-design/mlsd-7-serving) covers the serving patterns.

**Updates.** Content and interests change by the hour, so the ranker is retrained or fine-tuned often, daily at least, on fresh impressions. Watch for catastrophic forgetting (the model losing patterns it learned earlier, such as seasonal behaviour) when you fine-tune only on recent data; mixing in a sample of older data is the simple fix.

## Where this question bends the formula

Three things make the newsfeed different from a generic recommender.

**The objective is a policy, not a model output.** The weights in the score formula encode what the company values. A feed tuned only for clicks and comments drifts towards outrage and bait, because those reliably produce reactions. Most real feeds add negative weights for hides and reports, add survey-based signals ("was this worth your time?"), and demote content classes that integrity teams flag. In an interview, saying who owns the weights and how they're tested is part of the design.

**Position bias contaminates every label.** Users react far more to the first few posts than to the twentieth, whatever their quality. If you train on raw impressions, the model learns "posts the old ranker put on top get reactions" and keeps doing what it did. Common mitigations: feed the position into the model as a feature during training and set it to a fixed value at serving time, so the model learns how much position explains and then ignores it; or train a small separate tower that absorbs position effects. A small amount of randomisation in a slice of traffic also gives you cleaner data to measure the bias.

```mermaid
flowchart LR
  T["Training"] --> PF["Position is a feature<br/>model learns its effect"]
  PF --> SV["Serving"]
  SV --> FX["Position set to a<br/>fixed value for all posts"]
  FX --> RK["Ranking reflects content,<br/>not old slot"]
```

*Position as a training-only feature. The model attributes part of each reaction to the slot it was shown in, and at serving time that part is held constant so it can't drive the ranking.*

**The feed changes its own future data.** A feed that over-promotes one friend's posts produces more reactions to that friend, which teaches the next model to promote them more. Viral posts compound the same way. Diversity caps, exploration slots for less-shown authors, and monitoring the concentration of impressions across authors keep the loop in check. [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) covers feedback loops and drift.

Cold start is milder here than in most recommenders. A new user who connects with a few friends immediately has a candidate pool. The weak point is a new user with no connections, where the feed falls back to popular and suggested content until the multi-task model has a few sessions of history to work with.

## In an interview

**Why not one model trained on a single combined label?** Because you'd bake today's weights into the training data. With separate heads, product can retune the weights in an experiment without retraining.

**How do you set the weights?** Start from a rough value per reaction (rarer, more effortful reactions weigh more), then tune with online experiments against the long-term metric, such as sessions per user, with guardrails on hides and reports.

**Why does calibration matter if you only sort?** Because the score is a sum across heads. If the share head is twice as overconfident as the like head, the weights no longer mean what anyone thinks they mean.

**How would you handle a celebrity post?** Merge it in at read time instead of writing it into millions of precomputed feeds, and let the ranker treat it like any other candidate.

## What I'd remember

**Predict reactions, then choose weights.** The model says what will happen; the weights say what the product wants. Keep them separate so you can change one without the other.

**Use one multi-task model, with an implicit-signal head.** Shared layers let rare reactions borrow from common ones, and dwell time keeps passive users from becoming noise.

**Filter before you rank.** Integrity checks belong before the engagement model, which would otherwise reward exactly the content you're trying to remove.

**Position bias is in every label.** Model it during training and neutralise it at serving, or the new ranker will just copy the old one.

**The re-ranker is where the page gets readable.** Diversity, freshness and slotting rules are simple, visible and easy to change, which is why they stay rules.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
