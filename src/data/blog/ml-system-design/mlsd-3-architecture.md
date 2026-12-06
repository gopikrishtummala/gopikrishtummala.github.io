---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:03:00Z
title: "ML System Design, Part 3: Architecture and the Funnel"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - recommender-systems
description: "How to sketch the boxes of an ML system before choosing a model: the non-ML components around it, the candidate generators, ranker and re-ranker inside it, why a latency budget forces a funnel, how several candidate sources are merged, and how the offline training path and online serving path fit together."
track: ML System Design
series_id: mlsd-formula
series_order: 3
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 9
---

*By Gopi Krishna Tummala*

*Step three of the formula: draw the boxes, show why a latency budget turns one model into a funnel of several, and separate the path that trains models from the path that serves them.*

---

Here is the design that fails first. Take the best ranking model you can build, and for every homepage request, score all 100 million videos with it, then sort. Even at an optimistic one microsecond per video, that is about 100 seconds of compute per request (illustrative arithmetic). The page has about 200 ms. With roughly 100 million daily users opening the app several times a day, no amount of hardware closes a gap of three orders of magnitude.

So the architecture can't be "one model". It has to be a sequence of stages, each one cheaper per item than the next and each one looking at fewer items. Around those stages sit the parts that have nothing to do with ML but that every request depends on: the app server, the databases, the feature store, the logging pipeline.

This post sketches that architecture for the running homepage recommender, using the objective from [Part 1](/posts/ml-system-design/mlsd-1-problem-framing) (score videos by probability of a half-watch) and the metrics from [Part 2](/posts/ml-system-design/mlsd-2-metrics). In an interview, this is the step where you draw on the whiteboard before naming any model.

## The idea in one picture

```mermaid
flowchart TB
  U["User opens app"] --> APP["App server"]
  APP --> REC["Recommendation service"]
  REC --> CG["Candidate generators<br/>~1,000 videos"]
  CG --> RK["Ranker<br/>scores ~1,000, keeps ~100"]
  RK --> RR["Re-ranker<br/>rules, diversity, ~20 shown"]
  RR --> APP
  FS[("Feature store")] --> CG
  FS --> RK
  DB[("Video and user DBs")] --> RR
  APP --> LOG[("Event logs")]
  LOG --> TDG["Training data generator"]
  TDG --> TR["Model training"]
  TR -.->|"new models"| CG
  TR -.->|"new models"| RK
```

*The ML components are the middle column. Everything else (app server, stores, logs) is ordinary infrastructure, and the dotted lines are the slow loop that turns today's logs into tomorrow's models.*

## The non-ML components

It's tempting to draw only the models. The interviewer will usually want the rest, because most production failures happen in the plumbing. For our homepage, the non-ML parts are:

- **Client and app server:** receives the homepage request, handles authentication, calls the recommendation service, renders the result, and falls back to a cached or popular list if the service is slow.
- **Video metadata database:** titles, durations, upload times, languages, licensing regions, policy flags. The re-ranker reads policy and licensing from here.
- **User database:** profile, settings, account type (for example, a child account), subscriptions.
- **Feature store:** precomputed features keyed by user and video, such as a user's watch history embedding or a video's recent view counts. Low-latency reads at serving time, and the same values available for training. [Part 5](/posts/ml-system-design/mlsd-5-features) explains why that second property matters.
- **Event logging:** every impression, play, watch duration, like and "not interested", with a request ID so events can be joined to what was shown. This is where labels come from.
- **Caches:** precomputed candidate lists or embeddings, so repeat requests are cheap.

The trade-off to name here is coupling. The more features the ranker reads at request time, the more services sit on the critical path, and each one adds latency and a way to fail. A good design says what happens when the feature store is slow: serve with default features, or skip the ranker and return a cached list.

## The ML components

Inside the recommendation service there are three kinds of model, plus one component that never serves traffic.

**Candidate generators** narrow about 100 million videos to roughly a thousand. They must be cheap per item and favour recall: their job is to make sure the good videos are in the set, not to order them. The typical choice is a two-tower model, which learns separate embeddings for users and videos so that video embeddings can be precomputed and searched with approximate nearest-neighbour (ANN) search in a few milliseconds. Collaborative filtering and simple rules also work here.

**The ranker** scores each of the thousand candidates with the probability of a half-watch. It can afford a much heavier model, with cross features between user and video (how often this user watched this channel), because it only sees a thousand items. It optimises precision at the top.

**The re-ranker** turns a scored list into a page. It removes videos the user can't see (region licensing, child-safe mode, policy), removes duplicates and already-watched items, and enforces diversity so the top 20 aren't all from one creator. It may be pure rules or a small model. This is where business logic lives, kept separate so product changes don't require retraining the ranker.

**The training data generator** joins logged impressions with what happened afterward to produce labelled rows, and computes the features as they were at impression time. It runs offline and is the subject of [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels).

## Why the latency budget forces a funnel

The funnel is a budgeting device. Each stage sees fewer items, so it can spend more compute per item while keeping the total roughly constant.

| Stage | Items in | Items out | Typical model | Per-item cost | Optimises for |
|---|---|---|---|---|---|
| Candidate generation | ~100M | ~1,000 | Two-tower plus ANN, rules | Tiny; embeddings precomputed | Recall |
| Ranking | ~1,000 | ~100 | Deep network or GBDT with cross features | Moderate | Precision at the top |
| Re-ranking | ~100 | ~20 | Rules, small model | Small, but page-aware | Diversity, policy, freshness |

*Item counts follow the series' running example and are illustrative. The pattern is the point: compute per item rises as the number of items falls.*

A rough budget for the 200 ms page might look like this.

```mermaid
xychart-beta
  title "Illustrative latency budget for one homepage request"
  x-axis ["Network and app", "Feature fetch", "Candidate gen", "Ranking", "Re-ranking", "Headroom"]
  y-axis "Milliseconds" 0 --> 60
  bar [40, 20, 30, 50, 10, 50]
```

*Ranking gets the largest share of model time because it is the stage where quality is decided. Headroom covers the slow tail: a p99 budget, not an average.*

The funnel has a cost that's easy to miss. Errors compound in one direction. A great video that candidate generation drops can never be rescued by the ranker. And each stage is trained on data produced by the stages before it, so they can drift out of step: a ranker trained on last month's candidate sets may score a new generator's candidates poorly. This is why candidate generation is evaluated with recall@k, and why a change to one stage is tested end to end, not in isolation.

Some systems add a fourth stage, a light pre-ranker between retrieval and ranking, when candidate counts grow to tens of thousands. The principle is the same: insert a cheaper filter wherever the next stage can't afford all its inputs.

## Several candidate sources, merged

In practice, candidate generation is several generators running in parallel, each good at a different kind of video, with their outputs merged before ranking.

```mermaid
flowchart LR
  REQ["Request<br/>user and context"] --> A["Relevance<br/>two-tower, ANN"]
  REQ --> B["Popular<br/>in region"]
  REQ --> C["Trending<br/>last few hours"]
  REQ --> D["Subscriptions and<br/>continue watching"]
  A --> M["Merge, dedupe,<br/>per-source quotas"]
  B --> M
  C --> M
  D --> M
  M -->|"~1,000"| RK["Ranker"]
```

*Each source covers a blind spot of the others. The ranker then puts them on one common scale, the probability of a half-watch.*

The relevance generator personalises, but it learns from history, so it is weak on new videos and new users. Popularity covers new users with no history; it is the baseline from Part 1, now doing useful work. Trending catches what is happening right now, faster than a model retrained daily can. Subscriptions and "continue watching" are database lookups, but they are among the strongest signals a homepage has.

Merging needs care. Scores from different generators aren't comparable (a cosine similarity and a view count live on different scales), which is one reason the ranker exists. Per-source quotas, for example at least a few dozen slots for trending, stop one source from crowding out the rest. Duplicates appear when the same video comes from two sources; keep one copy, and keep a feature saying which sources produced it, since "recommended by three generators" is informative to the ranker.

The two classic families of recommender fit here as well. Content-based filtering recommends videos similar to ones the user liked, using video content and metadata; it handles brand-new videos but needs good content features and tends to stay within known tastes. Collaborative filtering uses patterns across users ("people who watched this also watched that"); it finds unexpected interests but can't place a video nobody has watched. A common hybrid, and the one this series uses, is sequential: collaborative-style retrieval feeds a ranker that uses content features, so new videos can still score well once they enter the candidate set through the content or trending paths.

## Modular design

Each stage in the funnel is a separate model, with its own owner, training schedule, metrics and deploy cycle. The interface between stages is just a list of video IDs with optional scores and source tags.

That modularity is a real advantage. You can add a new candidate generator without retraining the ranker. You can change the re-ranker's diversity rule the same day a product manager asks for it. You can A/B test one stage while holding the others fixed. When something breaks, you can see which stage dropped the good video.

The cost is that nobody optimises the whole. Each stage hits its own metric, and the sum can still be a worse page, as Part 2's section on page effects noted. Someone has to own end-to-end metrics and run the full funnel in experiments. It is the usual microservices bargain, applied to models.

## The offline path and the online path

The last thing to draw is the split between the path that serves a request in milliseconds and the path that builds models over hours or days.

```mermaid
flowchart TB
  subgraph ONLINE["Online path: per request, milliseconds"]
    direction LR
    Q["Request"] --> F["Fetch features"] --> CG2["Retrieve"] --> RK2["Rank"] --> RR2["Re-rank"] --> RESP["Response"]
  end
  subgraph OFFLINE["Offline path: hours to days"]
    direction LR
    L["Logs"] --> J["Join labels<br/>and features"] --> T["Train"] --> E["Evaluate"] --> P["Publish model<br/>and embeddings"]
  end
  RESP -->|"impressions, watches"| L
  P -->|"models, ANN index,<br/>feature values"| F
```

*The two paths meet in two places: logs flow from serving into training, and models, indexes and features flow back. Most subtle bugs live at those two joints.*

The online path cares about latency, availability and graceful degradation. The offline path cares about correctness and reproducibility: that a training row reflects exactly what was known at the moment of the impression. Some work moves between them depending on the budget. Video embeddings are computed offline and loaded into the ANN index; the user embedding might be computed per request so it reflects what the user watched a minute ago. [Part 7](/posts/ml-system-design/mlsd-7-serving) covers the choice between batch and online prediction in detail, and [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) the retraining loop.

There is also a slower third loop sitting across both: the model's outputs decide what gets logged, which decides what the next model learns. That feedback loop is the main theme of Part 4.

## In an interview

**Why not use the ranker for retrieval?** It needs user-video cross features, so it can't use precomputed video embeddings. Scoring 100M videos per request is far beyond the budget.

**What happens if the ranker times out?** Return the merged candidates ordered by a cheap score, or a cached homepage for that user. Log the fallback so it shows up in monitoring.

**How do you add a new video so it can be recommended today?** Compute its content embedding at upload, add it to the ANN index, and let a freshness or trending source give it some impressions to learn from.

**Where do policy filters go?** As early as cheaply possible (filter in retrieval when you can), and enforced again in the re-ranker as a hard rule.

## What I'd remember

**The funnel is a latency budget, drawn as boxes.** Compute per item rises as item count falls, so total cost stays within about 200 ms.

**Retrieval favours recall, ranking favours precision, re-ranking owns the page.** Each stage has a different job and a different metric.

**Use several candidate sources.** Relevance, popularity, trending and subscriptions each cover a blind spot; the ranker puts them on one scale.

**Draw the non-ML parts.** App server, feature store, databases and logging are where requests actually fail, and where labels come from.

**Two paths, two joints.** Logs flow from serving to training and models flow back; keep both joints consistent.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
