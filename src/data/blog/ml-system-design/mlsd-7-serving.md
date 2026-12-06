---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:07:00Z
title: "ML System Design, Part 7: Serving Predictions Within a Latency Budget"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - model-serving
  - recommender-systems
description: "How a trained model becomes a service that answers in milliseconds: tracing one homepage request with a latency budget per stage, choosing batch, online or hybrid prediction, approximate nearest-neighbour search and its recall-latency trade-off, caching, feature fetching, and when to move the model onto the device."
track: ML System Design
series_id: mlsd-formula
series_order: 7
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*How a trained recommender answers a homepage request in under 200 ms, and which parts of that work can be done before the request arrives.*

---

A user opens the app on a train. The homepage has about 200 ms to show twenty videos before it feels slow, and part of that is spent on the network before the request even reaches the servers. Somewhere in that window the system has to work out who this person is, find a thousand plausible videos among 100 million, score each one with a model that reads dozens of features, apply the business rules, and send back a list.

The models from [Part 6](/posts/ml-system-design/mlsd-6-models-and-offline-eval) were judged on accuracy. Step 7 judges them on a different question: can this run, at this scale, inside this budget, every time? Many good offline models fail it. The usual answer is not a faster model but a better split of the work, deciding what runs per request and what can be computed ahead of time.

This post traces one request through the homepage recommender, then looks at the main decisions along the way: batch versus online prediction, approximate nearest-neighbour search, caching and feature fetching, and when a model belongs on the phone instead of the server.

## The idea in one picture

```mermaid
sequenceDiagram
  participant App
  participant Rec as Recommendation service
  participant FS as Feature store
  participant ANN as ANN index
  participant Rank as Ranker
  App->>Rec: homepage request
  Rec->>FS: user features, about 10 ms
  Rec->>Rec: user tower, about 5 ms
  Rec->>ANN: nearest 1,000 videos, about 10 ms
  Rec->>FS: video and cross features, about 20 ms
  Rec->>Rank: score 1,000 candidates, about 50 ms
  Rec->>Rec: re-rank to 20, about 10 ms
  Rec-->>App: 20 videos
```

*One request, end to end. The numbers are an illustrative budget, not measurements; what matters is that ranking and feature fetching take most of it, and that everything not on this path was computed earlier.*

## A latency budget for one request

Writing a budget per stage is the fastest way to show an interviewer that the design can run. Start from the page budget, subtract what you don't control, and divide the rest.

| Stage | What happens | Illustrative budget | What makes it cheap |
|---|---|---|---|
| Network and gateway | Phone to data centre and back, auth, routing | 40 to 60 ms | Nearby edge servers; little you can do in the model |
| User features | Look up profile, recent watches, aggregates | about 10 ms | Precomputed in a key-value feature store |
| User tower | One forward pass for one user | about 5 ms | Small network, CPU is fine |
| Candidate retrieval | Nearest neighbours of the user vector, plus other sources | about 10 ms | Approximate search over precomputed video vectors |
| Ranking features | Fetch features for 1,000 videos and the user-video pairs | about 20 ms | Batched lookups, cached video features |
| Ranking | Score 1,000 candidates | about 50 ms | Batched inference, GPU or optimised CPU |
| Re-ranking | Filters, diversity, freshness | about 10 ms | Rules and small models |
| Slack | Retries, slow tail requests | the rest | |

*Budgets are rough and vary by system; the shape is typical. Tail latency (the slowest 1% of requests, p99) is what users notice, so budget for p99, not the average.*

Two things stand out. First, the stages are sequential, so any one of them blowing its budget blows the page. Second, feature fetching is a large share. A ranker that reads 200 features for 1,000 candidates is asking for 200,000 values per request, which is why features are grouped per entity and fetched in one batched call rather than one at a time. When a lookup times out, the service should fall back to a default value and log it, not fail the request; a recommendation with one stale feature is better than a blank homepage. Candidate generation usually also runs several sources in parallel (two-tower neighbours, recent channels, trending in the region) and merges them, which costs little extra latency because they overlap.

The honest limit of a budget like this is that it describes the happy path. Garbage-collection pauses, a cold cache after a deploy or a hot shard can each add tens of milliseconds, which is why the slack row exists.

## Batch, online, or both

There are two ways to produce a prediction, and most real systems mix them.

Batch prediction runs the model periodically, say nightly, for every user or every item, and stores the results. At request time the service only reads a table. It gives high throughput and trivially low serving latency, and lets you use a large model, because nobody is waiting. The cost is staleness and waste. Recommendations computed last night don't know the user just watched three cooking videos, and you pay to compute lists for users who never open the app.

Online prediction runs the model when the request arrives, using the latest context. It reacts to the current session and only computes what is needed. The cost is that every model on the path must fit the latency budget, and the serving fleet must handle peak traffic rather than an evenly spread nightly job.

```mermaid
flowchart TB
  subgraph Offline["Ahead of time"]
    direction LR
    A["Video tower<br/>all 100M videos"] --> B["ANN index"]
    C["Daily user aggregates"] --> D["Feature store"]
    E["Batch candidate lists<br/>for active users"] --> F["Cache"]
  end
  subgraph Online["Per request"]
    direction LR
    G["User tower<br/>with session context"] --> H["ANN lookup"] --> I["Ranker"] --> J["Re-ranker"]
  end
  B --> H
  D --> G
  D --> I
  F -.->|"fallback"| J
```

*The hybrid used by most large recommenders. Anything that depends only on the video, or changes slowly, is computed ahead of time; anything that depends on the current session runs per request. Precomputed lists double as a fallback when the online path is slow.*

For the homepage the split falls out of the funnel. Video embeddings change only when the video tower is retrained, so they are computed in batch and loaded into the index. User aggregates (watch counts by category over 30 days) are refreshed daily or hourly. The user tower, retrieval, ranking and re-ranking run online, because the most valuable signal is what the user did in the last few minutes.

A useful middle ground when online is too expensive: compute batch predictions for active users only, and run online prediction for everyone else or for sessions with fresh activity.

## Finding a thousand neighbours among 100 million

Retrieval asks for the 1,000 video vectors with the highest dot product against the user vector. Exact search compares against all 100 million, which at, say, 128 floats each is about 50 GB of vectors to scan per request. That doesn't fit the 10 ms budget. **Approximate nearest-neighbour (ANN) search** gives up a little recall, missing some true neighbours, in exchange for orders of magnitude less work.

Every ANN method does the same thing in a different way: it organises the vectors ahead of time so a query only has to look at a small, promising subset.

- Tree-based methods split the space recursively, like a k-d tree or a forest of random projection trees (the approach of Spotify's Annoy library). They work well in low dimensions and degrade as dimensions grow.
- Locality-sensitive hashing (LSH) uses hash functions that send nearby vectors to the same bucket with high probability. It has clean theoretical guarantees but usually needs many hash tables to reach good recall.
- Clustering, or inverted file (IVF), runs k-means over the vectors, stores each vector under its nearest centroid, and at query time searches only the few closest clusters. The number of clusters probed is the recall-latency dial.
- Graph-based methods such as [HNSW](https://arxiv.org/abs/1603.09320) link each vector to its near neighbours in a layered graph, then answer a query by greedy walks from coarse layers to fine ones. They give some of the best recall at a given latency, at the cost of memory for the graph and slower index builds.
- Product quantization (PQ) is a compression method that pairs with the others. It splits each vector into chunks and replaces each chunk with the ID of its nearest code, so a 512-byte vector might become tens of bytes. Distances are approximated from lookup tables. IVF combined with PQ is the classic way to fit a billion vectors in memory.

```mermaid
flowchart LR
  Q["User vector"] --> C["Find nearest<br/>16 of 10,000 clusters"]
  C --> S["Scan vectors in<br/>those clusters only"]
  S --> P["Approximate distances<br/>from PQ codes"]
  P --> R["Re-score top few thousand<br/>with full vectors"]
  R --> O["Top 1,000"]
```

*How an IVF-PQ query avoids scanning 100 million vectors. Probing more clusters raises recall and latency together; the cluster and code counts here are illustrative.*

Libraries such as [Faiss](https://github.com/facebookresearch/faiss) implement most of these, and as of late 2026 many vector databases expose HNSW and IVF-PQ behind one API. The interview point is the dial. Measure recall@1000 of the ANN index against exact search on a sample of queries, and tune the probe count or graph search width until recall is high enough that the ranker rarely loses a video it would have ranked first. The limit is that ANN recall is measured against the embedding's own notion of similarity. A fast, exact search over poor embeddings still returns poor candidates.

Two practical issues come up often. The index must be rebuilt or updated when the video tower is retrained, because old and new embeddings don't live in the same space. And new uploads need a path into the index within minutes, usually an incremental insert, or fresh videos can't be recommended at all.

## Caching

Caching works at several levels, and each has a different freshness cost:

- Video features and embeddings change slowly and are shared by every user, so they cache well with long expiry.
- Popular-video ranking scores for broad segments (new users in a country) can be cached for minutes.
- Whole homepage results per user can be cached briefly, which helps when the user reopens the app or scrolls back.
- Precomputed batch lists, as above, act as a cache of last resort when the online path times out.

The trade-off is always the same: a cache hit saves latency and compute, and serves an answer that may be out of date. For the homepage, caching per-user results for long would undo the point of online prediction, which is reacting to the current session. My rule of thumb is to cache what depends on the item freely and what depends on the user sparingly.

## Moving the model onto the device

Sometimes the right place to run a model is the phone. The reasons are network latency (no round trip), privacy (the data never leaves the device), cost (users' hardware does the work) and offline use. For the homepage, an on-device model might reorder the server's list using signals from the last few seconds of scrolling, without another request.

The constraints are tight: a phone has limited memory, a shared and thermally throttled processor, and a battery that users notice draining. A server model of several hundred megabytes has to shrink by an order of magnitude or more. Four techniques do most of the shrinking, and they combine.

```mermaid
flowchart TB
  M["Server model<br/>large, float32"] --> D["Distillation<br/>train a small student"]
  D --> P["Pruning<br/>remove low-value weights"]
  P --> F["Factorization<br/>low-rank layers"]
  F --> Q["Quantization<br/>int8 or lower"]
  Q --> E["On-device model"]
```

*A typical compression path. The order varies, but distillation sets the architecture and quantization is usually last, since it is closest to the hardware.*

- Quantization stores weights, and often activations, in 8-bit integers or fewer instead of 32-bit floats, cutting memory by about four times and speeding up inference on hardware with integer units. Post-training quantization is quick; quantization-aware training recovers more accuracy.
- Pruning removes weights or whole channels that contribute little. Unstructured pruning makes matrices sparse but needs special kernels to run faster; structured pruning removes whole channels and speeds up ordinary hardware.
- Knowledge distillation ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)) trains a small student to match a large teacher's output distribution, which carries more information per example than hard labels.
- Factorization replaces a large weight matrix with the product of two thin ones, a low-rank approximation that cuts parameters when the matrix has redundant structure.

Each costs accuracy, and the loss is uneven: compression tends to hurt rare classes and long-tail items first, which for a recommender means niche videos and new users. Evaluate compressed models by slice as well as on average. There is also an operational cost: a model on a billion phones is hard to update or roll back, and you will be running several versions at once.

## In an interview

*"Why not precompute everything?"* Because the most predictive signal is the current session, and batch lists can't see it. Precompute what is slow to change; compute online what depends on the last few minutes.

*"How would you choose ANN parameters?"* Measure recall against exact search on sampled queries, plot it against latency, and pick the cheapest setting where ranking quality downstream stops improving.

*"The ranker is too slow for 1,000 candidates. What now?"* Cut candidates to 500 with a light pre-ranker, batch and optimise inference, cache video-side computations, or distil the ranker. Each moves the budget; say which offline metric you'd watch.

## What I'd remember

**Write the budget per stage.** It turns "this should be fast" into numbers the interviewer can check, and it shows where the time goes: features and ranking.

**Hybrid is the default.** Item-side work in batch, session-dependent work online, batch results as the fallback.

**ANN trades recall for latency, and you choose the point.** Measure recall against exact search and tune the probe count or graph width.

**Fetch features in batches and degrade gracefully.** A default value for a timed-out feature beats an empty page.

**On-device models trade accuracy and update speed for latency and privacy.** Compress with distillation, pruning, factorization and quantization, and check the long tail afterwards.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
