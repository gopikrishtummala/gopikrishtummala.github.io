---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:02:00Z
title: "ML System Design Case Study: Design People You May Know"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - graph-learning
description: "Friend and connection recommendations as a graph problem: friends-of-friends candidate generation, link prediction from graph snapshots, graph features and GNNs, why 'request accepted' beats 'request sent' as a label, class imbalance, privacy and fairness, and why most of the work runs as a batch job."
track: ML System Design
series_id: mlsd-case-studies
series_order: 2
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*Designing friend or connection suggestions for a social network, where the items are people, the catalogue is a graph, and every recommendation needs a yes from both sides.*

---

You join a professional network, add three colleagues, and the next morning the sidebar suggests twenty people. Most are second-degree contacts: people your three colleagues know. A few are former classmates you never mentioned. One is your manager's manager, which is accurate and slightly awkward.

That sidebar is People You May Know (PYMK), and it looks like a recommender. It is one, but three things make it different from recommending videos. The items are people, so a recommendation is only good if the other person also says yes. The catalogue is a graph, and the edges carry most of the signal. And mistakes are social: suggesting an ex-partner or exposing that two people share a doctor causes real harm, which a bad video suggestion never does.

The running example: a social network with about a billion users and a few hundred connections each on average (illustrative; the source notes assume more), symmetric friendships (both sides must accept), and a business goal of growing meaningful connections. This post walks the [formula](/posts/ml-system-design/ml-system-design-formula) quickly and spends its time on candidates, labels, and the graph model.

## The idea in one picture

```mermaid
flowchart TB
  G["Social graph<br/>~1B users"] --> C["Friends of friends<br/>plus other sources"]
  C -->|"thousands per user"| F["Graph and profile features"]
  F --> M["Link prediction model<br/>P of accepted connection"]
  M --> R["Re-rank<br/>privacy, blocks, diversity"]
  R --> T["Precomputed PYMK table<br/>per active user"]
  T -->|"lookup at page load"| P["Sidebar suggestions"]
```

*The same funnel as any recommender, with two changes: candidates come from walking the graph, and the whole pipeline runs offline in batch, because the graph changes slowly and a lookup at page load is much cheaper than scoring live.*

## Frame it as link prediction

The objective sentence: given a user, rank other users by the probability that a connection between them is requested and accepted within some window, say two weeks. The input is a user ID, the output is a ranked list of user IDs, and the ML category is link prediction (predicting which missing edges in a graph will appear).

There are two ways to build that model, and they map onto how much you trust the graph.

The first treats each pair as a row: features of user A, features of user B, features of the pair, and a binary classifier predicting P(connection). This is pointwise learning to rank, and it works well if you engineer the graph structure into pair features (mutual friends, shared schools). Without those, a pairwise classifier is blind to the network.

The second treats the graph itself as the input. A graph neural network (GNN, a model that computes each node's embedding by repeatedly aggregating the embeddings of its neighbours) produces an embedding per user from their own features plus their neighbourhood. The score for a pair is the similarity of the two embeddings. The graph structure is learned rather than hand-coded.

In practice I'd propose both in sequence: a gradient-boosted tree model on strong hand-built graph features as the baseline, and a GNN as the upgrade, possibly feeding its embeddings into the tree model as extra features.

Clarifying questions that change the design: are connections symmetric (friends) or one-way (followers)? One-way follows make it closer to creator recommendation, and the label no longer needs the other side's consent. How fresh must suggestions be after a new connection? That decides whether batch is enough. And are there sensitive edges, such as contacts uploaded from a phone, that we may not use?

## Candidates from friends of friends

You can't score a billion people for each user. The first narrowing is a rule, and a good one: most new connections form between people who already share a friend. This is triadic closure (if A knows B and B knows C, A and C are likely to meet), one of the most reliable regularities in social networks.

Friends of friends (FoF) is a two-hop walk from the user. With a few hundred friends, each with a few hundred friends, that's on the order of 100,000 two-hop neighbours before deduplication, which is too many to score with a heavy model but small compared to a billion. So candidate generation is itself layered: walk two hops, count how many paths reach each person (the mutual-friend count), and keep the top few thousand.

```mermaid
flowchart LR
  A["You"] --- B1["Friend 1"]
  A --- B2["Friend 2"]
  A --- B3["Friend 3"]
  B1 --- C1["Candidate X<br/>3 mutual"]
  B2 --- C1
  B3 --- C1
  B1 --- C2["Candidate Y<br/>1 mutual"]
  B3 --- C3["Candidate Z<br/>1 mutual"]
```

*Friends of friends. Candidate X is reachable through three of your friends, so X is a much stronger candidate than Y or Z. Path counts are the simplest and still one of the best features in the whole system.*

FoF misses people who share no friend with you yet: the classmate who isn't on your list, the new colleague. Other candidate sources cover those: same school or employer and overlapping years, contacts the user has explicitly allowed you to use, people who viewed each other's profiles, and members of the same groups. A personalised random walk from the user (a walk that keeps restarting at the user and records which nodes it visits most) generalises FoF to three or more hops and is a sensible non-ML baseline.

The cost of FoF is computational. Hub users with tens of thousands of connections explode the two-hop neighbourhood, so you sample their edges or cap them. This is one reason the job runs offline on a graph processing system, not on the request path.

## Features, GNNs, and how to train on a graph

The strongest features come from the graph around the pair:

- **Mutual connections:** count, plus weighted versions such as Adamic-Adar, which counts each shared friend as less informative if that friend knows everyone.
- **Affinity:** shared employers, schools, industries and locations, with overlapping dates; these need standardised entities (the classic example being "CS" and "computer science" mapped to one value).
- **Interactions:** profile views, comments on the same posts, being tagged together, with recent activity weighted more.
- **Network position:** each user's connection count, account age, and how fast they are adding connections.

A GNN learns much of this from the graph directly. GraphSAGE ([Hamilton et al. 2017](https://arxiv.org/abs/1706.02216)) is the standard reference for doing it at scale: instead of using the full neighbourhood, each layer samples a fixed number of neighbours and aggregates their embeddings, which keeps computation bounded even for hub nodes and lets the model produce embeddings for users who joined after training. PinSage ([Ying et al. 2018](https://arxiv.org/abs/1806.01973)) showed the same family working on a graph of billions of nodes at Pinterest. Two layers, meaning two hops, is usually enough for PYMK, and matches the FoF intuition.

Training data comes from snapshots, which is the part interviewers like to probe.

```mermaid
sequenceDiagram
  participant S0 as Graph at time t
  participant M as Model
  participant S1 as Graph at t plus 2 weeks
  S0->>M: node and edge features from t only
  M->>M: score candidate pairs
  S1->>M: label is 1 if an accepted edge appeared
  M->>M: train, then validate on a later window
```

*Training on graph snapshots. Features must come only from the graph at time t, and labels only from what happened after. Mixing the two leaks the answer into the features.*

Take the graph at time t, compute features from it, and label each candidate pair by whether an accepted connection appeared by t plus the window. Validate on a later snapshot, never on random pairs from the same one. The leakage trap is subtle: if the mutual-friend count is computed on today's graph for a pair that connected last week, the features already reflect the new edge's consequences (friends of the new connection are now mutual). Features must be frozen at the snapshot.

## The label: sent versus accepted

What counts as a positive is the decision I'd make sure to reach in an interview.

"Request sent" is plentiful and fast: you know within the session. But optimising it rewards suggesting people that users click on impulsively, including people they barely know, celebrities, and people who will ignore or decline. The cost lands on the recipient, who gets requests they don't want, and on trust in the feature.

"Request accepted" is the outcome that matches the business goal of meaningful connections. It is sparser, and it arrives late: some people accept after days or weeks. That delay means the most recent training examples have incomplete labels. A pair suggested yesterday might be accepted next Tuesday. Either wait for a fixed window before labelling (simple, but the data is always a little stale), or model the delay explicitly.

A practical compromise is a two-stage target: P(send) times P(accept given send), each a separate head or model. The product of the two is the probability of a formed connection, and the split lets you see whether a change helped by getting more requests or better ones. An optional third signal, whether the connection later interacts at all, guards against connections that form and then sit idle.

Negatives are the other half. Not every unclicked suggestion was a rejection, since many were never looked at. Explicit "remove" clicks and declined requests are true negatives and are rare; impressed-but-ignored suggestions are weak negatives; random pairs are easy negatives that teach little. Positives are a tiny fraction of candidate pairs, perhaps one in hundreds or thousands depending on how you count, so downsample negatives (and correct the predicted probabilities afterwards if you need them calibrated) or use a weighted loss. The [data and labels post](/posts/ml-system-design/mlsd-4-data-and-labels) covers both techniques.

## Where this question bends the formula

**Serving is a batch job.** The graph changes slowly relative to page loads, and FoF over a billion users is far too heavy for the request path. So a daily or more frequent job computes candidates, scores them, and writes a top-N table per active user to a key-value store. The page does a lookup. The cost is freshness: when you add a new friend, their friends should appear within minutes, not tomorrow. A light online layer handles this, generating FoF candidates from just the new edge and blending them in. [Part 7](/posts/ml-system-design/mlsd-7-serving) covers the batch-plus-online pattern.

**Privacy is a design constraint, not a filter at the end.** Suggestions can reveal information: if two people who only share a clinic's waiting room get suggested to each other, the system has leaked location data. Decide up front which signals are allowed (explicit contacts with consent, yes; inferred co-location, probably not), honour blocks in both directions, never suggest someone who has blocked or reported the user, and let people opt out of being suggested at all. In an interview, naming one concrete privacy harm and the rule that prevents it is worth more than a general sentence.

**Fairness cuts in an unusual direction.** The rich get richer: well-connected users get suggested more, accept more, and become more connected, while new or less-connected users stay invisible. If the product cares about new users finding their footing, reserve some exposure for them and monitor connection growth by cohort. There is also a recipient-side cost to monitor: if some users receive a flood of unwanted requests, cap how often any one person is suggested.

**Offline metrics are pair metrics.** ROC-AUC on held-out pairs tells you the model separates positives from negatives; mAP or recall@k per user tells you whether the top of each list is good. Online, the primary metric is accepted connections per user over a window, with requests sent, declines and "remove suggestion" clicks as counter-metrics. Note that an A/B test here has network effects: users in treatment send requests to users in control, so the groups are not independent. Clustering the experiment by graph communities reduces this, at the cost of fewer effective units. [Part 8](/posts/ml-system-design/mlsd-8-online-testing) discusses interference.

## In an interview

**"Why not rank by mutual friends alone?"** That is the baseline, and a strong one. The model adds affinity, interactions and recency, and learns when mutual friends mislead (a shared friend with 10,000 connections means little).

**"How do you handle a brand-new user with no connections?"** No FoF exists. Use onboarding signals (school, employer, consented contacts) as candidate sources, and the GNN can embed them from profile features alone.

**"How would you scale the GNN?"** Neighbour sampling bounds the work per node; precompute embeddings in batch for all users, then score candidate pairs by dot product.

**"What could go wrong after launch?"** Request spam to popular users, suggestions that reveal sensitive links, and a feedback loop where only already-popular users get suggested. Monitor each.

## What I'd remember

**Candidates come from the graph.** Friends of friends captures most future connections; other sources cover people with no shared friend yet.

**Label on accepted, not sent.** Sent rewards impulsive clicks and spams recipients; accepted matches the goal but arrives late, so plan for delayed labels.

**Snapshots prevent leakage.** Features from the graph at time t, labels from after t, validation on a later window.

**Batch is the default here.** The graph moves slowly; a precomputed table plus a light online refresh after new edges is enough.

**Privacy and fairness belong in the design.** Name the signals you won't use, honour blocks both ways, and watch who gets suggested and who gets flooded.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
