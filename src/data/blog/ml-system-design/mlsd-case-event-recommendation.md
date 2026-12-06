---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:03:00Z
title: "ML System Design Case Study: Design an Event Recommendation System"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - learning-to-rank
description: "An Eventbrite-style event recommender, where every item is short-lived and therefore always cold. Why location and time features dominate, how pointwise, pairwise and listwise learning to rank differ, registration as the label, and how social and host features stand in for item history."
track: ML System Design
series_id: mlsd-case-studies
series_order: 3
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*Designing recommendations for local events, a problem where every item expires within weeks, so the model has to judge things nobody has interacted with yet.*

---

A jazz night is listed on Tuesday for a Saturday a month away. Over the next three weeks it collects a few dozen registrations, almost all in the last four days. On Sunday it is over, and everything the system learned about that specific event is useless, because it will never be recommended again.

That is the defining fact of event recommendation. In video recommendations, a popular video keeps collecting watches for years and its ID embedding gets better every day. An event lives for a few weeks, most of its interactions arrive near the end, and then it's gone. The system faces constant item cold start: at any moment, most of the catalogue has little or no history.

The running example: an Eventbrite-style platform with about 100 million daily users (illustrative), about a million new events a month, free and paid events worldwide, a 200 ms budget for the recommendations page, and a business goal of more tickets sold or registrations made. This post walks the [formula](/posts/ml-system-design/ml-system-design-formula) quickly and spends most of its time on the three decisions that make this question different: features instead of IDs, learning to rank, and the label.

## The idea in one picture

```mermaid
flowchart TB
  U["User, location, time"] --> F["Filter events<br/>near, upcoming, open"]
  E["~1M events a month"] --> F
  F -->|"hundreds"| X["Feature builder<br/>distance, time fit, price fit,<br/>friends going, host history"]
  X --> R["Ranker<br/>P of registering"]
  R --> RR["Re-rank<br/>diversity, sold-out, freshness"]
  RR --> P["Recommendations page"]
```

*Candidate generation is mostly rules (place, date, availability), because the hard constraints are so strong. The model's work is in ranking, and it leans on features about the event's context rather than its interaction history, because most events have none.*

## Frame it: registration as a ranking problem

The objective sentence: given a user and context, rank upcoming events by the probability the user registers. Input is a user (with location and time), output is a ranked list with scores, label is "registered after seeing the event", and the category is a ranking problem trained, at least to start, as binary classification.

Why registration and not clicks? Clicking an event is cheap curiosity. Registering, and buying a ticket for a paid event, is the outcome the business cares about and a much stronger statement of interest. The cost is that registrations are rarer than clicks, perhaps one per dozens or hundreds of impressions (illustrative), so the class imbalance is severe. Two refinements are worth naming. For paid events, you could weight positives by ticket revenue if the goal is revenue rather than attendance, but say that this tilts recommendations toward expensive events. And if you can observe attendance (check-in at the door), it is an even better label, though it arrives after the event and covers fewer events.

Clarifying questions that change the design: can we use precise location, or only city? Do users have friends on the platform, and can they invite each other? That decides whether social features exist. Are events free, paid or both? And how many events are near a typical user in a typical week: a dozen in a small town, thousands in a big city? That number decides whether candidate generation needs a model at all.

## Candidates from rules, ranking from features

Candidate generation here is mostly filtering, and that is fine. An event two thousand kilometres away, or last week, or sold out, is not a candidate no matter what the model thinks. Rules on location radius, date window, availability, age restrictions and language cut a million events to the hundreds nearby and upcoming. In a dense city the filter leaves too many, and a light retrieval step (an embedding of user interests against event descriptions, or category preferences) narrows further. The [architecture post](/posts/ml-system-design/mlsd-3-architecture) covers when a funnel needs a learned first stage.

Ranking is where the features matter, and the reason is the cold start. An event ID embedding is useless when the event has a dozen interactions. So the model must judge an event by what it is and where it sits, using features that exist from the moment it's listed. These groups do most of the work:

- **Location:** distance from the user's home or current location, whether it's in a city the user has attended events in before, travel time if you can afford to compute it.
- **Time:** days until the event, day of week and hour, how it fits the user's past attendance pattern (weekend afternoons versus weekday evenings), length of the event.
- **Price:** the event's price relative to what this user has paid before, free versus paid.
- **Content:** category and description, embedded with a pretrained text encoder, compared against the descriptions of events the user registered for.
- **Social:** number and share of the user's friends registered, whether a friend invited them, whether a friend is hosting.
- **Host:** the organiser's past events, their registration rates and attendance, how many followers they have, whether this user attended their events before.

Most of these are cross features between user and event: not "the event is in Brooklyn" but "the event is 3 km from this user". That is why the model benefits from engineered features more than in most recommenders, and why a gradient-boosted tree model is a strong first choice (the [XGBoost post](/posts/fundamentals/xgboost-second-order-gradient-boosting) explains why trees handle such tabular features well).

```mermaid
flowchart LR
  subgraph cold["Available at listing time"]
    direction TB
    L["Location and distance"]
    T["Date and time fit"]
    P["Price fit"]
    C["Description match"]
    H["Host track record"]
  end
  subgraph warm["Grows as the event ages"]
    direction TB
    S["Friends registered"]
    N["Registrations so far"]
    V["Views and saves"]
  end
  cold --> M["Ranker"]
  warm --> M
```

*Features that exist from the first minute carry a new event; features that accumulate take over as it ages. The host's track record is the closest thing to item history a brand-new event has.*

Host features deserve the emphasis. The event is new, but the organiser usually isn't. A host whose last ten events filled up, with good attendance, is the best prior you have for a new listing. In effect, the host plays the role that a video's ID plays in a video recommender: a durable entity whose history transfers.

Some features are dynamic and must be computed close to request time: registrations so far, friends registered, seats remaining, time until the event. Others, like host history and description embeddings, can be computed in batch. Distance is cheap but per request, so precompute the user's location features and store events in a geospatial index. The [features post](/posts/ml-system-design/mlsd-5-features) covers batch versus streaming features.

## Pointwise, pairwise, listwise

The task is to order a list, and there are three ways to turn that into a training objective. Interviewers ask about these by name.

| Approach | What one training example is | Loss, roughly | Trade-off |
|---|---|---|---|
| Pointwise | One user-event pair with a label | Log loss on P(register) | Simple, gives calibrated scores, ignores that only order matters |
| Pairwise | Two events for the same user, one preferred | Penalise when the worse one scores higher | Learns order directly; needs pairs, and treats all mistakes alike |
| Listwise | The whole list shown to the user | Optimise a smoothed ranking metric such as nDCG | Matches the metric best; more complex, needs full impression lists |

*Pointwise is where to start. Pairwise and listwise learn the ordering more directly, and the gain shows up mostly at the top of the list.*

Pointwise is the default for good reasons: any classifier works, the scores are probabilities you can use elsewhere (for example, to estimate expected ticket sales from a newsletter), and with a strong feature set it is hard to beat by much. The weakness is that it spends effort predicting the exact probability for events at the bottom of the list that nobody will see.

Pairwise learning fixes that by training on pairs from the same impression list: the event the user registered for should outscore the one they skipped. RankNet-style losses push the score difference in the right direction:

$$
L = \log\left(1 + e^{-(s_i - s_j)}\right)
$$

In words: when the preferred event $i$ already scores well above event $j$, the loss is near zero; when $j$ scores higher, the loss grows, and the gradient pushes the two scores apart. Listwise methods go further by weighting each pair by how much swapping them would change nDCG, which is the idea behind LambdaRank and LambdaMART, so mistakes at the top of the list cost more than mistakes at the bottom. LambdaMART is gradient-boosted trees with that weighting, which makes it a natural step up from a pointwise tree baseline.

My plan in an interview: a pointwise gradient-boosted classifier as the first version, then a LambdaMART-style ranker trained on the same features, compared offline on nDCG and mAP and online on registrations per session. A neural ranker becomes worth it when you want learned embeddings for users and descriptions and frequent incremental updates, which trees handle poorly. The [models post](/posts/ml-system-design/mlsd-6-models-and-offline-eval) covers that choice.

## Where this question bends the formula

**The training data has a short shelf life.** Events expire, so ID-based memorisation does nothing. Train on features that generalise across events, and split data by time, with the validation period containing events that didn't exist in training. A random split lets the model see other registrations for the same event and overstates offline quality.

**Timing changes the label.** An event shown four weeks out and an event shown two days out are different situations. Registrations bunch up near the date, so an event that got no registration from an impression three weeks early might still have been a good recommendation. Include days-until-event as a feature, and when you assemble labels, decide whether a registration a few days after the impression counts (I'd use a window of a few days, attributing it to the last impression).

**Imbalance is severe.** Registrations are rare relative to impressions. Downsample negatives in training and correct the predicted probabilities afterwards if you need calibrated scores; or use a weighted or focal loss. The [data and labels post](/posts/ml-system-design/mlsd-4-data-and-labels) compares these.

**Re-ranking has real constraints.** Remove sold-out events, cap events from one host, keep a mix of categories and dates (not five events all on Friday night), and give new hosts some exposure so they can build a track record. Without that last rule, the host features turn into a rich-get-richer loop: hosts with history get shown, new hosts never get the data to compete.

**Freshness has two sides.** New events need to appear quickly, so event features should be indexed within minutes of listing. And dynamic features, especially registrations so far and seats remaining, go stale fast; serving an event as "almost sold out" when it sold out an hour ago is worse than not showing it.

```mermaid
xychart-beta
  title "Illustrative share of an event's registrations by week"
  x-axis ["4 weeks out", "3 weeks", "2 weeks", "Final week"]
  y-axis "Share of registrations, percent" 0 --> 70
  bar [8, 12, 20, 60]
```

*An illustrative shape, not measured data. If most interactions come in the final days, the model has to judge most events while they still have almost no history, which is why the cold features carry the load.*

## In an interview

**"Why not collaborative filtering?"** It needs interaction history per item, and events don't live long enough to build it. Collaborative signals still help through users and hosts, which do persist.

**"What would you do in a small town with five events a week?"** Skip the learned retrieval, rank all five, and widen the radius or date window if the page needs more.

**"How do you measure offline?"** mAP or nDCG per user on a later time window, since registration is binary relevance. Online: registrations or tickets per session, with click-through and hide rates as secondary metrics.

**"How do you use the social graph?"** Friends registered and friend invites as features, plus a candidate source of events friends are attending. Respect privacy settings: a user who hides their attendance must not appear in "friends going".

## What I'd remember

**Every event is cold.** Items expire within weeks, so features about place, time, price, content and host replace item history.

**The host is the durable entity.** A new event inherits its best prior from the organiser's past events.

**Rules generate candidates, the model ranks.** Location, date and availability filters are hard constraints; the learning happens in ranking.

**Start pointwise, move to pairwise or listwise.** A tree classifier on strong features is the baseline; LambdaMART-style ranking is the natural next step.

**Split by time, and mind the registration curve.** Late-arriving registrations and short-lived items make random splits and short label windows misleading.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
