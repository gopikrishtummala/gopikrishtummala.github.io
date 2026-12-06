---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:00:00Z
title: "ML System Design Case Studies: Twelve Designs, Four Patterns"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - recommender-systems
description: "The map for the case-study series. Most ML system design questions reduce to a handful of patterns: a funnel recommender, retrieval with a query, a classifier with rare positives, and real-time perception, with LLM systems built on top of retrieval. This post maps twelve worked designs to those patterns, names the one decision that matters most in each, and shows how to practise."
track: ML System Design
series_id: mlsd-case-studies
series_order: 0
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*Twelve common ML system design questions, sorted into the few patterns they really are, with the decision in each that the interviewer is actually waiting for.*

---

A list of ML system design questions looks endless. Video recommendations, friend suggestions, ads, search, spam, self-driving, a chatbot over company documents. If you prepare them one at a time, every new prompt feels like a new problem, and you walk into the interview hoping yours is one you already rehearsed.

It is mostly a smaller list than it looks. Once you have framed a question with the [nine-step formula](/posts/ml-system-design/ml-system-design-formula), you find that the shape of the design is set by a few facts: is there a query, is there a huge catalogue to rank, are the positives rare and expensive to label, does the answer have to arrive in tens of milliseconds on a fixed computer. Those facts pick a pattern, and the pattern tells you where to spend your forty-five minutes.

This post is the map for the case studies. It names the patterns, assigns each of the twelve worked designs to one, picks the single decision that matters most in each, and ends with how to practise and a list of other questions you can map yourself.

## The idea in one picture

```mermaid
flowchart TB
  subgraph P1["Funnel recommender"]
    direction TB
    A1["Video recommendation"]
    A2["People you may know"]
    A3["Event recommendation"]
    A4["Game recommendation"]
    A5["Newsfeed ranking"]
    A6["Ads click prediction"]
  end
  subgraph P2["Retrieval with a query"]
    direction TB
    B1["Text search"]
    B2["Image search"]
    B3["Multimodal video search"]
    B4["RAG assistant"]
  end
  subgraph P3["Rare-positive classifier"]
    C1["Harmful content"]
  end
  subgraph P4["Real-time perception"]
    D1["Pedestrian intent"]
  end
```

*Four patterns cover the twelve case studies. Half of them are funnel recommenders, which is roughly the mix you meet in interviews. The RAG assistant sits under retrieval because its hardest parts are the retrieval parts; the LLM adds a generation step and a much harder evaluation problem on top.*

The title says four patterns, while the [formula hub](/posts/ml-system-design/ml-system-design-formula) lists LLM systems as a fifth way the formula bends. I treat them as retrieval with a generator at the end, because the design questions you must answer first (what to index, how to retrieve, how to measure recall) are the retrieval questions. [Part 10](/posts/ml-system-design/mlsd-10-genai-llm-systems) covers what changes when the generator arrives.

## What each pattern is

**Funnel recommender.** No query. A user opens a page and you must pick a few items out of millions. Latency forces a [funnel](/posts/ml-system-design/mlsd-3-architecture): cheap candidate generation, an expensive ranker, a rule-based re-ranker. The hard parts are the label (what counts as a good outcome), feedback loops (you learn only from what you showed), and cold start. Newsfeed and ads are the same shape with a different objective: ads add calibrated probabilities and an auction, feeds blend several engagement predictions into one score.

**Retrieval with a query.** The user tells you what they want, in words, an image, or both. Now query understanding is its own stage, relevance matters more than personalization, and the core component is an index: inverted for keywords, approximate nearest neighbour (ANN, a data structure that finds close vectors without comparing against all of them) for embeddings, usually both. Labels often come from human relevance judgments instead of clicks alone.

**Rare-positive classifier.** Each item gets a yes or no: is this post harmful, is this payment fraud. There is no funnel and no catalogue to rank. The difficulty moves to [labels and sampling](/posts/ml-system-design/mlsd-4-data-and-labels): positives are perhaps one in thousands, human review is slow and costly, and adversaries change their behaviour once you catch them. The key output is a threshold chosen from the cost of each error, not a ranked list.

**Real-time perception.** A model reads sensors and must answer within a fixed time on fixed hardware, often with safety at stake. Metrics shift from engagement to recall at a fixed false-positive rate, latency is measured in tens of milliseconds, and serving means [an edge device](/posts/ml-system-design/mlsd-7-serving) instead of a server farm. Data collection is dominated by finding rare scenarios in huge volumes of recordings.

```mermaid
flowchart TB
  Q{"Does the user<br/>give a query?"}
  Q -->|yes| R["Retrieval with a query"]
  Q -->|no| K{"Pick items from<br/>a large catalogue?"}
  K -->|yes| F["Funnel recommender"]
  K -->|no| T{"Hard real-time<br/>on fixed hardware?"}
  T -->|yes| P["Real-time perception"]
  T -->|no| C["Rare-positive classifier"]
  R --> G{"Generate an answer<br/>from what you retrieved?"}
  G -->|yes| L["LLM or RAG system"]
```

*Three questions pick the pattern. Ask them out loud in the first two minutes; the answers also tell the interviewer you know where the design is going.*

The patterns overlap at the edges. Ads ranking runs a harmful-content classifier inside its re-ranker. Image search uses the same two-tower model as video recommendations. A perception system for a car has a classifier at its core. The point of the map is to know which concerns dominate, not to force a question into one box.

## The twelve case studies

Each case study walks the formula in compressed form and spends most of its words on the two or three decisions that make that question different. The table names the one I'd make sure to reach in an interview.

| Question | Pattern | The decision that matters most |
|---|---|---|
| [Video recommendation](/posts/ml-system-design/mlsd-case-video-recommendation) | Funnel recommender | What the ranker optimises: P(watch), expected watch time, or a weighted mix of several heads |
| [People you may know](/posts/ml-system-design/mlsd-case-people-you-may-know) | Funnel recommender, on a graph | Candidates from friends of friends, and a label of "request accepted" rather than "request sent" |
| [Event recommendation](/posts/ml-system-design/mlsd-case-event-recommendation) | Funnel recommender | Every item is cold, so features about location, time and hosts replace item history |
| [Game recommendation](/posts/ml-system-design/mlsd-case-game-recommendation) | Funnel recommender | Turning dense play time into labels when purchases are sparse |
| [Newsfeed ranking](/posts/ml-system-design/mlsd-case-newsfeed-ranking) | Funnel recommender | Several engagement predictions blended into one score, with weights set by product goals |
| [Ads click prediction](/posts/ml-system-design/mlsd-case-ads-click-prediction) | Funnel recommender | Calibrated probabilities, because the auction multiplies them by bids |
| [Text search](/posts/ml-system-design/mlsd-case-text-search) | Retrieval with a query | Hybrid retrieval: keyword and embedding indexes, merged before ranking |
| [Image search](/posts/ml-system-design/mlsd-case-image-search) | Retrieval with a query | One embedding space for queries and images, trained contrastively |
| [Multimodal video search](/posts/ml-system-design/mlsd-case-multimodal-video-search) | Retrieval with a query | Which modalities to index (frames, speech, text) and how to fuse their scores |
| [Harmful content](/posts/ml-system-design/mlsd-case-harmful-content) | Rare-positive classifier | Thresholds per harm type, set from the cost of each error, with human review in the loop |
| [Pedestrian intent](/posts/ml-system-design/mlsd-case-pedestrian-intent) | Real-time perception | Recall at a fixed latency budget on the car's computer, and mining rare scenarios |
| [RAG assistant](/posts/ml-system-design/mlsd-case-rag-assistant) | Retrieval plus generation | Evaluation: a golden set and checks that answers are grounded in the retrieved text |

*Twelve questions, one decision each. If you remember only the right-hand column, you already know what the interviewer is likely to probe.*

## How to practise

Reading designs feels productive and teaches less than you'd hope. What helps is doing them under the same constraints as the interview.

Set a timer for 45 minutes and design out loud, or on paper if you're alone. Use the time split from the [formula hub](/posts/ml-system-design/ml-system-design-formula): about twelve minutes to frame, eighteen to build, twelve to run, a few spare. When the timer goes, check what you never reached. For most people it is the run phase, and that gap shows up in real interviews too.

Say the objective sentence first, before anything else that sounds technical. "Given a user and context, rank candidate events by the probability the user registers." That one sentence fixes the input, output, label and ML category, and most later choices follow from it. If you can't say it within the first five minutes, the rest of the design will wander. [Part 1](/posts/ml-system-design/mlsd-1-problem-framing) is about writing this sentence well.

Then name the pattern and the dominant decision. "This is a funnel recommender where every item is cold, so I'll spend most of the time on features." It tells the interviewer you have a plan, and it gives them an easy moment to steer you elsewhere if they care about something else.

After a practice run, compare against the case study, but focus on differences in decisions, not vocabulary. Did you pick a different label? Was yours defensible? Missing a model name matters much less than missing that your label rewards clickbait.

Reading how real teams built these systems helps too, once you know the basics. Company engineering blogs are where the trade-offs are described honestly, with the failures that motivated them. Three I'd start with are the [Netflix Tech Blog](https://netflixtechblog.com/), [Engineering at Meta](https://engineering.fb.com/) and the [Google Research blog](https://research.google/blog/). Uber's write-up of [DeepETA](https://www.uber.com/blog/deepeta-how-uber-predicts-arrival-times/) is a good worked example of a regression problem at scale, a type the twelve case studies don't cover.

## Other common questions, and which pattern they map to

The source question bank has more prompts than the twelve written up here. Each maps to one of the patterns, usually with one twist. A line of hint per question:

- **Typeahead or autocomplete:** retrieval with a query, but the query is a prefix and the latency budget is tens of milliseconds, so candidates come from a precomputed prefix index and ranking is light.
- **Replacement product recommendations (Instacart-style):** funnel recommender seeded by an item instead of a user; the label is whether the shopper accepts the substitute, and similarity in product attributes matters more than taste.
- **Rental recommendations (Airbnb-style):** funnel recommender with a query hiding inside it (dates, place, guests); availability filters come first and booking is a sparse, delayed label.
- **Place recommendations:** funnel recommender where distance and opening hours dominate, much like the event case.
- **Named entity linking:** retrieval with a query, where the query is a mention in text and the catalogue is a knowledge base; candidate generation by alias lookup, then a ranker using context.
- **Sentiment analysis:** a text classifier; positives are not rare, so the hard parts are label noise, domain shift and sarcasm rather than imbalance.
- **Language identification:** a small, fast text classifier; short and mixed-language inputs are the failure cases, and it usually runs before every other text model.
- **OCR:** perception, a detector for text regions followed by a recogniser; runs on servers or devices depending on privacy and latency.
- **Image blurring (faces, licence plates):** perception with a detector at its core and recall as the metric that matters, since a missed face is a privacy failure.
- **Ride matching:** mostly an optimisation and systems problem; ML supplies predictions (arrival time, acceptance probability) that feed a matching algorithm.
- **Proximity service (Yelp-style):** a geospatial index first, then a funnel recommender over nearby places.
- **Food delivery time:** regression on tabular and geographic features; the hard part is that the label decomposes into preparation, pickup and travel, each with its own noise.
- **Fraud detection:** rare-positive classifier with adversaries and delayed labels (chargebacks arrive weeks later), so evaluation must respect time.
- **Healthcare diagnosis:** a classifier where labels need experts, errors have very unequal costs, and calibration and explainability are requirements rather than extras.

Try a few of these with the same 45-minute timer. If you can name the pattern and its dominant decision within two minutes, the rest is applying the formula.

## What I'd remember

**There are fewer questions than there seem.** A query, a catalogue, rare positives or a hard real-time budget decide the pattern, and the pattern decides where the time goes.

**Every pattern has one decision interviewers wait for.** For recommenders it is the label and objective, for search it is retrieval, for classifiers it is thresholds and labels, for perception it is recall within a latency budget.

**Say the objective sentence before anything else.** Input, output, label, category. Most of the design follows from it.

**Practise against the clock.** Forty-five minutes, out loud, then check which phase you never reached.

---

*This post is my own write-up; the question bank and the outline of topics draw on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
