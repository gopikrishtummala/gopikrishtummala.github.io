---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:00:00Z
title: "The ML System Design Formula: Nine Steps on One Page"
featured: true
draft: false
tags:
  - ml-system-design
  - interview-prep
  - recommender-systems
  - production-ml
description: "The map for the ML system design series. A repeatable nine-step formula, grouped into three phases (frame, build, run), that turns an open-ended prompt like 'design YouTube recommendations' into a design you can defend, with a time budget for a 45-minute interview and links to each step."
track: ML System Design
series_id: mlsd-formula
series_order: 0
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 9
---

*By Gopi Krishna Tummala*

*A nine-step formula for designing production ML systems, grouped into three phases, with the time budget I'd use in a 45-minute interview.*

---

"Design the video recommendations on a streaming app's homepage." That is the whole prompt. No data schema, no latency number, no definition of a good recommendation. Forty-five minutes later the interviewer wants a system that could plausibly ship: what it predicts, how you'd know it works, where the data comes from, how a request flows through it, and what happens the week after launch.

Most people who struggle with this round don't lack knowledge. They know what a two-tower model is and what nDCG measures. What goes wrong is order. They jump to the model in minute three, spend twenty minutes on architecture details, and run out of time before saying how the thing would be tested or monitored. Or they ask clarifying questions for fifteen minutes and never commit to anything.

A formula fixes the order. It is the same checklist I would use to design a real system at work, compressed to fit an interview. This post is the map: the nine steps, how they group, what each one has to produce, and how to spend your time. The ten parts that follow take each step in depth, using the same homepage video recommender throughout so you can see one design grow from a sentence to a running system.

## The idea in one picture

```mermaid
flowchart TB
  subgraph F["Frame: what are we building?"]
    direction LR
    S1["1. Problem<br/>business goal to ML objective"] --> S2["2. Metrics<br/>offline and online"] --> S3["3. Architecture<br/>the boxes and the funnel"]
  end
  subgraph B["Build: how do we learn it?"]
    direction LR
    S4["4. Data and labels"] --> S5["5. Features"] --> S6["6. Model and<br/>offline evaluation"]
  end
  subgraph R["Run: how does it live in production?"]
    direction LR
    S7["7. Serving"] --> S8["8. Online testing<br/>and launch"] --> S9["9. Scaling, monitoring<br/>and updates"]
  end
  F --> B --> R
  S9 -. "drift, new data, new goals" .-> S1
```

*Three phases of three steps. Framing decides what "good" means, building produces a model that is good offline, and running proves it is good for real users and keeps it that way. The dotted line is the part people forget: production feeds the next round of framing.*

The phases are the formula. If you remember nothing else, remember the order frame, build, run, and that each phase has to hand the next one something concrete.

## Phase one: frame the problem

**Step 1, problem formulation.** Turn the product ask into something a model can learn. For the homepage, "show good videos" becomes "given a user and context, score candidate videos by the probability the user watches at least half of one." That sentence fixes the input (user, context), the output (a ranked list with scores), the label (watched half or more), and the ML category (a ranking problem trained as classification). Clarifying questions belong here, but each one should change the design: how many videos and users, how fast the page must load, whether we have watch logs. Questions that don't change any decision are just stalling. [Part 1](/posts/ml-system-design/mlsd-1-problem-framing) covers how to pick the objective, and why "maximise clicks" is usually the wrong one.

**Step 2, metrics.** Decide how you will know the system is good before you build it. You need two kinds. Offline metrics are computed on held-out logs before launch: recall@k for the retrieval stage, nDCG or mAP for ranking. Online metrics are measured on live users in an experiment: watch time per session, return visits, and counter-metrics such as "not interested" clicks. The two often disagree, and saying why is worth more than reciting formulas. [Part 2](/posts/ml-system-design/mlsd-2-metrics) explains the metrics and that gap.

**Step 3, architecture.** Draw the boxes before choosing any model. For anything that ranks a large catalogue, the shape is almost always a funnel: cheap candidate generation narrows millions of items to about a thousand, an expensive ranker scores those, and a re-ranker applies business rules such as freshness, diversity and policy filters. The funnel exists because of the latency budget, not because of fashion. [Part 3](/posts/ml-system-design/mlsd-3-architecture) shows how to sketch it and where the non-ML pieces sit.

```mermaid
flowchart LR
  C["Catalogue<br/>~100M videos"] --> G["Candidate generation<br/>cheap, high recall"]
  G -->|"~1,000"| K["Ranking<br/>expensive, high precision"]
  K -->|"~100"| RR["Re-ranking<br/>rules, diversity, policy"]
  RR -->|"~20"| P["Homepage"]
```

*The funnel. Each stage sees fewer items and can afford a heavier model per item. The counts are illustrative; what matters is the orders of magnitude.*

## Phase two: build the model

**Step 4, data and labels.** Say where training examples come from and what each label means. For the homepage, every impression is a row: the user saw a video, then either watched half of it or didn't. That gives natural labels for free, but they come with traps. A video that wasn't clicked might never have been seen, so "not clicked" is a noisy negative. And the logs only contain what the old system chose to show, which biases everything you learn. [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels) covers label design, negative sampling, and the bias that comes from logging only what you showed.

**Step 5, features.** Name the actors (user, video, context) and the features for each, plus cross features between them, such as how often this user watched this channel. Then say how each is represented: IDs become learned embeddings, numbers get normalised or bucketed, text and thumbnails go through pretrained encoders. Say which features are precomputed in a feature store and which are computed at request time, because that choice shows up later as latency. [Part 5](/posts/ml-system-design/mlsd-5-features) is the feature toolkit.

**Step 6, model and offline evaluation.** Start with the simplest thing that could work, a popularity baseline, and say what it would get wrong. Then pick a model per funnel stage: a two-tower network for retrieval because its item embeddings can be precomputed and searched, and a deeper ranking model that can use cross features because it only sees a thousand candidates. Describe how you split data (by time, never randomly, for anything that changes over time) and what you'd tune. [Part 6](/posts/ml-system-design/mlsd-6-models-and-offline-eval) walks through model choice, training and offline evaluation.

## Phase three: run it

**Step 7, serving.** Trace one request: the app calls the recommendation service, which fetches the user's features, runs the user tower, queries an approximate nearest-neighbour (ANN) index for candidates, scores them with the ranker, re-ranks, and returns. Then decide what can be precomputed. Some systems compute recommendations in a nightly batch and serve them from a cache; others predict on every request; most mix the two. [Part 7](/posts/ml-system-design/mlsd-7-serving) covers batch versus online, ANN search and on-device models.

**Step 8, online testing and launch.** A better offline score is a hypothesis, not a result. Ship it behind an A/B test with a clear primary metric and guardrails, after a shadow deployment has shown it behaves under real traffic. Roll out gradually. [Part 8](/posts/ml-system-design/mlsd-8-online-testing) covers experiment design, shadow and canary releases, and when bandits fit better than a fixed test.

**Step 9, scaling, monitoring and updates.** The system starts to decay the day it ships. Tastes shift, the catalogue changes, and the model's own recommendations change the data it will be retrained on. Say what you would log, which alarms you would set, how you would detect drift, and how often you would retrain. [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) covers all three.

Finally, **[Part 10](/posts/ml-system-design/mlsd-10-genai-llm-systems)** runs the same nine steps on a system with a large language model in the middle. The steps hold. What changes is where the weight falls: evaluation, cost per request and guardrails move from footnotes to the centre of the design.

## How to spend 45 minutes

The formula is a checklist, not a script. The interviewer will often pull you into one step, and following them is part of the job. Still, it helps to have a default budget so you notice when you're drifting.

| Phase | Steps | Minutes | What you should have produced |
|---|---|---|---|
| Frame | 1–3 | about 12 | One-sentence ML objective, a label, two or three metrics, the funnel sketch |
| Build | 4–6 | about 18 | Training data and labels, the main features, a model for each stage and how you'd evaluate it |
| Run | 7–9 | about 12 | The request path, the launch plan, what you'd monitor and how often you'd retrain |
| Buffer | | about 3 | Questions, or one deeper dive the interviewer asks for |

*My default split, an opinion rather than a rule. The build phase gets the most time because that's where most interviewers probe, but cutting the run phase to zero is the most common way to look junior.*

Two habits make the budget work. Summarise each phase in a sentence before moving on ("so we're ranking by probability of a half-watch, measuring watch time online, with a three-stage funnel"). It shows structure and gives the interviewer a natural point to redirect you. And state your assumptions out loud when you don't get an answer, then keep going. "I'll assume 100 million daily users and a 200 ms budget" is better than waiting.

## What a strong answer sounds like

Interviewers in this round are mostly checking whether you'd make sensible decisions on a real team. Answers that land tend to have three things in common.

The first is trade-offs stated as trade-offs. "A two-tower model, because item embeddings can be precomputed and searched with ANN in a few milliseconds; the cost is that it can't use user–item cross features, which is why the ranker exists." Every choice comes with what it costs.

The second is concern for the data. Where labels come from, what they really mean, and how the system's own outputs bias them. Many candidates treat data as a given. Real systems spend most of their effort there.

The third is a design that survives contact with production: a baseline to beat, an experiment to prove the win, and monitoring to notice when it stops being a win.

## Where the formula bends

Not every question is a recommender. The formula still applies, but the weight moves.

- **Classification problems** such as harmful content or fraud have no funnel. The hard parts move to labels (rare positives, expensive human review) and to the cost of each kind of error.
- **Search problems** add a query. Understanding the query becomes its own stage before retrieval.
- **Perception problems** like pedestrian detection for a car swap the latency budget from 200 ms on a server to tens of milliseconds on a fixed onboard computer, and they put safety metrics ahead of engagement metrics.
- **LLM systems** often have no training step at all, but evaluation becomes much harder, so it takes most of the time.

The [case studies](/posts/ml-system-design/mlsd-case-studies) apply the formula to twelve common questions and point out where each one bends.

## What I'd remember

**Frame, build, run.** If you lose your place, return to the phase you're in and ask what it still has to produce.

**The objective sentence is the design.** Input, output, label and category in one sentence. Most of the later choices follow from it, and a weak one can't be rescued by a clever model.

**The funnel exists because of latency.** Retrieval is cheap and broad, ranking is expensive and narrow, and re-ranking is where business rules live.

**Your logs only show what the old system chose.** Say it before the interviewer does, and say what you'd do about it.

**A design without a launch and monitoring plan is half a design.** Keep about ten minutes for the run phase, every time.

---

*This series is my own write-up, but its outline draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence), which are a good compact checklist to keep beside it.*
