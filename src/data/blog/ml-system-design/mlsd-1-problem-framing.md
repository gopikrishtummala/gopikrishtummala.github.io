---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:01:00Z
title: "ML System Design, Part 1: Framing the Problem and Choosing the Objective"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - recommender-systems
description: "How to turn a vague product ask into one sentence a model can learn from: the clarifying questions that actually change decisions, how a business goal becomes an ML objective, why clicks, completions and watch time each fail in their own way, and when you don't need ML at all."
track: ML System Design
series_id: mlsd-formula
series_order: 1
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*Step one of the formula: turn "recommend good videos" into a sentence that fixes the input, the output, the label and the problem type, and pick an objective whose failure mode you can live with.*

---

Suppose the first version of the streaming app's homepage ranks videos by predicted click probability. Offline, the model looks great. In the A/B test, clicks go up. Two weeks later the content team notices the top of the homepage is full of videos with dramatic thumbnails and titles that promise more than the video delivers. People click, watch twenty seconds, and leave. Clicks rose; time spent on the app fell.

Nothing was wrong with the model. It did exactly what it was asked. The mistake happened before any data was touched, in the sentence that defined what "good" meant.

That is why problem formulation comes first in the [formula](/posts/ml-system-design/ml-system-design-formula), and why I think it is the step that most decides whether the rest of the design is any good. This post covers the questions worth asking, how to move from a business goal to an ML objective, how to choose between the obvious objectives, and how to say the result in one sentence. The running example is the same one used across the series: the homepage video recommendations of a streaming app.

## The idea in one picture

```mermaid
flowchart TB
  A["Product ask<br/>recommend good videos"] --> B["Business goal<br/>more satisfied viewing"]
  B --> C["Clarifying questions<br/>scale, latency, data"]
  C --> D["Requirements and<br/>constraints"]
  D --> E{"Do we need ML?"}
  E -->|"No"| F["Rules, heuristics,<br/>plain system design"]
  E -->|"Yes"| G["ML objective<br/>input, output, label, category"]
  G --> H["Stated assumptions"]
```

*Framing is a narrowing process. Each box removes ambiguity, and the output is one sentence plus a short list of assumptions. Everything later in the design is built on that sentence.*

## Clarifying questions that change decisions

Clarifying questions are useful only if the answer would change something you are about to design. A good test: before asking, know which decision depends on it. If you can't name one, skip the question.

For the homepage recommender, these are the questions I would ask and what each one decides.

- Is this the homepage feed, or "up next" after a video? The homepage has no query and no current video, so personalisation carries everything. "Up next" has a strong seed item and a different objective.
- How many videos and how many users? About 100 million videos rules out scoring the whole catalogue per request, which forces the funnel in [Part 3](/posts/ml-system-design/mlsd-3-architecture). About 100 million daily users sets the serving fleet size.
- What is the latency budget? A page budget of roughly 200 ms decides how heavy the ranker can be and how much must be precomputed.
- What data do we log? If impressions, plays and watch durations are logged, we have natural labels. If only plays are logged, we have no negatives, which changes [the data plan](/posts/ml-system-design/mlsd-4-data-and-labels).
- Do videos have titles, descriptions, thumbnails? Content signals let us recommend new videos that nobody has watched yet (the cold start problem).
- Is the audience global, with many languages? Affects text features and whether one model serves all regions.
- Are there constraints beyond engagement? Child accounts, licensing by region, content policy. These usually become filters in the re-ranker.

Each answer either sizes something, enables something, or forbids something. A question like "what programming language does the team use" does none of those, so it doesn't belong here.

In an interview you often won't get a full answer. That's fine. State an assumption and move on: "I'll assume 100 million videos, 100 million daily users, a 200 ms budget for the page, and that we log impressions and watch time." The interviewer can correct you, and you've shown that you know which numbers matter.

## From business goal to ML objective

A business goal is what the company wants: more people coming back, more hours of satisfied viewing, more subscriptions renewed. None of these can be a training target directly. They happen over weeks, they depend on many things besides recommendations, and a single impression tells you nothing about them.

An ML objective is the short-term, per-example proxy that a model can learn from logged data. The art is choosing a proxy that moves in the same direction as the business goal, and doesn't have an easy way to move without it.

```mermaid
flowchart LR
  BG["Business goal<br/>retention, satisfied hours"] --> ON["Online metric<br/>watch time per user"]
  ON --> OBJ["ML objective<br/>P of half-watch"]
  OBJ --> LBL["Label per impression<br/>watched at least 50%"]
```

*Each arrow is a translation that loses something. The business goal is slow and causal; the label is fast and local. The design is only as good as the weakest translation.*

Requirements and constraints get written down here too, because they limit which objectives are practical. A short list for our example:

- **Scope:** personalised homepage, no text query, logged-in users plus a fallback for logged-out ones.
- **Scale:** about 100M videos, about 100M daily users, peak traffic several times the average.
- **Performance:** about 200 ms end to end for the page, which leaves the ranking model tens of milliseconds.
- **Data:** impression, play and watch-duration logs; video metadata; user profiles with privacy limits.
- **Constraints:** policy and licensing filters, child-safe mode, freshness of new uploads.

None of these are unusual. Writing them down is what makes the later trade-offs defensible, because every "I chose X" can point to one of these lines.

## Choosing the objective, and how each one fails

For an engagement product there are four obvious candidates. Every one of them is a reasonable proxy, and every one of them can be gamed by the model in a specific way. The job is to pick the one whose failure you understand and can guard against.

| Objective | What it rewards | How it goes wrong | Usual guard |
|---|---|---|---|
| Clicks | Thumbnails and titles that attract a tap | Clickbait: high CTR, short watches, users feel misled | Watch-time guardrail, penalise quick bounces |
| Completions | Videos people finish | Bias toward short videos, since a 30-second clip is easy to complete | Normalise by length, or mix with watch time |
| Total watch time | Long viewing | Bias toward long videos and autoplay loops; can reward passive, regretted viewing | Satisfaction surveys, "not interested" counter-metric |
| Relevance proxy | A defined positive signal, such as half-watch or like | Depends on the definition; harder to explain, needs tuning | Calibrate the definition against surveys and retention |

*Four objectives, four failure modes. No option is free of bias; the relevance proxy wins mainly because you choose its definition and can change it.*

Clicks are the easiest to measure and the easiest to game. Completions over-reward short content. Watch time is closer to what the business wants, and some large platforms have reported optimising for it; Covington et al. describe ranking YouTube candidates by expected watch time in ["Deep Neural Networks for YouTube Recommendations"](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) (2016). But raw watch time favours long videos and can't tell enjoyment from a video left playing in another tab.

The fourth option is to define relevance yourself from implicit and explicit signals. For this series, a positive is **an impression followed by watching at least half of the video**. Half-watch is normalised by length, so it doesn't favour short or long videos as strongly. It ignores clicks that bounce. It is available on every impression, so labels are plentiful. You can extend it later, for example counting a like or a share as positive too, or weighting positives by watch duration.

It still fails in ways worth naming. A two-minute video reaches 50% in a minute; a two-hour film needs an hour, so long content gets fewer positives. And half-watch says nothing about whether the viewer was glad they watched. These are the reasons the online metrics in [Part 2](/posts/ml-system-design/mlsd-2-metrics) include counter-metrics and not only engagement.

Real systems often train several heads at once (click, half-watch, like, "not interested") and combine them with weights in the ranker. That is a sensible next step, and worth mentioning, but start with one objective you can defend. A weighted mix of four heads is a decision about values, and someone has to own those weights.

## The objective in one sentence

Once the objective is chosen, write it as one sentence that names four things. If a listener can't extract all four, the sentence isn't done.

> Given a user and the request context, score candidate videos by the probability that the user watches at least half of the video if shown it, and return the top ones as a ranked list.

```mermaid
flowchart LR
  I["Input<br/>user ID, context"] --> M["Model"]
  M --> O["Output<br/>ranked videos with scores"]
  L["Label<br/>half-watch after impression"] -.->|"trains"| M
  K["Category<br/>ranking, trained as<br/>binary classification"] -.-> M
```

*The four parts of the objective sentence. Input and output define the interface; label and category define how the model learns.*

- **Input:** the user (ID, history, profile) and context (time, device, country). No query.
- **Output:** a ranked list of videos with relevance scores.
- **Label:** 1 if an impression led to a watch of at least 50% of the video, else 0.
- **Category:** a recommendation or ranking problem, trained pointwise as binary classification on (user, video) pairs.

The category matters more than it looks. "Binary classification" tells the interviewer which loss you'll use (log loss), which offline metrics apply, and that you'll need negatives. Calling it "a recommendation system" without the training framing leaves all of that open.

There are other valid framings. You could predict watch time directly as regression, or train pairwise ("this video should rank above that one"), or listwise. Pointwise classification is the simplest to train, calibrate and debug, and calibrated probabilities are easy to combine with other signals later. My rule of thumb is to start pointwise and move to pairwise or listwise only if a clear offline-to-online gap shows the ordering is the problem.

## Do we need ML at all?

It's worth asking even when the answer is obviously yes, because it forces you to name the baseline. ML costs money in three places: collecting and labelling data, the compute for training and serving, and the engineering to keep it all running and monitored. It pays off when the decision is made many times, the right answer differs by person or context, and hand-written rules can't keep up.

```mermaid
quadrantChart
  title When ML earns its cost
  x-axis Few decisions --> Many decisions
  y-axis Same answer for all --> Personal answer
  quadrant-1 Use ML
  quadrant-2 Rules plus some personalisation
  quadrant-3 Rules or lookup table
  quadrant-4 Popularity or heuristics
  Homepage recs: [0.9, 0.9]
  Trending row: [0.85, 0.2]
  Editorial banner: [0.15, 0.25]
```

*ML wins when decisions are many and personal. A trending row for everyone is a counting job; a single editorial banner is a human job.*

For the homepage, the answer is yes: billions of impressions a day, each personal, over a catalogue no editor could curate. But parts of the page don't need ML. A "trending now" row can be a count of recent views with some spam filtering. A "continue watching" row is a database query. Saying so shows judgement, and those simple sources become candidate generators in the funnel anyway.

The non-ML baseline also tells you what the model has to beat. "Most popular in your country this week" is a surprisingly strong homepage, and any learned system that can't beat it in an A/B test shouldn't ship.

## Assumptions to say out loud

Close the framing step with a short list of assumptions, so the interviewer knows what you're designing against and can push back on any of them.

- About 100M videos and 100M daily active users, global, many languages.
- About 200 ms latency budget for the homepage response.
- Impressions, plays and watch durations are logged and joinable by request ID.
- Videos have titles, descriptions, tags and thumbnails; some have transcripts.
- Positive label is a half-watch after an impression; negatives are impressions without one.
- Policy, licensing and child-safety rules exist and must be enforced as hard filters.

Then summarise in one line before moving to metrics: "So we're ranking candidate videos by probability of a half-watch, for a personalised homepage, under 200 ms, trained on our own impression logs."

## In an interview

**Why not just maximise clicks?** Clicks are easy to game with misleading thumbnails. I'd keep CTR as a monitored metric but train on a label that requires actual watching.

**What if the interviewer says the goal is revenue?** Then ask how revenue is earned (ads per minute, subscriptions). For ads, watch time maps closer to revenue; for subscriptions, retention does, which pushes toward satisfaction signals over raw engagement.

**How would you know if your label is wrong?** Compare it against a slower, truer signal: surveys asking "was this a good recommendation", or 30-day retention. If the label and those signals disagree, change the label.

**Why classification and not regression on watch time?** Classification gives calibrated probabilities, is less sensitive to a few very long sessions, and fits standard ranking metrics. Regression on watch time is a fine second head.

## What I'd remember

**Every clarifying question should change a decision.** If you can't name the decision, state an assumption instead and keep going.

**The objective sentence names input, output, label and category.** If any of the four is missing, the design downstream will wobble.

**Every engagement objective fails somewhere.** Clicks reward clickbait, completions reward short videos, watch time rewards long ones. Pick the failure you can guard against.

**A defined relevance label gives you control.** Half-watch after an impression is the running choice here because you can see its biases and change its definition.

**Name the non-ML baseline.** "Popular in your country" is the thing to beat, and the parts of the page that need no model at all.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
