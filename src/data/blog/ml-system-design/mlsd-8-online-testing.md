---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:08:00Z
title: "ML System Design, Part 8: Online Testing and Safe Launches"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - ab-testing
  - recommender-systems
description: "Why a better offline score is only a hypothesis, and how to test it on real users without breaking anything: A/B test design (randomisation unit, traffic split, metrics, sample size, duration, novelty and network effects), interleaving for rankers, shadow and canary releases, gradual rollout with rollback, and when a bandit fits better than a fixed test."
track: ML System Design
series_id: mlsd-formula
series_order: 8
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*How to turn an offline win into evidence on real users, one safe step at a time, and what each step can and can't tell you.*

---

The new homepage ranker beats the old one by a clear margin on nDCG over last week's held-out logs. The team is ready to ship. Then someone asks the question that matters: will people actually watch more?

Nobody knows yet. The offline number says the new model agrees better with past behaviour, recorded under the old model's choices. It says nothing about what users will do when the list in front of them changes, whether the gain survives the first week once novelty wears off, or whether the model is fast enough under real traffic. **An offline win is a hypothesis.** Step 8 is the plan for testing it without hurting users if it turns out to be wrong.

This post covers that plan for the video recommender: the ladder from shadow traffic to full launch, how to design the A/B test at its centre, interleaving as a faster screen for rankers, and where bandits replace a fixed experiment.

## The idea in one picture

```mermaid
flowchart LR
  O["Offline win<br/>a hypothesis"] --> S["Shadow<br/>real traffic, no users affected"]
  S --> C["Canary<br/>about 1 percent"]
  C --> A["A/B test<br/>for example 5 to 10 percent"]
  A --> R["Ramp<br/>25, 50, 100 percent"]
  C -. "rollback" .-> X["Old model"]
  A -. "rollback" .-> X
  R -. "rollback" .-> X
```

*Each rung exposes more users only after the previous one has answered its own question: does it run, does it break anything, does it win, does it stay a win at scale. Every rung keeps a one-step path back to the old model. Traffic shares are illustrative.*

## Why offline wins don't always survive

There are three reasons an offline gain can vanish online, and naming them shows you know what the test is for.

The first is the logging bias from [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels). The held-out logs only contain videos the old system chose to show. A new model that surfaces different videos is graded only on the overlap, so offline metrics reward models that agree with the incumbent and can't score its genuine discoveries at all.

The second is a metric gap. nDCG on half-watches is a proxy for what the business wants, such as total watch time and users returning tomorrow. A model can rank individual videos better and still produce a page that is less diverse, more repetitive or tiring to scroll.

The third is the system. The new model might add 30 ms at p99, read a feature that is stale online, or behave oddly on inputs that never appeared in training. None of this shows up offline. That is why the first rungs of the ladder aren't experiments at all.

## Designing the A/B test

An A/B test (a randomised controlled experiment) splits users at random into a control group that keeps the old ranker and a treatment group that gets the new one, then compares outcomes. Randomisation is what lets you read the difference as caused by the model rather than by who happened to be in each group. The design has a handful of decisions, and an interviewer will probe any of them.

```mermaid
flowchart TB
  U["Eligible users"] --> H["Hash of user ID<br/>stable assignment"]
  H --> C["Control<br/>old ranker"]
  H --> T["Treatment<br/>new ranker"]
  C --> M["Primary metric<br/>watch time per user"]
  T --> M
  C --> G["Guardrails<br/>latency, not interested,<br/>creator diversity"]
  T --> G
  M --> D["Decision"]
  G --> D
```

*Assignment by a hash of the user ID keeps each user in the same group across sessions and devices. The decision needs the primary metric to win and every guardrail to hold.*

The unit of randomisation is usually the user. Randomising per request would show one person two different rankers within the same hour, which blurs the effect and spoils metrics like return visits. Per-device randomisation is a fallback for logged-out traffic.

The traffic split doesn't have to be 50/50. For a risky change, 5% treatment and 5% control with the rest untouched limits the blast radius, at the cost of a longer test. The null hypothesis is that the new ranker changes nothing; the test asks whether the observed difference is too large to be chance.

The primary metric is one number you commit to before the test starts, for the homepage something like watch time per user per day. Guardrails are metrics that must not get worse even if the primary metric wins: p99 latency, error rate, "not interested" rate, the share of views going to new creators. Picking the primary metric in advance matters because a test with twenty metrics will show one of them moving by chance.

Sample size is where most people wave their hands. A rough rule for about 80% power at a 5% significance level is

$$
n \approx \frac{16\,\sigma^2}{\delta^2}
$$

users per group, where $\sigma$ is the standard deviation of the metric and $\delta$ the smallest difference you care to detect. In words: halving the effect you want to see quadruples the users you need, and noisy metrics cost more. As an illustration, if watch time per user varies about as much as its own mean, detecting a 1% relative lift needs on the order of 160,000 users per group. With 100 million daily users that is easy to reach. Variance-reduction methods such as CUPED, which adjusts each user's metric using their behaviour before the test, can cut it substantially.

Duration is set by behaviour as much as by sample size. Run for at least one full week so weekday and weekend patterns are both in, and often two. Novelty effects are the reason. Users click on unfamiliar recommendations because they are new, and the lift fades as the novelty does; the opposite also happens, where users dislike change at first. Plotting the treatment effect by day shows which way it is going. Decide the duration up front, and don't stop the test the first day the p-value dips below 0.05; checking repeatedly and stopping on the first good day inflates false positives.

Network effects break the assumption that one user's treatment doesn't affect another user. In a video app this shows up through creators. If the new ranker sends more views to small creators, they may upload more, and control-group users see those uploads too. The two groups are no longer independent, and the measured difference understates or distorts the true effect. The fixes are to randomise by clusters (regions, or groups of connected users), or to alternate treatment over time (switchback tests). Both cost statistical power. For the homepage, I'd mention the risk and measure creator-side metrics as guardrails rather than redesign the test, unless the change is aimed at creators.

Kohavi, Tang and Xu's book *Trustworthy Online Controlled Experiments* (2020) is the standard reference for all of this.

## Interleaving: a faster screen for rankers

A/B tests on watch time are slow because the metric is noisy and users vary a lot. For comparing two rankers there is a much more sensitive method. Interleaving merges both rankers' lists into one list shown to the same user, then credits each watch to the ranker that contributed that video.

```mermaid
flowchart LR
  A["Ranker A list"] --> M["Team-draft merge<br/>alternate picks"]
  B["Ranker B list"] --> M
  M --> U["One list shown<br/>to one user"]
  U --> W["Credit each watch to<br/>the ranker that placed it"]
  W --> P["Preference<br/>A or B"]
```

*Team-draft interleaving, like picking sides for a game: the rankers take turns adding their best remaining video. Each user compares both rankers directly, so the user-to-user noise that slows an A/B test cancels out.*

Because each user acts as their own control, published comparisons in web search report that interleaving can reach a verdict with far fewer users than an A/B test, by one to two orders of magnitude in some studies. That makes it a good first filter when you have ten candidate rankers and room for two A/B tests.

The limit is what it measures: which ranker users prefer, list position by list position. It can't measure page-level effects such as diversity or session length, or long-term effects such as return visits. Use interleaving to pick the finalists and an A/B test to measure the winner's real effect.

## Shadow, canary and gradual rollout

The rungs around the A/B test answer engineering questions, not product ones.

In a shadow deployment the new model receives a copy of real production requests and computes its answers, but users still see the old model's results. You compare latency, error rates, score distributions and how often the two models agree. It catches missing features, timeouts and crashes on unusual inputs at zero user risk. The cost is running a second serving stack, and the limit is that it says nothing about user behaviour, since nobody sees its output.

A canary release then sends a small slice of live traffic, around 1%, to the new model and watches system health and guardrails closely for hours to a day. It finds the problems that only appear when the model's output changes what users do next, such as a burst of requests for videos the cache has never seen.

After the A/B test wins, a gradual rollout ramps exposure, say 25%, then 50%, then 100%, pausing at each step to confirm the metrics hold at scale and that serving costs grow as expected. Each step needs a rollback plan that is a configuration change, not a deploy: the old model stays loaded and a flag routes traffic back within minutes. Many teams also keep a small long-term holdout group on the old model for weeks after launch, to measure effects that take time to show, such as retention.

| Method | Question it answers | Users affected | What it can't tell you |
|---|---|---|---|
| Shadow | Does it run correctly under real traffic? | None | Anything about user behaviour |
| Canary | Does it break anything when users see it? | About 1% | Whether it wins; too small and short |
| Interleaving | Which of two rankers do users prefer? | Small sample | Page-level and long-term effects |
| A/B test | Does it improve the business metric? | For example 5 to 50% | Effects slower than the test duration |
| Bandit | Which option earns the most while we're still learning? | All traffic, adaptively | A clean, unbiased effect size |

*Each method answers one question well. A launch uses several of them in sequence.*

## When a bandit beats a fixed test

An A/B test is built to estimate an effect cleanly. It spends half its traffic on the losing variant for the whole duration, which is the price of a clean estimate. A multi-armed bandit cares more about earning reward during the test than about measuring it. It shifts traffic toward whichever option is doing better as evidence comes in.

```mermaid
flowchart LR
  P["Belief about each option"] --> C["Choose an option<br/>mostly the best so far"]
  C --> O["Observe reward<br/>watched or not"]
  O --> U["Update belief"]
  U --> P
```

*The bandit loop. Strategies differ in how they balance trying uncertain options (exploration) against using the current best (exploitation): epsilon-greedy explores at a fixed rate, Thompson sampling picks in proportion to the chance each option is best, and UCB favours options whose upper confidence bound is highest.*

Bandits fit well when the options are many and short-lived, and the cost of showing a loser is the main concern. For the homepage that means choosing among thumbnails for a new video, ordering rows, or giving fresh uploads a fair chance at exposure, where an A/B test would end after the video stopped mattering. Contextual bandits extend this by conditioning the choice on user features, which brings them close to the recommender itself.

They fit poorly when you need to know the size of the effect, for example to justify the new ranker's serving cost, or when the reward you care about takes weeks to observe, such as retention. Adaptive allocation also makes the final comparison statistically messier, because the groups were not assigned at random with fixed probabilities. My rule of thumb: bandits for many small, short-lived decisions, A/B tests for the one big decision you need to defend.

## In an interview

*"How long would you run the test?"* At least a week to cover weekly cycles, longer if the daily effect plot shows novelty fading. Sample size sets the minimum, behaviour sets the actual length.

*"The primary metric wins but 'not interested' clicks also rose. Ship?"* No. A guardrail breach blocks launch until you understand it; the ranker may be trading long-term trust for short-term watch time.

*"How would you compare ten candidate rankers?"* Offline first, interleaving to cut to two or three, then one A/B test.

## What I'd remember

**An offline win is a hypothesis.** The logs were written by the old model, and only live users can tell you how they respond to a new one.

**Commit to one primary metric and a set of guardrails before the test.** It protects you from finding a winner by chance among twenty metrics.

**Randomise by user, size the test, and run it for full weeks.** Halving the detectable effect quadruples the sample, and novelty fades over days.

**Shadow and canary are engineering checks.** They catch crashes and latency before any user is exposed to a meaningful change.

**Bandits earn while learning; A/B tests measure.** Use bandits for many short-lived choices and A/B tests for the decision you have to defend.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
