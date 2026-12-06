---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:04:00Z
title: "ML System Design Case Study: Design a Game Recommendation System"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - recommender-systems
description: "A Steam-like game store recommender, where purchases are rare and expensive but play time is dense and honest. How to turn hours played into implicit-feedback labels, why price, platform and genre shape the design, how session-based sequential models capture what a player wants now, and how reviews become text features."
track: ML System Design
series_id: mlsd-case-studies
series_order: 4
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*Designing recommendations for a PC game store, where a user buys a few games a year but plays for hundreds of hours, and the hours say more than the purchases.*

---

A player buys a strategy game during a sale, plays it for 300 hours, and buys two more games that year. One of them they refund after 40 minutes. The other they never launch. If you count purchases, those three games look equally liked. If you count hours, one of them is the player's favourite game of the decade and the other two tell you something different each.

That gap is what makes game recommendation its own problem. In the [video case study](/posts/ml-system-design/mlsd-case-video-recommendation), every session produces dozens of watch-or-skip outcomes and the item costs nothing. In a game store, the decision you want to influence, a purchase, happens a handful of times a year per user, costs real money, and is effectively one-shot (nobody buys the same game twice). Meanwhile, play time arrives continuously and is a far more honest signal of taste. The design is about using the dense signal to predict the sparse one.

The running example: a Steam-like store with on the order of 100,000 titles and tens of millions of active users (both illustrative), a store front page and a "more like this" row on each game's page, and a business goal of purchases that players keep and play. This post walks the [formula](/posts/ml-system-design/ml-system-design-formula) quickly and focuses on labels from play time, the store-specific features, and session-based recommendation.

## The idea in one picture

```mermaid
flowchart TB
  subgraph signals["Signals, sparse to dense"]
    direction LR
    PU["Purchases<br/>a few per year"]
    WL["Wishlist and follows"]
    PT["Play time<br/>hours per day"]
    SE["Store browsing<br/>this session"]
  end
  signals --> CG["Candidates<br/>similar players, sequence model,<br/>wishlist on sale, new releases"]
  CG --> FL["Filter<br/>owned, platform, age rating"]
  FL --> RK["Ranker<br/>P of purchase that sticks"]
  RK --> SF["Store front"]
```

*Purchases are what the business wants and the rarest thing in the logs. Play time and browsing are dense and tell you what a player enjoys and wants right now. The design trains on the dense signals and ranks for the sparse one.*

## Frame it: what counts as a good recommendation

The objective sentence: given a user and their current session, rank unowned games by the probability the user buys one and goes on to play it. That last clause matters. A purchase followed by a refund or zero hours is a weak win for the business and a bad experience for the player, and a system that optimises raw purchases will learn to push impulse buys during sales.

It helps to lay out the candidate objectives, as the [problem framing post](/posts/ml-system-design/mlsd-1-problem-framing) does in general:

- **Clicks on store pages:** plentiful, but rewards flashy capsule art and trailers.
- **Purchases:** the business outcome, but sparse, price-sensitive, and noisy (gifts, bundles, sale impulse).
- **Hours played after purchase:** an honest measure of enjoyment, but biased toward long games; a great six-hour story game looks worse than a mediocre endless one.
- **Kept purchases:** bought and played past some threshold, not refunded. My choice for the main target.

Clarifying questions that change the design: does the store sell free-to-play games, where "purchase" means install and the money comes later? Do users have friends whose libraries we can see? Can we observe play time for games bought elsewhere? And what are the surfaces: front page, game page, post-purchase, sale events? Each has a different intent.

## Turning play time into labels

Play time is implicit feedback (behaviour you observe, not a rating the user gives). It's dense, it's hard to fake, and it covers every game a user owns. It is also messy. Some games are meant to be finished in eight hours. Some are left running idle overnight. A game played for two hours and then never opened again could be a disappointment or a complete short game.

So raw hours make a poor label. Normalise them first. Compare a user's hours on a game to the typical hours for that game: 20 hours on a game whose median player puts in 5 is strong enthusiasm, while 20 hours on a game whose median is 150 is lukewarm. Percentile of play time within the game, or hours relative to the game's median, removes most of the length bias. Recency and continued play (still launching it a month later) add information that total hours hide.

The classic way to use such signals in collaborative filtering is to separate preference from confidence, from Hu, Koren and Volinsky's 2008 paper on implicit-feedback collaborative filtering. Preference is binary: did the user play the game at all. Confidence grows with how much they played:

$$
c_{ui} = 1 + \alpha \log\left(1 + \frac{h_{ui}}{\epsilon}\right)
$$

In words: every owned-and-played game counts as a positive, but heavily played games count much more in the loss, with a log so that the 300-hour game doesn't drown out everything else. $h_{ui}$ is (normalised) hours, and $\alpha$ and $\epsilon$ are tuned. Unplayed games in the catalogue count as weak negatives, with low confidence, because not owning a game isn't the same as disliking it.

That gives you a model of taste from the dense signal. The ranker then predicts the sparse outcome, a kept purchase, using the taste model's embeddings and scores as features. This two-step split is the main thing that separates this design from the video one, where the engagement label and the business outcome are close to the same event.

```mermaid
flowchart LR
  H["Play time on<br/>owned games"] --> T["Taste model<br/>implicit CF or two-tower"]
  T -->|"embeddings and scores"| R["Purchase ranker"]
  S["Store context<br/>price, discount, platform"] --> R
  R --> Y["P of kept purchase"]
```

*Two models, two signals. The taste model learns from millions of play-time records; the purchase ranker learns from far fewer purchase records, but starts from what the taste model already knows.*

## Store features: price, platform, genre, reviews

A game store has features a video platform doesn't, and some act as hard constraints.

**Ownership** is the first filter. Never recommend a game the user owns. Bundles and editions complicate this (the deluxe edition of a game they own, or a bundle containing two games they own), so the catalogue needs a mapping between base games, editions, add-ons and bundles. Add-ons are their own case: downloadable content for a game the user has played for 100 hours is one of the strongest recommendations you can make, and for anyone else it is useless.

**Platform** is a hard constraint too. A Windows-only game recommended to a user on a Linux handheld is a wasted slot and possibly a refund. Filter on compatibility with the user's devices, or at least feature it heavily.

**Price** matters more here than in almost any other recommender, because the user pays per item. Useful features include the price, the current discount, the user's typical spend and whether they mostly buy during sales, and whether the game is on their wishlist. Wishlisted games going on sale are such a strong candidate source that they often deserve their own row. The trap is that discounts change the label distribution: purchase rates jump during sales, so a model trained mostly on sale periods will over-predict at full price unless discount is a feature.

**Genre and tags** describe what a game is: strategy, roguelike, co-op, story-rich. Community tags are especially useful because players apply them, and they capture things like "difficult" or "relaxing" that a publisher's genre won't. Represent them as multi-hot vectors or learned tag embeddings, and build user profiles as weighted averages of the tags of games they played (weighted by normalised hours, again).

**Reviews** are text features, and a rich source. A game's reviews say what players liked and disliked in their own words. Embed them with a pretrained text encoder and aggregate per game, perhaps separately for positive and negative reviews, to get a content representation that reflects how the game is experienced rather than how it's marketed. The share of recent reviews that are positive is a strong quality signal, and its trend catches games that improved after patches or broke after an update. Two cautions: review bombing (a burst of negative reviews about something unrelated to gameplay) can swing these features, so smooth them over time; and the reviews a user wrote are a strong signal about that user, if they've written any.

Content features like tags and review embeddings also handle cold start for new releases, which have no play time yet. The [features post](/posts/ml-system-design/mlsd-5-features) covers how to represent text and multi-hot features.

## What the player wants right now

Taste is long-term: this player likes deep strategy games. Intent is short-term: right now they are browsing cosy farming games, maybe because a friend recommended one. A model built only on long-term play history will keep showing strategy games and miss the moment.

Session-based recommendation models the sequence of recent actions (store pages viewed, games wishlisted, searches) and predicts the next item of interest. The early neural approach used recurrent networks over click sessions (GRU4Rec, [Hidasi et al. 2015](https://arxiv.org/abs/1511.06939)); self-attention models such as SASRec ([Kang and McAuley 2018](https://arxiv.org/abs/1808.09781)) do the same with a transformer-style encoder and are now a common default. The input is a sequence of item embeddings with positions; the output is a score for each candidate as the next item. The [attention post](/posts/fundamentals/transformers-attention-mechanism) explains the mechanism.

```mermaid
sequenceDiagram
  participant P as Player
  participant S as Store
  participant M as Sequence model
  P->>S: views two farming sims
  P->>S: searches cosy co-op
  S->>M: recent sequence of item embeddings
  M->>S: next-item scores
  S->>P: more cosy co-op games, a wishlisted one on sale
```

*Session intent overrides long-term taste for the length of a session. The sequence model is one candidate source among several, so the strategy games still appear, just lower down.*

In this design the sequence model is a candidate source and its output is a ranker feature, next to the taste model, wishlist-on-sale, similar-players, and new releases in favourite tags. The ranker decides how much to trust session intent versus long-term taste, and it learns that a long, focused session deserves more weight than one stray click.

Play sequences add a second sequential signal over longer timescales: players often move through a genre (one roguelike, then a harder one) or follow a studio. Ordering the library by first-launch time and training the sequence model on it as well can capture that progression.

## Where this question bends the formula

**The catalogue is small, the signal is skewed.** With around 100,000 titles, retrieval is less of a bottleneck than in video; you could even score a large fraction of the catalogue with a medium model. The real constraint is that play time is concentrated: a few hundred popular games account for most hours. Collaborative signals are strong for those and weak for the long tail of indie titles, so content features (tags, reviews, developer) carry the tail.

**Labels arrive late and get reversed.** Whether a purchase "stuck" is only known after the refund window and a few weeks of play. Train the purchase ranker on outcomes that are old enough to be settled, and accept that the newest data is not usable yet. The [data and labels post](/posts/ml-system-design/mlsd-4-data-and-labels) discusses delayed labels.

**Sale events shift everything.** Traffic, purchase rates and price sensitivity change for the days of a big sale. Watch the model's calibration during sales, consider sale-specific features or models, and don't evaluate an A/B test across a period that starts in a sale and ends outside one. [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) covers drift monitoring.

**Fairness to developers is a product concern.** A store recommender can make or break small studios. Reserving some exposure for new and lesser-known games, as with fresh uploads in the video case, is partly exploration and partly a policy decision about the store's ecosystem.

## In an interview

**"Why not recommend the top sellers?"** That's the baseline. It ignores taste, platform and ownership, and it buries new and niche games. Use it for brand-new users and as a candidate source.

**"How is this different from video recommendations?"** The business outcome is sparse, costly and one-shot, while play time is dense; price and platform are constraints; and the catalogue is small enough that retrieval is not the main problem.

**"How would you evaluate offline?"** Train on purchases up to a date, then measure recall@k and nDCG for kept purchases in the following weeks, plus coverage of the long tail.

**"What about free-to-play games?"** The purchase is free, so the label becomes playing past the first sessions, and later in-game spending, which is a separate prediction problem.

## What I'd remember

**Learn taste from play time, rank for purchases.** The dense signal trains the taste model; the sparse business outcome trains the ranker on top of it.

**Normalise hours by the game.** Raw hours favour long games; hours relative to the game's typical play time measure enthusiasm.

**Ownership, platform and price are constraints.** Filter what the user owns or can't run, and treat price and discount as first-class features.

**Session intent beats long-term taste for the length of a session.** A sequence model over recent browsing is one candidate source and one ranker feature.

**Reviews are the richest content signal.** They describe the game as players experience it, and they carry new releases until play time arrives.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
