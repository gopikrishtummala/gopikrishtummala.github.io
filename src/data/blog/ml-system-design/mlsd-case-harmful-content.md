---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:10:00Z
title: "ML System Design Case Study: Design a Harmful Content Detection System"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - trust-and-safety
  - multimodal
description: "Designing multimodal harmful content detection for a social platform: early versus late fusion, one model with a head per harm category, rare positives and expensive human labels, thresholds that depend on severity, adversarial users, appeals and review queues, and how to measure prevalence."
track: ML System Design
series_id: mlsd-case-studies
series_order: 10
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*How to design a system that finds harmful posts among hundreds of millions a day, when positives are rare, labels are expensive and some users are actively trying to fool you.*

---

A post goes up with a photo of a crowd and the caption "this is what they deserve." The photo alone is a news image. The caption alone is a vague complaint. Together, posted in reply to a thread about a specific group, they are a threat. A text classifier passes it, an image classifier passes it, and within an hour it has been shared thousands of times.

Harmful content detection looks like a classification problem, and at its core it is. But almost everything that makes it hard sits outside the classifier: meaning that only appears when modalities are combined, positives that are a tiny fraction of traffic, labels that cost a human's time and attention, users who adapt to whatever you deploy, and the fact that every decision is an action on a real person's post that they can appeal.

The running example: a social platform with about 500 million new posts a day (illustrative), each with text and optionally images or video. We care about several harm categories (violence, nudity, hate speech, harassment, self-harm), the platform supports many languages, and we have a review team that can label on the order of tens of thousands of posts a day. That last number is the one that shapes the design.

## The idea in one picture

```mermaid
flowchart TB
  P["New post<br/>text, image, video"] --> H["Hash match against<br/>known violating content"]
  H -->|"match"| X["Remove"]
  H -->|"no match"| M["Multimodal model<br/>shared encoder, one head<br/>per harm category"]
  M --> D{"Score vs threshold<br/>per category and severity"}
  D -->|"high confidence"| X
  D -->|"uncertain"| Q["Human review queue<br/>ordered by expected harm"]
  D -->|"medium, low severity"| DM["Demote in feeds"]
  D -->|"low"| OK["Publish normally"]
  Q --> L["Labels"]
  X --> AP["Appeals"]
  AP --> L
  L -. "retraining" .-> M
```

*A classifier sits in the middle, but the design is the routing around it. Scores turn into different actions depending on category and confidence, and every human decision becomes training data.*

## Frame the problem

The ML objective: given a post, predict the probability that it violates each harm policy. The input is the post (text, images, video) plus context about it; the output is a vector of probabilities, one per category. The category is multimodal, multi-label classification. Asking for a probability per category, rather than a single "harmful" score, is a decision worth defending early: different categories carry different penalties, different review teams, and different explanations to the user whose post was removed.

Clarifying questions that change the design here: which harm categories, because each needs a written policy before it can have labels; whether user reports exist, because they are the cheapest labels we'll get; how many human reviewers there are, because that caps the review queue; and whether decisions must be explained, which pushes towards per-category outputs. [Part 1](/posts/ml-system-design/mlsd-1-problem-framing) covers turning a policy goal into an objective like this.

For offline metrics, positives are rare, so accuracy is meaningless (a model that never flags anything is 99.9% accurate). PR-AUC per category (the area under the precision-recall curve, which ignores the flood of easy negatives) is the main offline number, plus precision and recall at the operating threshold you actually plan to use. ROC-AUC tends to look flattering when negatives dominate.

Online metrics are where this problem is unusual, and I'll come back to them in their own section. The headline is prevalence: of all the views on the platform, what fraction were views of violating content? [Part 2](/posts/ml-system-design/mlsd-2-metrics) covers the general offline-online gap.

## Early fusion, late fusion, and one model with many heads

The first build decision is how to combine modalities.

```mermaid
flowchart TB
  subgraph LF["Late fusion"]
    direction LR
    T1["Text"] --> TM["Text classifier"] --> S1["Score"]
    I1["Image"] --> IM["Image classifier"] --> S2["Score"]
    S1 --> C1["Combine scores"]
    S2 --> C1
  end
  subgraph EF["Early fusion"]
    direction LR
    T2["Text encoder"] --> FU["Fused representation"]
    I2["Image encoder"] --> FU
    FU --> HD["Classifier on<br/>the combination"]
  end
```

*Late fusion judges each modality alone and combines verdicts; early fusion combines representations and judges the whole post. Only early fusion can catch harm that exists in the combination.*

Late fusion trains a separate classifier per modality and combines their scores. It's simple, each model can be trained on its own data, and a team can improve the image model without touching the text one. Its blind spot is exactly the crowd-photo example: when each part is harmless and the combination is not, no individual score is high. It also needs labels per modality, which are harder to get than labels per post.

Early fusion encodes each modality with a pretrained encoder (a multilingual text model, an image encoder such as CLIP's, a video encoder), combines the embeddings, and classifies the combination. It sees the post as a reader does. The costs are training complexity and a known failure: one modality can dominate. If the image encoder makes training loss fall faster, the model can learn to ignore the text. Remedies include gradient blending ([Wang et al. 2019](https://arxiv.org/abs/1905.12681)), which weights each modality's contribution by how well it generalises, and modality dropout during training.

I'd choose early fusion, and keep strong single-modality signals as extra inputs. Combination harm is the reason the problem is multimodal in the first place.

The second decision is how to structure the outputs. One binary "harmful" classifier is easy but can't explain itself and mixes categories with very different base rates. A separate model per category multiplies training, serving and maintenance cost by the number of categories. The design I'd defend is **one shared model with a classification head per category**: shared layers learn what all harms have in common (hostile tone, graphic imagery), and small task-specific heads specialise. A rare category such as self-harm benefits most, because its head reuses representations learned from the more plentiful categories. The loss is the sum of a binary cross-entropy per head, often with focal loss ([Lin et al. 2017](https://arxiv.org/abs/1708.02002)) to stop the easy negatives from swamping the gradient.

The trade-off of sharing: retraining for one category retrains them all, and a change that helps hate speech can quietly hurt nudity. That means per-category regression tests before every release. [Part 6](/posts/ml-system-design/mlsd-6-models-and-offline-eval) covers that kind of offline evaluation.

Features beyond the content matter too, and [Part 5](/posts/ml-system-design/mlsd-5-features) has the general toolkit. The author's history (prior violations, account age), early engagement on the post (a sudden spike of reports, comment text), and context such as the thread it replies to are often more predictive than the pixels. They also raise fairness questions, because history-based features can penalise groups that are over-reported.

## Labels: rare, expensive, and biased

This is where the design spends most of its effort, as [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels) argues for most real systems.

There are two label sources with opposite strengths. User reports are plentiful and fast but noisy: people report posts they disagree with, coordinated groups mass-report targets, and most harmful content is never reported at all. Human review by trained raters is accurate but slow and expensive, and reviewing graphic content takes a real toll on the people doing it, which is a reason in itself to spend their time carefully.

The usual split is to train on a mix that leans on reports and past decisions, and to evaluate only on carefully reviewed samples. If the evaluation set is built from reports, it inherits their blind spots, and you'll measure your ability to find what users already find.

Because positives are rare, random sampling for labelling wastes most of the budget on obviously fine posts. Spend it where the model is uncertain or where a mistake would be costly. That is active learning, and it means the review queue is a labelling tool as well as an enforcement tool. The caveat is that labels chosen by the model are a biased sample, so keep a separate stream of randomly sampled posts for measurement.

## Thresholds, actions and the review queue

A probability is not a decision. The step from score to action is where precision and recall get traded, and the right trade depends on how bad the harm is.

| Severity | Example categories | Cost of a miss | Cost of a false flag | Typical policy |
|---|---|---|---|---|
| Highest | Child safety, credible threats of violence | Severe, possibly irreversible | Real, but recoverable on appeal | High recall; act on lower scores, route the rest to urgent review |
| Medium | Graphic violence, hate speech | Significant at scale | Silencing legitimate speech, news and counter-speech | Remove only at high confidence, review the uncertain band |
| Lower | Borderline content, spam-like posts | Small per post | Frustration, loss of trust | Demote in feeds rather than remove |

*An illustrative policy. The point is that each category gets its own threshold and its own action, chosen from the asymmetry of its errors, not one global cut-off.*

Demotion deserves a mention because it widens the options. For uncertain or borderline posts, reducing distribution limits the damage of a miss while keeping the cost of a false flag low. The post stays up; it just isn't pushed into feeds.

The review queue is a scarce resource, so its order matters more than its size. Sorting by model score sends reviewers posts that are obviously violating, which the model could have actioned alone. A better priority is expected harm prevented:

$$
\text{priority} = P(\text{violation}) \times \text{severity} \times \text{expected future views}
$$

In words: review first the posts that are likely bad, would be very bad, and are about to be seen by many people. A probably harmful post with a few views can wait; a possibly harmful post going viral cannot. The view forecast is a small model of its own.

```mermaid
flowchart LR
  S["Scored posts"] --> P["Priority =<br/>probability x severity<br/>x forecast views"]
  P --> QQ["Review queue"]
  QQ --> R["Reviewer decision"]
  R --> E["Enforce or restore"]
  R --> LB["Label store"]
  E --> AP["User appeal"]
  AP --> R2["Second review"]
  R2 --> LB
```

*The human loop. Reviewer decisions and appeal outcomes both flow back as labels, and appeals are the system's most honest signal about false positives.*

Appeals close the loop. A user whose post was removed can ask for a second look, and the share of appeals that are upheld (the removal is reversed) is a direct estimate of false positives in what users chose to contest. Overturned decisions are some of the most valuable training examples you will get.

## Measuring prevalence, and the adversary

Most online metrics for this system are counts of actions: posts removed, reports received. They move with enforcement effort as much as with actual harm. Removing twice as many posts could mean the model got better or that twice as much harm was posted.

Prevalence fixes that. Sample views uniformly from all views on the platform, have reviewers label the sampled posts, and report the fraction that violated policy. Sampling views rather than posts weights each post by how many people saw it, which is what harm actually scales with. The cost is that a rare category needs a large sample for a tight estimate, so prevalence for rare harms is reported with wide confidence intervals and over longer windows. Alongside it I'd track the proactive rate (the share of actioned content found by the system before any user reported it) and the appeal overturn rate.

The adversary is what makes this different from most classification problems. Once a filter is live, people probe it: misspelled slurs, text rendered inside images to dodge text models, slightly cropped or recoloured copies of known images, coded language that shifts every few weeks. Several defences help and none is complete:

- **Hash matching:** perceptual hashes of known violating images and videos catch re-uploads cheaply, before any model runs.
- **OCR and speech transcription:** pull text out of images and audio so the text path sees it.
- **Behavioural signals:** new accounts posting at high rates, coordinated networks, which are often easier to detect than the content itself.
- **Fast retraining:** a pipeline that can take a new evasion pattern from first reports to a deployed model in days, not months.

Monitoring follows from this. Watch score distributions per category and language, the gap between user reports and model flags (a rising share of reported-but-unflagged posts is often the first sign of a new evasion), and appeal overturn rates by category. [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) covers drift detection in general; here, drift is often deliberate.

## Where this question bends the formula

There's no funnel. Every post must be scored, so the latency budget is per post, and it can vary by category: a live stream needs a decision in seconds, an ordinary post can be scored in a few seconds after upload, and a deeper re-check can run later as engagement builds. That's why the [formula hub](/posts/ml-system-design/ml-system-design-formula) lists classification as the main place it bends.

The cost of errors is asymmetric and varies by category, so threshold setting is a policy discussion as much as an ML one, and the interviewer will want to hear that legal, policy and review teams own part of it.

Launching is unusual too. An A/B test where the control group sees more harmful content is uncomfortable, so new models often launch through shadow mode first, compared on reviewed samples, then ramped with prevalence as the main guardrail ([Part 8](/posts/ml-system-design/mlsd-8-online-testing)).

## In an interview

**"Why not one binary classifier?"** It can't tell the user why their post was removed, and it forces one threshold on harms with very different costs. Per-category heads on a shared model cost little more.

**"How do you handle a new harm category with no labels?"** Write the policy, collect a few hundred reviewed examples, and add a head on the shared encoder. Zero-shot scoring with a large vision-language model can bootstrap candidates for review, but I wouldn't let it enforce alone.

**"How do you handle many languages?"** A multilingual text encoder for shared coverage, plus per-language evaluation sets, because a model that is strong in English and weak elsewhere looks fine on a global average.

**"What about bias in human labels?"** Write detailed guidelines, have several reviewers label the same samples, measure agreement, and audit error rates by dialect and community.

## What I'd remember

**Harm can live in the combination.** That's the argument for early fusion, and the example to open with.

**One shared model, one head per category.** Rare categories borrow strength from common ones, and each category gets its own threshold and explanation.

**Human review is the scarcest resource in the system.** Order the queue by expected harm prevented, and treat every decision and appeal as a label.

**Count harm, not actions.** Prevalence measured on sampled views is the metric that doesn't move just because enforcement got busier.

**The data is adversarial.** Plan for evasion from day one: hashes, OCR, behaviour signals, and a retraining pipeline measured in days.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
