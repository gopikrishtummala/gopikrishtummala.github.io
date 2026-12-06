---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:09:00Z
title: "ML System Design Case Study: Design a Multimodal Video Search System"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - search
  - multimodal
description: "Designing text-to-video search that looks at what is in the video as well as its title and tags: frame-level versus video-level encoders, a joint text-video embedding space trained contrastively, fusing that visual path with keyword search, and the ranking that sits on top."
track: ML System Design
series_id: mlsd-case-studies
series_order: 9
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*How to design search that finds a video by what happens in it, not only by what the uploader typed in the title.*

---

Someone types "dog catching a frisbee on the beach" into a video platform's search box. The best match was uploaded an hour ago with the title "IMG_4471" and no tags. A keyword index will never find it, because none of the query's words appear anywhere in its metadata. The video itself, though, is exactly what the user asked for: a dog, a frisbee, sand, a catch.

That gap is the whole reason for multimodal video search. Keyword search over titles, descriptions and tags is cheap, precise and well understood, but it only knows what uploaders chose to write. A visual path that embeds the video's frames and the query's text into the same space can match on content. The interview question is how to build both, how to combine them, and what each one costs.

The running example for this post: a video-sharing platform with about a billion videos and about 50 million daily active users (illustrative numbers). We have roughly 10 million pairs of (video, text query) that we can treat as relevance labels, and every video has a title, description and tags. Search is not personalised. Results should come back in a few hundred milliseconds.

## The idea in one picture

```mermaid
flowchart TB
  Q["Text query"] --> TE["Text encoder"]
  Q --> KW["Keyword search<br/>inverted index over<br/>titles, tags, descriptions"]
  TE --> ANN["ANN search over<br/>video embeddings"]
  V["Video catalogue<br/>~1B videos"] -. "offline: video encoder" .-> IDX["Video embedding index"]
  IDX --> ANN
  ANN -->|"~500 candidates"| F["Fusion and ranking"]
  KW -->|"~500 candidates"| F
  F --> RR["Re-ranking<br/>policy, freshness, dedup"]
  RR -->|"~20 shown"| R["Results page"]
```

*Two retrieval paths, one ranked list. The visual path matches content and handles videos with poor metadata; the keyword path is precise when the query names something literal, like a channel or a song title. Fusion decides how much to trust each.*

The rest of the post walks the formula in compressed form, then spends most of its time on the three decisions that matter: how to encode video, how to train the joint space, and how to fuse the two paths.

## Frame the problem

The ML objective is: given a text query, return a ranked list of videos ordered by relevance. Inputs are the query string; outputs are video IDs with scores. It is a retrieval and ranking problem, and in the language of the [formula](/posts/ml-system-design/ml-system-design-formula) it is a search funnel with two candidate generators instead of one. [Part 1](/posts/ml-system-design/mlsd-1-problem-framing) covers how to get to that sentence; the only clarifying questions that change this design are whether we may use metadata (yes), whether results are personalised (no, which removes the user tower entirely), and how many languages we must support (which decides the text encoder).

For metrics, the shape of the labelled data decides the offline choice. Each evaluation example is one query with one known relevant video, so the natural question is "how high did that video rank?" Mean reciprocal rank (MRR, the average of one over the rank of the first relevant result) answers it directly. Recall@k for each retrieval path matters too, because a video the retriever misses can never be ranked. Precision@k and nDCG need graded labels for several videos per query, which we don't have yet.

Online, click-through rate is the obvious choice and the wrong primary one, because clickbait thumbnails win clicks without being relevant. Total watch time from search sessions tracks relevance better: people keep watching what they actually wanted. I would add counter-metrics such as "query reformulated within 30 seconds" (the user didn't find it) and zero-result rate. [Part 2](/posts/ml-system-design/mlsd-2-metrics) covers why offline and online metrics disagree.

## How to encode a video

This is the first real decision. A text query is a short string and any modern text encoder handles it well. A video is minutes of frames plus audio, and turning that into one vector is where the cost lives.

```mermaid
flowchart TB
  subgraph FL["Frame-level"]
    direction LR
    A1["Decode video"] --> A2["Sample frames<br/>e.g. 1 per second"] --> A3["Image encoder<br/>per frame"] --> A4["Pool<br/>mean or attention"] --> A5["Video vector"]
  end
  subgraph VL["Video-level"]
    direction LR
    B1["Decode video"] --> B2["Clip of frames"] --> B3["Spatio-temporal encoder<br/>3D conv or video transformer"] --> B5["Video vector"]
  end
```

*Frame-level encoders treat a video as a bag of images and average them. Video-level encoders see frames together and can learn motion, at a much higher compute cost per video.*

Frame-level encoding samples a handful of frames, runs an image encoder on each, and pools the results. It is cheap, and it can reuse a strong pretrained image-text model such as CLIP ([Radford et al. 2021](https://arxiv.org/abs/2103.00020)), whose image and text towers already share an embedding space. CLIP4Clip ([Luo et al. 2021](https://arxiv.org/abs/2104.08860)) showed that this simple recipe, CLIP per frame plus pooling, is a strong baseline for text-to-video retrieval. The limit is time: a mean of frames cannot tell "a person sitting down" from "a person standing up," because both contain the same frames in a different order.

Video-level encoding feeds a clip of frames to a model that attends across space and time, such as ViViT ([Arnab et al. 2021](https://arxiv.org/abs/2103.15691)). It captures actions and motion, which matters for queries built around verbs. It costs several times more per video to run and needs video-text training data, which is scarcer than image-text data.

| Encoder choice | What it captures | Indexing cost for ~1B videos | Where it breaks |
|---|---|---|---|
| Metadata text only | What the uploader wrote | Very low | Untitled or mislabelled videos, spam tags |
| Frame-level, pooled | Objects, scenes, on-screen text | Moderate | Actions that depend on order, long videos with many scenes |
| Video-level | Objects plus motion and actions | High | Cost, scarce training data, very long videos |

*An illustrative comparison. Most designs I'd defend start frame-level and add video-level only for queries or content where motion matters.*

Two practical details belong in the answer. Long videos should be split into segments, each with its own embedding, so a ten-minute video with one beach scene can still match a beach query; retrieval then returns the best segment and the video inherits its score. And the cost to state is indexing, not querying. Encoding a billion videos is a one-time batch job plus a steady stream of new uploads, which is why the cheaper encoder often wins even if the expensive one scores a bit higher offline. The [features part](/posts/ml-system-design/mlsd-5-features) covers the preprocessing (decode, sample, resize, normalise) that sits in front of either encoder.

## Training the joint space

The visual path only works if a query vector and a video vector land near each other when they match. That is a two-tower model, the same shape as in [image search](/posts/ml-system-design/mlsd-case-image-search): a text tower and a video tower, trained so matching pairs have high similarity and non-matching pairs low.

The standard way to train it is contrastive learning over batches. Take a batch of $N$ (query, video) pairs. For each query, its own video is the positive and the other $N-1$ videos in the batch are negatives:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(\mathrm{sim}(q_i, v_i)/\tau)}{\sum_{j=1}^{N} \exp(\mathrm{sim}(q_i, v_j)/\tau)}
$$

In words: push each query's similarity to its own video above its similarity to every other video in the batch, with $\tau$ (a temperature) controlling how sharply the model is punished for near misses. Usually the loss is applied in both directions, query to video and video to query.

Three things make or break this training in practice. Start from pretrained towers, because 10 million pairs is a lot for fine-tuning and very little for learning vision and language from scratch. Use large batches or a memory of recent embeddings, because more negatives per step means a harder, more useful task. And mine hard negatives carefully: two videos of different dogs on beaches are both plausibly relevant to a dog-on-beach query, so a mined "negative" is often an unlabelled positive. [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels) covers that label noise in general; here it shows up as a ceiling on how hard you can push negative mining before the model learns to separate things users consider the same.

Offline evaluation follows from the loss: hold out queries by time, embed all candidate videos, and compute recall@k and MRR. [Part 6](/posts/ml-system-design/mlsd-6-models-and-offline-eval) covers splits and baselines.

## Fusing visual and keyword search

Neither path is enough alone. Keyword search is exact where the visual path is vague: a query for a specific channel name, a product model number or a song title has a right answer that lives in metadata, and an embedding of frames knows nothing about it. The visual path is good where keywords fail: untitled uploads, synonyms, other languages, and descriptive queries about what happens on screen.

```mermaid
flowchart LR
  KW["Keyword candidates<br/>with BM25 scores"] --> U["Union and dedup"]
  VS["Visual candidates<br/>with cosine scores"] --> U
  U --> FE["Features per pair<br/>both scores, ranks,<br/>freshness, quality"]
  FE --> M["Learned ranker"]
  M --> RR["Re-rank<br/>policy and diversity"]
```

*Fusion as a small ranking problem. The two retrieval scores live on different scales, so the ranker learns how to combine them instead of a hand-set weight.*

There are three levels of sophistication, and it helps to name them in order.

The simplest is a weighted sum of normalised scores. It's easy to ship, but BM25 scores (from keyword search) and cosine similarities are on different scales and shift with query length, so the weight that works for two-word queries is wrong for ten-word ones.

A step up is rank-based fusion, such as reciprocal rank fusion, which adds one over (a constant plus rank) from each list. It ignores raw scores entirely, which makes it stable and hard to break, and it is a sensible first launch.

The strongest is a learned ranker that takes both scores, both ranks and other features (video quality, freshness, engagement, whether query terms appear in the title) and predicts relevance. It needs training labels for fused lists, which come from search logs once the system is live. Watch time per result is a reasonable label; [Part 3](/posts/ml-system-design/mlsd-3-architecture) explains why the ranking stage can afford these heavier features when the retrieval stage can't.

After ranking, a re-ranking pass applies rules that aren't relevance: remove policy-violating videos, collapse near-duplicates (re-uploads of the same clip), and keep some freshness so a new upload can appear.

## Serving and what runs offline

Almost all the expensive work is offline. Every new upload is decoded, sampled, encoded and added to the ANN index (approximate nearest-neighbour search, which finds close vectors without comparing against all of them), and its metadata goes into the inverted index. At query time we only encode a short string, run two retrievals in parallel, and rank about a thousand candidates.

A rough latency budget, illustrative: text encoding 10 to 20 ms, both retrievals in parallel 20 to 40 ms, ranking 50 to 100 ms, re-ranking and assembly the rest. Caching embeddings for popular queries removes the encoder cost for a large share of traffic, because query frequency is heavily skewed. [Part 7](/posts/ml-system-design/mlsd-7-serving) covers ANN index choices; at a billion vectors, compressed indexes such as IVF-PQ (clustering plus product quantisation) are the usual trade of a little recall for a lot of memory.

The launch plan is an A/B test against keyword-only search with watch time as the primary metric, and reformulation rate and zero-result rate as guardrails ([Part 8](/posts/ml-system-design/mlsd-8-online-testing)). After launch, the thing to monitor is the index: a new video that waits a day for its embedding is invisible to the visual path for that day, so encoding lag is a metric in its own right ([Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring)).

## Where this question bends the formula

Three things make this question different from a plain [text search](/posts/ml-system-design/mlsd-case-text-search) design.

The first is that candidate generation is a pair of unlike systems. Most of the interesting discussion is about their seam: how to dedupe, how to compare scores, and what to do when they disagree.

The second is that cost sits at indexing time. In a recommender, item embeddings are cheap to compute; here each item is minutes of video, so the encoder choice is as much a budget decision as a modelling one. Re-encoding the whole catalogue after a model upgrade is a project with its own timeline, which pushes teams towards versioned indexes and gradual backfills.

The third is cold start working in reverse. In a recommender, a new item is hard because it has no interactions. Here the visual path helps new items most, because it reads the content directly, while the keyword path depends on metadata that new uploads often lack.

## In an interview

**"Why not generate captions for every video and use text search?"** It's a reasonable baseline and cheaper to explain. The cost is that captions compress the video into whatever the captioner chose to mention, and retrieval quality is capped by caption quality. In practice, generated captions are a good extra input to the keyword index alongside the embedding path.

**"How do you handle audio?"** Speech transcripts go into the keyword index as text. For sound itself (music, a crowd cheering), an audio encoder can add a third tower or a third vector per video, at extra indexing cost.

**"How would you get more labels?"** Search logs. A query followed by a long watch of a result is a weak positive. It's biased towards what the old system showed, so mix in some exploration and keep a human-rated evaluation set.

**"What changes if search becomes personalised?"** Add user features to the ranker, not to the retrieval towers at first. Relevance to the query should stay the main signal.

## What I'd remember

**Two retrieval paths, because each fails where the other works.** Keywords for literal names and metadata, embeddings for content and badly labelled uploads.

**The encoder choice is a budget choice.** Frame-level pooling with a pretrained image-text model is a strong, cheap start; spend on video-level encoders where motion matters.

**Contrastive training needs negatives, and mined negatives are often unlabelled positives.** Push hard negatives only as far as your labels can support.

**Start fusion with ranks, move to a learned ranker once logs exist.** Raw scores from different systems don't share a scale.

**Monitor encoding lag.** A video without an embedding doesn't exist for half of your search system.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
