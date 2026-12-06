---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:08:00Z
title: "ML System Design Case Study: Design an Image Search System"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - search
  - representation-learning
description: "How to design image search for both image and text queries: an embedding space learned with contrastive training (SimCLR-style or CLIP-style), where positive pairs come from (augmentations, clicks, captions), approximate nearest-neighbour indexing over billions of images, near-duplicate removal, and the metrics that tell you it works."
track: ML System Design
series_id: mlsd-case-studies
series_order: 8
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*Image search is mostly one decision, what "similar" means, made once at training time through the choice of positive pairs, and then served at scale by a nearest-neighbour index.*

---

A user is looking at a photo of a living room on a visual discovery app and likes the lamp in the corner. They draw a box around it and tap search. Another user types "mid-century brass floor lamp" into the same app. Both expect a grid of lamps that look right within a fraction of a second, picked from billions of images, most of which carry no useful text at all.

There is no query to parse here, and often no metadata to match. The system has to compare pictures with pictures, or words with pictures, directly. The standard way to do that is to map every image (and every text query) to a vector so that things a person would call similar end up close together, then find the nearest vectors quickly. Both halves have a catch. "Similar" is ambiguous (same object? same style? same colour?), and finding nearest neighbours among billions of vectors is a memory and systems problem as much as an ML one.

This post walks the [formula](/posts/ml-system-design/ml-system-design-formula) in compressed form for one running example: search on a visual discovery app with a few billion images (illustrative), supporting both image queries (a photo or a crop) and text queries, with a few hundred milliseconds for the results grid. To keep the problem focused, assume no personalization and that uploaded images have already passed safety checks.

## The idea in one picture

```mermaid
flowchart TB
  subgraph OFF["Offline, indexing"]
    direction TB
    IMG["New images"] --> ENC["Image encoder"]
    ENC --> DD["Near-duplicate check"]
    DD --> IDX["ANN index<br/>sharded, compressed"]
  end
  subgraph ON["Online, per query"]
    direction TB
    QI["Image query<br/>photo or crop"] --> QE1["Image encoder"]
    QT["Text query"] --> QE2["Text encoder"]
    QE1 --> SR["ANN search<br/>top ~1,000"]
    QE2 --> SR
    SR --> RR["Re-rank<br/>dedupe, diversity, filters"]
    RR --> G["Results grid"]
  end
  IDX --> SR
```

*Two pipelines that share one embedding space. Offline, every image is encoded once and indexed; online, the query is encoded by whichever encoder matches its type and looked up in the same index. A text query can only find images if text and image encoders were trained into the same space.*

## Framing: what "similar" means

The business goal is engagement with results: clicks, saves, and for shopping content, purchases. The ML objective: given a query image or text, return images ranked by similarity. The category is ranking, solved with representation learning (training a model so that distance between vectors means dissimilarity) plus nearest-neighbour search.

The question that shapes the whole design is what counts as similar. For the lamp crop, a user probably wants the same kind of object in a similar style, not other photos of living rooms with a similar colour palette. For a shopping use case, they may want the exact product. The definition isn't written down anywhere in the system; it's encoded by which pairs of images the model is trained to pull together. That's why the section on positive pairs is the most important one in this post.

Offline metrics come from a labelled evaluation set of queries with known relevant images. Recall@k checks whether the relevant images appear in the top k at all, which matters most for the retrieval stage; precision@k and mean average precision (mAP) measure how clean the top of the list is; MRR fits cases with one correct answer (find this exact product); nDCG fits graded relevance (same product, same style, same category). Online, the primary metrics are click-through and save rate on results, with time to first click and the rate of searches with no engagement as signals of failure. [Part 2](/posts/ml-system-design/mlsd-2-metrics) covers these metrics in general.

## Learning an embedding space

The encoder is a vision backbone, a convolutional network such as a ResNet or a vision transformer, followed by a projection to an embedding of a few hundred dimensions. Starting from a pretrained model is the norm; training from scratch at this scale rarely pays. The [vision foundation models post](/posts/computer-vision/computer-vision-module-10-vision-foundation-models) covers the backbone families.

**Contrastive training shapes the space.** Each training example is a query plus one positive (an image that should be close) and many negatives (images that shouldn't). The loss pulls the positive towards the query and pushes the negatives away. The common form is InfoNCE.

$$
\mathcal{L} = -\log \frac{\exp(\text{sim}(q, k^{+}) / \tau)}{\sum_{j} \exp(\text{sim}(q, k_j) / \tau)}
$$

In words, this is a softmax classification: out of all the candidates in the denominator, pick the positive. Similarity is usually cosine, and the temperature $\tau$ controls how sharply the model is punished for negatives that come close. The negatives are typically the other examples in the same batch, which is why contrastive methods like large batches: more negatives per step, harder classification, better embeddings.

Two flavours matter for this design.

**SimCLR-style, image to image.** [SimCLR](https://arxiv.org/abs/2002.05709) (Chen et al., 2020) creates the positive by augmenting the query: two random crops, colour changes and blurs of the same image should map to nearby vectors. No labels needed. It learns invariance to exactly the augmentations you choose, which is both its strength and its limit.

**CLIP-style, text to image.** [CLIP](https://arxiv.org/abs/2103.00020) (Radford et al., 2021) trains an image encoder and a text encoder together on image-caption pairs: in a batch of N pairs, each image should match its own caption and not the other N minus 1. The result is one space where a text query and an image can be compared directly, which is what the text-query path needs.

```mermaid
flowchart LR
  subgraph B["One batch of N image-caption pairs"]
    direction TB
    I["N images"] --> IE["Image encoder"]
    T["N captions"] --> TE["Text encoder"]
  end
  IE --> M["N by N similarity matrix"]
  TE --> M
  M --> L["Loss: diagonal pairs<br/>are positives, rest negatives"]
```

*CLIP-style training. Every image in the batch competes against every caption, so a batch of N pairs gives N squared comparisons and N squared minus N negatives for free.*

For our app, a sensible design is to start from a pretrained CLIP-style model so both query types work on day one, then fine-tune the image side on the app's own engagement data so that "similar" matches what users actually click. The cost of fine-tuning is that every change to the encoder means re-embedding the whole collection, which at billions of images is a planned batch job of its own.

## Where positive pairs come from

Since positives define similarity, choosing them is the main modelling decision. There are four sources.

| Positive pair source | What "similar" becomes | Strength | Weakness |
|---|---|---|---|
| Augmentations of the same image | Same image under crops, colour, blur | Free, unlimited, no labels | Not what users mean; real queries differ more than augmentations |
| User clicks: query image, clicked result | What users found worth clicking | Matches user intent at scale | Noisy, sparse for rare queries, biased by the old system's results |
| Captions or titles paired with images | Semantic match between words and pictures | Enables text queries, large data exists | Captions are noisy and often describe context, not content |
| Human labels | Exactly the guideline you write | Clean, controllable | Expensive, slow, doesn't scale |

*Each source teaches a different definition of similarity. A common recipe is to pretrain on augmentations or captions, fine-tune on clicks, and keep human labels for the evaluation set.*

Click-based pairs deserve care. A click on result 1 says less than a click on result 30, because users click the top of a grid more regardless of quality (the same position bias as in the [text search case](/posts/ml-system-design/mlsd-case-text-search)). And the pairs only cover what the old system retrieved, so a fine-tuned model can narrow towards past behaviour. Mixing in augmentation-based pairs and debiasing clicks by position keeps the space general. [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels) covers both problems.

Negatives matter too. Random negatives are mostly easy (a lamp versus a beach), so the model stops learning once it separates obvious cases. Hard negatives, images that are close in the current embedding space but not relevant, teach the fine distinctions that decide the top of the grid. They have to be mined carefully, because some "hard negatives" are unlabelled positives, and pushing those away hurts.

## Serving at scale: ANN index and deduplication

Exact nearest-neighbour search compares the query with every vector, linear in the collection size. At billions of images that's far too slow, so you use approximate nearest-neighbour (ANN) search, which trades a little recall for orders of magnitude in speed.

Memory is the first number to estimate. With illustrative figures, 5 billion images times 256 dimensions times 4 bytes per float is about 5 TB of raw vectors, more than fits on one machine. Product quantization (splitting each vector into chunks and replacing each chunk with the ID of its nearest centroid) can compress a vector to a few tens of bytes; at 32 bytes per vector the same collection is about 160 GB, which fits across a modest number of shards.

```mermaid
flowchart TB
  Q["Query embedding"] --> SH["Fan out to shards"]
  SH --> C["Coarse search<br/>nearest clusters only"]
  C --> PQ["Scan compressed vectors<br/>in those clusters"]
  PQ --> TOP["Per-shard top k"]
  TOP --> MG["Merge across shards"]
  MG --> RS["Re-score top results<br/>with full vectors"]
```

*An inverted-file index with product quantization, sharded. The coarse step limits the search to a few clusters, compression makes the scan cheap, and re-scoring the merged top results with uncompressed vectors recovers most of the lost precision.*

The main index families are graph-based (HNSW: fast and accurate, memory-hungry), inverted-file with quantization (IVF-PQ: compact, slightly less accurate), and hashing-based methods like locality-sensitive hashing (simple, usually weaker at this scale). Libraries such as [Faiss](https://github.com/facebookresearch/faiss) implement these. Recall@k of the ANN index against exact search is a metric you tune directly, with the number of clusters probed as the main knob between speed and recall. [Part 7](/posts/ml-system-design/mlsd-7-serving) covers ANN serving in more depth.

The index also has to stay current. New images are encoded and added continuously; deleted or reported ones have to disappear quickly, which some index types handle poorly, so tombstone lists filtered at query time are common. When the encoder changes, all vectors change with it, because old and new embeddings live in different spaces. The usual approach is to build a complete new index in the background and switch over, not to mix versions.

**Deduplication.** Visual discovery collections are full of near-duplicates: the same product photo uploaded by hundreds of users, resized, recompressed, watermarked. Without care, a results grid shows the same lamp twelve times. Dedup happens in two places. At index time, images whose embeddings (or perceptual hashes, a cheap fingerprint that survives resizing and recompression) fall within a tight threshold are clustered, and one canonical image represents the cluster. At query time, the re-ranker drops results too close to one already shown and applies diversity rules so the grid covers a few styles. The threshold is a trade-off: too tight and duplicates leak through, too loose and genuinely different products with similar photos get merged.

## Where this question bends the formula

**Representation is the model.** There's no separate ranking model doing the heavy lifting in the simplest design; the embedding space is the ranker. Ranking stages can be added later (a re-ranker using engagement features over the top few hundred), but the quality ceiling is set by the encoder and the positive pairs.

**Every model update is a data migration.** Retraining the encoder means re-embedding and re-indexing billions of images. That cost pushes teams to update the encoder rarely and carefully, and to keep the old index serving until the new one is validated.

**"Similar" depends on the use case.** Shopping wants the exact product, inspiration wants the same style, and moderation wants near-duplicates of a known bad image. These can share a backbone but usually need different fine-tuning and different evaluation sets. The [multimodal video search case](/posts/ml-system-design/mlsd-case-multimodal-video-search) extends the same pattern to video, and the [harmful content case](/posts/ml-system-design/mlsd-case-harmful-content) uses near-duplicate matching as one of its tools.

## In an interview

**Why contrastive learning instead of a classifier?** A classifier learns fixed categories; contrastive training learns a distance, which handles open-ended queries and new kinds of images without retraining.

**How do you support text queries?** Train or reuse a CLIP-style dual encoder so text and images share one space, then search the same index with the text embedding.

**How big is the index?** Estimate it out loud: number of images times dimensions times bytes per value, then show how quantization brings it within reach.

**What happens when you retrain the encoder?** Old vectors become incompatible. Re-embed everything, build a new index, validate, then switch.

## What I'd remember

**Positive pairs define similarity.** Augmentations, clicks, captions and human labels each teach a different meaning of "similar"; pick on purpose and mix them.

**One embedding space can serve two query types.** CLIP-style training puts text and images together, so the text path is just another encoder in front of the same index.

**Do the memory math.** Billions of vectors don't fit raw; quantization, sharding and re-scoring with full vectors are what make ANN search work at this size.

**Deduplicate twice.** Collapse near-duplicates at index time and enforce diversity at query time, or the grid fills with copies.

**Changing the encoder means re-indexing everything.** Plan model updates as migrations, with a parallel index and a switch-over.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
