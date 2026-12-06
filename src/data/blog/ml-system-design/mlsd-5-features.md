---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T09:05:00Z
title: "ML System Design, Part 5: Features and Representation"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - feature-engineering
description: "How to turn users, videos and context into inputs a model can learn from: actor and cross features, privacy limits, one-hot, embeddings, hashing, bucketing and normalisation, preprocessing for text, images and video, missing values, feature importance, and why static and request-time features cause training-serving skew."
track: ML System Design
series_id: mlsd-formula
series_order: 5
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*Step five of the formula: name the actors, choose features for each and for their pairs, decide how each feature is represented, and know which ones are precomputed and which are computed per request.*

---

To the ranker, a request looks like this: user 48,213,907, video 91,773,004, Tuesday, 21:40, a phone on Wi-Fi. The IDs are arbitrary integers. The model can memorise that this user liked that video, but memorising doesn't help with the video uploaded ten minutes ago, or the user who signed up yesterday. Features are how the model gets from "these two IDs" to "a user who watches long cooking videos in the evening, and a 20-minute cooking video from a channel they've watched before".

Features also decide a lot of the serving cost. Every feature the ranker reads is a lookup or a computation inside a budget of tens of milliseconds, and every feature computed one way in training and another way in serving is a quiet source of online disappointment.

This post covers the feature step for the running homepage recommender: which actors and features, how to represent them, how to preprocess text, thumbnails and video, what to do about missing values, how to judge importance, and the split between precomputed and request-time features. It builds on the data sources from [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels).

## The idea in one picture

```mermaid
flowchart TB
  subgraph A["Actors"]
    direction LR
    U["User"]
    V["Video"]
    C["Context"]
  end
  A --> F1["Actor features<br/>profile, history, metadata, stats"]
  A --> F2["Cross features<br/>user x video, user x channel"]
  F1 --> R["Representation<br/>embeddings, buckets,<br/>normalised numbers"]
  F2 --> R
  R --> ST["Static: feature store"]
  R --> DY["Dynamic: computed<br/>at request time"]
  ST --> M["Ranker"]
  DY --> M
```

*Features come from actors and their pairs, get turned into numbers, and arrive at the model by one of two paths. The two paths have to agree, or the model sees different worlds in training and serving.*

## Actors, cross features and privacy

Start with the actors from Part 4 and list features for each, split into current state and history.

- **User:** country, language, device, account age; watch history summarised as an embedding (for example, the average of the last 50 watched videos' embeddings); topic interests; search history; how often they open the app.
- **Video:** duration, upload age, language, creator, tags; content embeddings from title, thumbnail and frames; recent statistics such as views and half-watch rate over the last day and week.
- **Context:** time of day and day of week in the user's timezone, device type, network, which homepage row the request is for.

Cross features describe the pair, and for a ranker they are usually the strongest signals. How many videos from this channel has the user half-watched? How close is the video's topic to the user's recent interests? Did the user search for something related this week? What was the retrieval similarity score, and which candidate sources produced this video? A model can learn some interactions on its own, but giving it an explicit "user watched this channel 12 times" saves it from having to discover the combination. Wide & Deep ([Cheng et al. 2016](https://arxiv.org/abs/1606.07792)) and DCN v2 ([Wang et al. 2020](https://arxiv.org/abs/2008.13535)) are both, in part, architectures for learning crosses automatically.

Cross features cost more at serving time. They depend on both user and video, so they can't be precomputed per video or per user alone; they are computed for each of the roughly 1,000 candidates per request. That is one reason cross features live in the ranker and not in candidate generation.

**Privacy limits which features you may use, not only how you store them.** Sensitive attributes (health, religion, precise location) are usually off the table, as are features from users who haven't consented. Child accounts often have stricter rules about history-based personalisation. Retention limits cap how far back history features can look. Some of these become hard filters in the re-ranker rather than features, which is easier to audit. In an interview, a sentence on privacy here is enough, as long as it changes something in the design.

## Representing features as numbers

Each feature has to become numbers the model can use, and the right encoding depends on the feature's type.

| Technique | Use for | Strength | Cost or limit |
|---|---|---|---|
| One-hot | Low-cardinality categories: device type, day of week | Simple, interpretable | Width grows with categories; useless for millions of IDs |
| Learned embeddings | High-cardinality IDs: user, video, creator | Dense, captures similarity, shared across tasks | Needs data per ID; cold start for new IDs |
| Feature hashing | Huge or open-ended vocabularies: tags, search terms | Fixed memory, handles unseen values | Collisions mix unrelated values |
| Bucketing | Skewed or non-linear numbers: video age, view count | Lets simple models learn non-linear effects | Loses detail within a bucket; boundaries are a choice |
| Normalisation | Continuous numbers for neural nets | Stable training | Must use training-set statistics at serving too |
| Positional encoding | Order in a sequence: watch history, page position | Model knows recency and order | Adds a design choice; position can leak bias |

*Most of the homepage ranker's inputs are embeddings and normalised or bucketed numbers. One-hot survives for the handful of small categorical features.*

A few details are worth saying out loud. Counts like view numbers are heavy-tailed, so take a log before normalising, or the few viral videos dominate. Normalisation statistics (mean and standard deviation) must be computed on training data and frozen, then applied identically at serving. Embeddings can be learned inside the ranker, borrowed from the retrieval model's towers, or produced by pretrained content encoders; in practice a ranker uses all three. For new videos whose ID embedding is untrained, content embeddings carry the load until enough impressions arrive.

Positional information appears twice. In a user's watch history, order matters, since the last thing watched predicts the next better than something from six months ago; a sequence model needs positional encodings, as described in [the transformer post](/posts/fundamentals/transformers-attention-mechanism). On the page, the position where a video was shown is a source of bias, handled as in Part 4 by training with it and fixing it at serving.

## Preprocessing text, thumbnails and video

Unstructured inputs need a pipeline before they become features. The general shape is decode, clean, encode into an embedding, then store the embedding.

For text such as titles and descriptions, the steps are normalisation (lower-casing, Unicode cleanup), tokenisation into words, subwords or characters, and mapping tokens to IDs by vocabulary lookup or hashing. Then there are two families of encoder. Statistical encoders such as bag-of-words and TF-IDF (term frequency weighted by how rare the term is across all documents) are cheap, transparent and decent for keyword matching, but they ignore order and know nothing about synonyms. Learned encoders, from word2vec to transformer models like BERT, give context-aware embeddings where "cook" and "recipe" land close together; they cost more to compute but only once per video, at upload. For a global catalogue, a multilingual pretrained encoder is the natural choice.

For thumbnails, the pipeline is resize, normalise pixel values, and pass through a pretrained image encoder to get an embedding.

Video is the expensive case, because a single video is thousands of frames.

```mermaid
flowchart TB
  D["Decode video"] --> S["Sample frames<br/>e.g. one per few seconds"]
  S --> P["Resize, scale,<br/>normalise"]
  P --> FL["Frame-level encoder<br/>image model per frame"]
  P --> VL["Video-level encoder<br/>3D conv or video transformer"]
  FL --> AG["Pool frame embeddings<br/>mean or attention"]
  AG --> E["Video embedding"]
  VL --> E
  E --> FS[("Feature store")]
```

*Two ways to encode a video. Frame-level encoding with pooling is cheaper; video-level encoding understands motion and order but costs much more per video.*

A frame-level encoder runs an image model, such as a ViT, on each sampled frame and pools the results. It is cheap, parallel and reuses strong image models, but it treats the video as a bag of pictures, so it can't tell a person sitting down from one standing up. A video-level encoder processes clips as space-time volumes, with 3D convolutions or a video transformer such as ViViT, and captures motion, at a much higher compute cost. The [video and tracking post](/posts/computer-vision/computer-vision-module-8-video-and-tracking) covers these models in more depth. For a recommender, my rule of thumb is frame-level encoding plus audio and transcript embeddings for the whole catalogue, since the embedding is a feature, not the product. All of this runs offline at upload time, and the ranker only reads the stored vector.

## Missing values and feature importance

Features go missing all the time: a new user has no history, a video has no transcript, a feature service times out. The options are to fill with a default (zero, the mean, or a learned "unknown" embedding), to add a binary flag saying the value was missing so the model can treat it differently, or to use a model that handles missing values natively. Gradient-boosted trees such as XGBoost learn which branch to send missing values down ([XGBoost post](/posts/fundamentals/xgboost-second-order-gradient-boosting)). The trap is filling missing values one way in training and another in serving; a timeout that silently becomes zero at serving time looks like "user has never watched anything" to the model.

Feature importance tells you which features earn their place. Permutation importance shuffles one feature's values and measures how much the offline metric drops. SHAP values attribute each prediction to features and can be averaged. Ablation, retraining without a feature or group, is the most honest and the most expensive. Importance matters for system design because features cost latency, storage and maintenance. A feature group that needs a slow request-time lookup and adds little to nDCG is a candidate for removal. Correlated features share importance between them, so a low score for one doesn't always mean the information is useless.

## Static and dynamic features, and training-serving skew

Each feature arrives at serving time by one of two routes, and the choice is a latency decision.

```mermaid
flowchart LR
  subgraph OFF["Offline"]
    direction TB
    BJ["Batch jobs<br/>hourly or daily"] --> OS[("Offline store<br/>history for training")]
    BJ --> ONS[("Online store<br/>latest values")]
  end
  subgraph REQ["At request time"]
    direction TB
    RQ["Request"] --> DF["Dynamic features<br/>time, device, session"]
  end
  ONS --> RK["Ranker"]
  DF --> RK
  OS --> TR["Training"]
  RK -->|"log served features"| TR
```

*Static features are precomputed into a feature store with an offline copy for training and an online copy for serving. Dynamic features are computed per request. Logging what was served is the simplest guard against the two drifting apart.*

Static features change slowly and are precomputed: a user's long-term interest embedding, a video's content embedding, a channel's weekly stats. They're cheap to read, but stale by up to one batch interval. Dynamic features are computed at request time: time of day, device, what the user watched in this session a minute ago, cross features between this user and each candidate. They're fresh but cost latency on every request. Session features often move the needle most for a homepage, since what someone just watched says a lot about what they want now, which is why many systems add a streaming path that updates a few features within seconds.

Training-serving skew is when the feature a model sees at serving differs from the one it was trained on. Common causes: the training pipeline and the serving code compute a feature with different logic (two implementations of "watches in the last 7 days"), training uses fresher or staler values than serving sees, normalisation statistics differ, or missing values are filled differently. The model's offline metrics stay excellent, and online results fall short, with nothing obviously broken.

The defences are a single feature definition used by both paths, which is what feature stores aim for; logging the exact feature values used at serving and training on those; and monitoring feature distributions in serving against training, covered in [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring). Logging served features costs storage, but it removes most of this class of invisible bugs.

## In an interview

**Why not one-hot encode video IDs?** A hundred million columns, almost all zero, with no notion of similarity. Learned embeddings are compact and place similar videos near each other.

**How does a brand-new video get features?** Content embeddings from title, thumbnail and frames at upload, plus metadata; its ID embedding and stats fill in as impressions arrive.

**Which features would you compute at request time?** Context, session activity and user-candidate cross features. Everything slow-changing comes from the feature store.

**The model is great offline and poor online. Features to check?** Compare served feature distributions with training ones, especially defaults for missing values and anything computed by two different code paths.

## What I'd remember

**Actors first, then crosses.** User, video and context features describe each side; cross features describe the pair and usually matter most to the ranker.

**Embeddings for IDs, buckets or normalised logs for counts, one-hot only for small categories.** Freeze normalisation statistics from training.

**Encode unstructured content once, at upload.** Frame-level video encoding is the cheap default; the ranker reads a stored vector.

**Every feature has a latency cost.** Use importance to drop slow features that add little.

**Static versus dynamic is a latency choice, and skew is its price.** One feature definition, logged served values, and distribution monitoring keep training and serving in the same world.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
