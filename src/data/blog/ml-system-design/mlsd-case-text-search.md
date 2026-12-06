---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:07:00Z
title: "ML System Design Case Study: Design a Text Search Engine"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - search
  - learning-to-rank
description: "How to design text search: query understanding (spelling, expansion, intent), retrieval with an inverted index and BM25, dense embeddings and hybrid fusion, learning-to-rank on top, a cross-encoder re-ranker for the head of the list, labels from clicks versus human judgments, and the nDCG and MRR metrics that tie it together."
track: ML System Design
series_id: mlsd-case-studies
series_order: 7
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*Search is a recommender with a query attached, and the query changes everything: it has to be understood, matched literally and by meaning, and ranked against labels that are biased by the very ranking you are trying to improve.*

---

A shopper types "runing shoes wide flat feet" into the search box of a large online marketplace. There is a typo, there's no verb, and "flat feet" is a need, not a product attribute. Somewhere among a hundred million listings are a few hundred pairs of stability running shoes in wide sizes. If they appear on the first screen, the shopper buys. If the page shows children's shoes because "flat" matched a product title, the shopper leaves.

The recommendation cases in this series start from a user and guess what they might want. Search starts from a stated intent, which sounds easier and isn't. The query is short and messy, the system has to match words exactly (a model number has to match character for character) and also by meaning ("sneakers" should find "trainers"), and the clicks you'd use as labels are dominated by whatever the old ranker put at the top.

This post walks the [formula](/posts/ml-system-design/ml-system-design-formula) in compressed form for one running example: product search on a marketplace with about 100M listings, tens of millions of daily users (illustrative), and a few hundred milliseconds for the whole results page. Each listing is a text document: title, description, attributes, category and reviews.

## The idea in one picture

```mermaid
flowchart TB
  Q["Raw query"] --> QU["Query understanding<br/>spelling, expansion, intent"]
  QU --> L["Lexical retrieval<br/>inverted index, BM25"]
  QU --> D["Dense retrieval<br/>embedding ANN"]
  L --> FU["Fusion<br/>~1,000 candidates"]
  D --> FU
  FU --> R["Learning-to-rank model<br/>~1,000 to ~100"]
  R --> CE["Cross-encoder re-ranker<br/>~100 to ~20"]
  CE --> F["Filters and blending<br/>stock, policy, ads"]
  F --> SERP["Results page"]
```

*The search funnel. Query understanding fixes the input, two retrievers find candidates by words and by meaning, a feature-rich ranker orders them, and an expensive cross-encoder polishes only the top of the list. Counts are illustrative.*

## Framing: relevance, and how to score a ranked list

The business goal is purchases (or, for a document search engine, successful answers). The ML objective: given a query and optionally a user and context, return listings ranked by relevance. "Relevance" itself has to be defined, and there are two sources for it: human judgments (a rater decides how well a listing answers a query on a graded scale) and engagement (clicks, add-to-cart, purchase). They disagree in useful ways, which the labels section comes back to.

Offline, ranking metrics care about order and about the top of the list. Two are standard.

$$
\text{DCG@}k = \sum_{i=1}^{k} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{nDCG@}k = \frac{\text{DCG@}k}{\text{ideal DCG@}k}
$$

In words, each result earns credit for its relevance grade, discounted by how far down the page it sits, and nDCG divides by the best possible ordering so the score lands between 0 and 1. It handles graded relevance (perfect, good, fair, bad), which is why it's the usual primary offline metric for search. Mean reciprocal rank (MRR) is simpler: for each query, one over the position of the first relevant result, averaged across queries. It fits navigational queries, where the user wants one specific thing and only the first hit matters. For the retrieval stage, recall@1000 is what counts: if the right listing isn't among the candidates, no ranker can save it.

Online, CTR is tempting and misleading, because clickbait titles raise it. Better primary metrics are the successful-session rate (a click followed by a long dwell or an add-to-cart), conversion rate and revenue per search, with the zero-results rate and query reformulation rate as signals that search failed. [Part 2](/posts/ml-system-design/mlsd-2-metrics) covers the offline metrics in more detail.

## Query understanding before retrieval

The cheapest relevance gains in search often come before any ranking model runs. A handful of components rewrite and annotate the query.

```mermaid
flowchart LR
  Q["runing shoes<br/>wide flat feet"] --> SP["Spell correction<br/>running"]
  SP --> NO["Normalization<br/>case, units, plurals"]
  NO --> EX["Expansion<br/>sneakers, trainers,<br/>stability"]
  EX --> IN["Intent<br/>category: athletic shoes,<br/>attribute: wide"]
  IN --> OUT["Structured query"]
```

*The running example through query understanding. Each step is a small model or a dictionary, and each one can be wrong, so their outputs are usually soft signals for retrieval and ranking rather than hard rewrites.*

**Spell correction** maps "runing" to "running" using a noisy-channel style model: how common is the corrected query, and how likely is this typo given that query. Query logs are the best training data, since users often retype the corrected version themselves. The trap is "correcting" valid rare terms such as brand names, so corrections are usually applied with a confidence threshold and shown to the user ("showing results for running").

**Expansion and relaxation** add synonyms ("sneakers," "trainers") so lexical retrieval doesn't miss listings that use different words, and drop words that hurt recall ("good," "cheap," or a term that returns zero results). Expansion raises recall and lowers precision, so expanded terms are weighted below original ones.

**Intent and attribute classification** predicts the category ("athletic shoes"), extracts attributes ("wide"), and decides the query type: navigational (a specific product or brand), informational, or broad browsing. A text classifier fine-tuned on queries labelled with the category of the listings people bought works well. The output becomes a feature for retrieval and ranking ("listing category matches predicted query category") rather than a hard filter, because a confident wrong intent filter hides every relevant result.

## Retrieval by words, by meaning, and both

**Lexical retrieval** uses an inverted index (a map from each term to the list of documents containing it) and scores matches with BM25. BM25's intuition fits in a sentence: a document scores higher when it contains the query terms more often, with diminishing returns for repeats, when those terms are rare across the collection, and when the document isn't unusually long. It's fast, needs no training, is easy to debug, and matches exact strings such as model numbers and part codes reliably. It fails on vocabulary mismatch: a listing titled "trainers" won't match "sneakers" unless expansion added it.

**Dense retrieval** uses a bi-encoder: a query encoder and a document encoder (usually the same transformer, fine-tuned) that map text to vectors, so relevance is the dot product. Document vectors are computed offline and stored in an approximate nearest-neighbour index; at query time you encode the query and search. It's the same two-tower pattern as recommendation retrieval, trained contrastively on query-listing pairs from engagement logs with in-batch negatives. It handles synonyms and paraphrase well and struggles with exact identifiers, rare terms and new jargon it wasn't trained on.

**Hybrid retrieval** runs both and merges the lists. Reciprocal rank fusion is the simple, strong default: each candidate gets a score based on its rank in each list (one over a constant plus the rank), summed across lists, so items near the top of either list survive. A learned fusion model is the next step.

| Retriever | Good at | Weak at | Cost |
|---|---|---|---|
| BM25 on inverted index | Exact terms, IDs, rare words | Synonyms, paraphrase | Cheap, no training |
| Dense bi-encoder | Meaning, synonyms, long queries | Exact IDs, out-of-domain terms | GPU encoding, ANN memory |
| Hybrid with fusion | Both, usually best recall | More moving parts | Sum of the two |

*The two retrievers fail in opposite ways, which is why running both usually beats either one. This is the same pattern as in [retrieval-augmented generation](/posts/generative-ai/building-production-rag-opensearch), where hybrid search and re-ranking carry most of the quality.*

## Ranking: learning-to-rank, then a cross-encoder

Retrieval gives about a thousand candidates scored by rough signals. The ranker orders them using everything known about the query, the listing and their match: BM25 scores per field (title matches count more than description matches), dense similarity, category match with the predicted intent, listing popularity, price, rating, historical CTR of this listing for this query, and optionally user features for personalization. [Part 5](/posts/ml-system-design/mlsd-5-features) covers how to represent these.

Learning-to-rank (LTR) has three families. **Pointwise** models predict a relevance score for each query-document pair independently, as classification or regression; they are simple and ignore that ranking is about order. **Pairwise** models learn which of two documents should rank higher for a query, which matches the task better. **Listwise** models optimise a metric of the whole list such as nDCG. In practice, LambdaMART (gradient-boosted trees with gradients that weight each swapped pair by how much it would change nDCG, described in Burges's 2010 overview "From RankNet to LambdaRank to LambdaMART") is the long-standing workhorse for tabular ranking features, and neural rankers take over when you want to learn from raw text and IDs. A common design is a fast model (logistic regression or small trees) over the full candidate set and LambdaMART or a neural ranker over the survivors. The [XGBoost post](/posts/fundamentals/xgboost-second-order-gradient-boosting) explains the boosting machinery underneath.

The last stage reads query and document together.

```mermaid
flowchart TB
  subgraph BI["Bi-encoder, retrieval"]
    direction TB
    Q1["Query"] --> EQ["Encoder"]
    D1["Document"] --> ED["Encoder"]
    EQ --> DOT["Dot product"]
    ED --> DOT
  end
  subgraph CR["Cross-encoder, re-ranking"]
    direction TB
    QD["Query and document<br/>as one input"] --> T["Transformer"]
    T --> S["Relevance score"]
  end
```

*A bi-encoder encodes query and document separately, so documents can be indexed ahead of time. A cross-encoder reads them together and lets every query word attend to every document word, which is far more accurate and has to be run fresh for every pair.*

A cross-encoder (for example, a BERT-style model fine-tuned to score query-passage pairs, as in Nogueira and Cho's 2019 "Passage Re-ranking with BERT") is the most accurate component in the stack and the most expensive per pair. It runs only on the top 50 to 100 results, often on GPUs, and its score is usually one more feature for the final ordering rather than the whole answer. If the latency budget is tight, it can be distilled into a smaller model or skipped for head queries whose results can be cached.

## Labels: clicks are plentiful and biased

Two label sources, with opposite strengths.

**Human relevance judgments** are clean and graded. Raters see a query and a listing and assign a grade from a written guideline. They are expensive (each judgment costs real money and minutes), they don't scale to the long tail of queries, and raters can't know the personal intent behind a query. They're the right source for the evaluation set, and for training the cross-encoder, where a smaller, cleaner dataset goes a long way.

**Engagement labels** come free from logs, and a graded scale falls out naturally: no click is 0, a click is 1, a long dwell is 2, add-to-cart is 3, purchase is 4. Their problem is position bias. Users click the first results much more often than lower ones whatever their relevance, and they never see what's on page three. Train on raw clicks and the model learns to reproduce the old ranking.

```mermaid
flowchart LR
  OLD["Old ranker<br/>chooses order"] --> POS["Top results<br/>get seen"]
  POS --> CL["Clicks concentrate<br/>at the top"]
  CL --> TR["Train on raw clicks"]
  TR --> NEW["New ranker copies<br/>the old order"]
  NEW --> OLD
```

*The position-bias loop. Clicks measure relevance and visibility multiplied together, and the old ranker decided the visibility.*

The fixes are well studied. Estimate how likely each position is to be examined (from a small slice of traffic where the top results are randomly swapped) and weight each click by the inverse of that probability, the approach in Joachims, Swaminathan and Schnabel's "Unbiased Learning-to-Rank with Biased Feedback" (WSDM 2017). Or add position as a feature during training and fix it at serving time, as in the [newsfeed case](/posts/ml-system-design/mlsd-case-newsfeed-ranking). For negatives, unclicked results shown above a clicked one are good negatives (the user saw them and skipped them); results below the last click are uncertain. [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels) covers bias in logged data more generally.

My rule of thumb: train on debiased engagement, evaluate on human judgments, and launch on an online A/B test, because each of the three catches mistakes the other two miss.

## Where this question bends the formula

**Query understanding is its own stage.** Recommenders have no input to fix. Search spends real effort on the query before any retrieval, and errors there cap the quality of everything downstream.

**Lexical matching never goes away.** Embeddings get most of the attention, but exact matching on identifiers and rare terms is a hard requirement in most search products, which is why hybrid retrieval is the norm rather than a transition step.

**The long tail dominates.** A small set of head queries carries a large share of traffic and can be cached and hand-tuned; most distinct queries are rare, have little engagement data, and depend on generalisation. Evaluate the head and the tail separately.

**Freshness matters for the index.** New listings and price or stock changes have to reach the index in minutes, which makes incremental indexing and re-embedding part of the design. [Part 7](/posts/ml-system-design/mlsd-7-serving) and [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) cover serving and updates.

## In an interview

**Why not dense retrieval alone?** It misses exact identifiers and rare terms. Hybrid retrieval with rank fusion keeps both strengths.

**Why not run the cross-encoder on every candidate?** Its cost is per pair. On a thousand candidates it blows the latency budget; on the top hundred it's affordable.

**nDCG or MRR?** nDCG when several results can be relevant at different grades; MRR when the user wants one specific result.

**How do you get labels for a new market with no logs?** Start with human judgments on a sample of queries, launch a lexical baseline, and collect debiased engagement from there.

## What I'd remember

**Fix the query first.** Spelling, expansion and intent are cheap, and their errors propagate through every later stage, so treat their outputs as soft signals.

**Retrieve by words and by meaning.** BM25 and a bi-encoder fail in opposite ways; fuse them for recall.

**Spend expensive compute only at the top.** LTR orders the thousand, the cross-encoder polishes the first hundred.

**Clicks measure relevance times visibility.** Debias them with examination propensities or position features, or the new ranker will copy the old one.

**Evaluate on humans, train on logs, decide online.** Each label source catches errors the others miss.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
