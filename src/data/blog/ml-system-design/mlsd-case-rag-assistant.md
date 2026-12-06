---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:12:00Z
title: "ML System Design Case Study: Design an LLM Support Assistant Over Your Docs"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - rag
  - llm
description: "Designing a customer-support assistant that answers from a company's help centre and internal docs and hands off to a human when it should: ingestion and chunking, hybrid retrieval and re-ranking, grounded answers with citations, refusal and handoff, guardrails, an evaluation plan, cost per conversation and monitoring."
track: ML System Design
series_id: mlsd-case-studies
series_order: 12
type: interview
difficulty: Intermediate
interview_relevance:
  - System Design
estimated_read_time: 10
---

*By Gopi Krishna Tummala*

*How to design a "chat with your docs" support assistant that answers from the right documents, cites them, and knows when to hand the customer to a person.*

---

A customer opens the support chat and asks, "Can I move my annual plan to another workspace without losing my data?" The help centre has an article on moving workspaces, written two product versions ago. An internal runbook describes the current process, including a step only support staff can perform. A general-purpose chatbot, given neither, invents a confident three-step answer. The customer follows it, loses a week of data, and opens an angry ticket.

That is what this system has to prevent. The assistant should answer from the company's own documents, use the current version, say where the answer came from, refuse to guess when the documents don't cover it, and pass the customer to a human agent with the context attached when the question needs one. Most of the design is about the parts around the language model.

The running example: a software company with a help centre of a few thousand public articles, plus internal runbooks and past resolved tickets. The assistant handles on the order of tens of thousands of conversations a day (illustrative) in the support widget, with human agents behind it. [Part 10](/posts/ml-system-design/mlsd-10-genai-llm-systems) covers the general shape of LLM system design; this post goes deeper on one concrete system.

## The idea in one picture

```mermaid
flowchart TB
  U["Customer message"] --> G1["Input guardrails<br/>PII, injection, intent"]
  G1 -->|"billing, legal, angry"| H["Human agent<br/>with transcript"]
  G1 --> QR["Query rewrite<br/>using the conversation"]
  QR --> R["Hybrid retrieval<br/>keyword + dense,<br/>permission filtered"]
  R -->|"~50 chunks"| RR["Re-ranker"]
  RR -->|"~5 chunks"| LLM["LLM answers<br/>only from the chunks,<br/>with citations"]
  LLM --> G2["Output checks<br/>grounded, safe, on policy"]
  G2 -->|"pass"| A["Answer with citations"]
  G2 -->|"no answer or fails"| H
  A -->|"not resolved"| H
```

*Retrieval decides what the model can know, the prompt decides how it may answer, and the checks decide whether the answer ships or the customer goes to a person. Handoff is a normal path, not an error.*

## Frame the problem

The objective: given a customer's conversation, produce an answer that is correct, grounded in the company's documents, and cited, or route the conversation to a human with a summary. There is no model to train at first. The system is a pipeline of retrieval, a hosted or self-hosted LLM, and rules. [Part 1](/posts/ml-system-design/mlsd-1-problem-framing) applies, but the "ML category" sentence becomes a description of that pipeline.

The business goal is resolving customer problems at lower cost without hurting satisfaction. The tempting proxy is deflection rate (the share of conversations that never reach a human), and it is dangerous as a primary metric, because the easiest way to raise it is to make handoff hard. I'd frame the goal as resolved deflection: conversations closed without a human and without the customer coming back about the same issue within a week, with CSAT (customer satisfaction ratings) as a guardrail.

Why retrieval rather than fine-tuning the docs into a model? The docs change weekly, answers must cite a source, and some documents are visible only to some audiences. Retrieval handles all three; fine-tuning handles none. Fine-tuning can still help with tone or format later.

Questions that change the design: can internal docs ever be shown to customers (usually no, so access control is part of retrieval), which topics must always go to a human (billing disputes, refunds, legal, account security), how many languages, and what the agents' handoff tool looks like.

## Ingestion and chunking

Retrieval quality is mostly decided before any query arrives.

```mermaid
flowchart LR
  S["Sources<br/>help centre, runbooks,<br/>resolved tickets"] --> P["Parse and clean<br/>keep headings, tables"]
  P --> C["Chunk by structure<br/>section-sized pieces"]
  C --> MD["Attach metadata<br/>product, version,<br/>audience, updated date"]
  MD --> E["Embed"]
  MD --> K["Keyword index"]
  E --> V["Vector index"]
```

*Ingestion. Metadata is as important as the text: it lets retrieval filter by product version and audience, which is how a customer never sees an internal-only runbook.*

Chunking (splitting documents into pieces that are retrieved and shown to the model) is a trade-off. Small chunks match queries precisely but lose context: a step that says "then click Confirm" means nothing without the heading above it. Large chunks keep context but dilute the embedding and spend more of the prompt. My default is to split on the document's own structure, one section or sub-section per chunk, with the article title and heading path prepended to every chunk, and to fall back to fixed-size windows with some overlap only for long unstructured text. Tables and code blocks should stay whole.

Metadata does three jobs. Audience (public, internal) enforces access control at retrieval time, as a filter, never as an instruction to the model. Product and version let the system prefer the current docs and match the customer's plan. The updated date supports freshness and makes stale articles visible.

Resolved tickets are a tempting source because they contain real questions in customers' own words. They also contain personal data and one-off workarounds, so I'd mine them for questions (for the evaluation set and for query expansion) before I'd use them as answer sources. Ingestion runs incrementally: when an article changes, re-chunk and re-embed only that article, and delete the old chunks so outdated steps don't linger.

## Hybrid retrieval and re-ranking

Customers write in two very different ways. Some paste an error code or a feature name exactly ("ERR_SYNC_409", "SAML setup"); keyword search, such as BM25, finds those exactly and embeddings often blur them. Others describe a symptom in their own words ("my teammates can't see the files I upload"), and dense retrieval (matching by embedding similarity) finds the article titled "Sharing permissions" that shares no words with the question. Running both and merging the lists, for example with reciprocal rank fusion, beats either alone. The [text search case study](/posts/ml-system-design/mlsd-case-text-search) covers the same pattern without the LLM.

Two steps around retrieval matter in a chat. Query rewriting turns "and what about on mobile?" into a standalone query using the conversation so far; without it, the follow-up retrieves nothing useful. And permission and version filters apply before ranking, so restricted chunks never enter the candidate list at all.

A re-ranker then scores the top 30 to 50 candidates with a cross-encoder (a model that reads the query and the chunk together, which is more accurate than comparing two separate embeddings and too slow to run over the whole index) and keeps the best few. That cuts prompt size and cost and removes the near-miss chunks that most often lead to wrong answers. The [production RAG post](/posts/generative-ai/building-production-rag-opensearch) goes further into hybrid search and re-ranking.

## Grounded answers, refusal and handoff

The prompt tells the model to answer only from the provided chunks, cite the chunk each claim comes from, and say it doesn't know when the chunks don't contain the answer. Citations do double duty: they let the customer check the source, and they let the system check the model, because a sentence citing a chunk that doesn't support it is detectable.

"I don't know" has to be a designed outcome. Signals that the assistant should not answer: the best re-ranker score is below a threshold (nothing relevant was found), an answer-support check (a smaller model or rule that verifies each claim against its cited chunk) fails, the question falls in a topic that always goes to a person, or the customer is frustrated, repeats themselves, or asks for a human.

```mermaid
stateDiagram-v2
  [*] --> Assistant
  Assistant --> Answered: grounded answer passes checks
  Answered --> Resolved: customer confirms or leaves satisfied
  Answered --> Assistant: follow-up question
  Answered --> Handoff: not resolved
  Assistant --> Handoff: low retrieval score or failed check
  Assistant --> Handoff: restricted topic or asks for human
  Handoff --> HumanAgent: summary and citations attached
  Resolved --> [*]
  HumanAgent --> [*]
```

*Conversation states. Every path into handoff carries the transcript, a summary and the documents retrieved, so the customer doesn't repeat themselves.*

A good handoff is part of the product. The agent receives a short summary, what the assistant already tried, and the retrieved documents. Customers who reach a human quickly and don't have to start over rate the experience well, which is one more reason not to optimise raw deflection.

## Guardrails

Guardrails are cheap checks that sit before and after the model. On input: redact personal data before it reaches logs or third-party APIs, classify intent so restricted topics route straight to people, and screen for prompt injection (text that tries to override the instructions). On output: check grounding, block commitments the assistant has no authority to make ("I've refunded your order"), and filter unsafe content.

Prompt injection has a second route in a support system: documents. A ticket or community post that ends up indexed can carry instructions, so treat retrieved text as data in the prompt, keep tool access narrow, and never let the model's output trigger an action (refunds, account changes) without a deterministic check and, for anything with money, a human. Guardrails reduce risk; they don't remove it, and the residual risk is a reason to keep the assistant's permissions small.

## Evaluation, cost and monitoring

Evaluation is most of the work, as [Part 10](/posts/ml-system-design/mlsd-10-genai-llm-systems) argues. The plan has three layers.

| Layer | What it measures | How | When |
|---|---|---|---|
| Retrieval | Is the right chunk in the top results? | Recall@k and MRR on a golden set of questions with known source articles | Every index or chunking change |
| Answer quality | Is the answer faithful to its sources, relevant, and correct? | Golden set graded by an LLM judge, calibrated against human ratings on a sample | Every prompt or model change, as a regression gate |
| Business outcome | Did it resolve the issue without harming satisfaction? | Resolved deflection, recontact within 7 days, CSAT, handoff rate, escalation complaints | A/B test, then continuous |

*Three layers. A failure in a lower layer explains a drop in a higher one, so when CSAT falls you check answers, and when answers fail you check retrieval.*

The golden set is a few hundred real questions, mined from past tickets and grouped by topic, each with the article that answers it, a reference answer, and some questions with no answer in the docs, so refusal is tested too. Faithfulness (every claim supported by the retrieved text) is the metric I'd guard most closely, because an unfaithful answer is a confident wrong answer with a citation attached. The [LLM evaluation post](/posts/generative-ai/llm-evaluation-is-it-actually-better) covers judges, error bars and comparing versions.

Cost per conversation is simple arithmetic, and worth doing out loud:

$$
\text{cost} \approx \sum_{\text{turns}} \left( n_{\text{in}} \cdot p_{\text{in}} + n_{\text{out}} \cdot p_{\text{out}} \right) + \text{retrieval and re-ranking}
$$

In words: for each turn, input tokens (the system prompt, conversation history and retrieved chunks) times the input price, plus output tokens times the output price. Input dominates, because retrieved context is large and the conversation grows every turn. As an illustration, four turns with about 6,000 input and 300 output tokens each, at a hypothetical USD 1 per million input tokens and USD 5 per million output tokens, is about three cents a conversation. Prices vary by model and fall quickly (true as of late 2026), so recompute with current numbers. The levers are fewer and smaller chunks after re-ranking, prompt caching for the fixed system prompt, a small model for routing and simple questions with a larger one only when needed, and summarising long histories. Compare the result with the cost of a human-handled conversation, which is far higher; that ratio is the business case, as long as resolution quality holds. [Part 7](/posts/ml-system-design/mlsd-7-serving) and the [vLLM post](/posts/mlops/vllm-trilogy-of-modern-llm-scaling) cover the self-hosting side.

Monitoring tracks quality as well as uptime: the share of conversations with no relevant retrieval (a sign of missing docs, and a ready-made writing list for the docs team), faithfulness on a daily sample graded by the judge, handoff rate by topic, thumbs-down and recontact rates, latency to first token, and cost per conversation. Trace every step (query, rewrite, retrieved chunk IDs, prompt version, model version) so a bad answer can be replayed and explained. When docs or models change, re-run the golden set before release ([Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring)).

## Where this question bends the formula

There is usually no training step, so the build phase becomes data engineering (ingestion, chunking, metadata) and prompt and pipeline design. The weight moves to evaluation, because outputs are open-ended text with no single correct label.

The system has to know its limits. In most designs a low-confidence prediction is still shown; here the correct output is often "I don't know, let me get someone," and that path needs as much design as the answer path.

Access control becomes an ML concern. Retrieval must respect who can see which documents, and that is enforced in the index, not in the prompt.

## In an interview

**"Why not put all the docs in a long context window?"** A few thousand articles may fit in a large context, but every turn would pay for all of them, latency grows, and answers get worse when the relevant passage is buried among thousands. Retrieval keeps prompts small and citations precise.

**"How do you stop the assistant inventing a policy?"** Answer only from retrieved chunks, require citations, verify claims against them, and refuse or hand off when verification fails. Measure faithfulness on every release.

**"How do you handle a docs update that contradicts old answers?"** Incremental re-indexing with old chunks deleted, version metadata to prefer current docs, and a golden-set re-run for affected topics.

**"When would you fine-tune?"** For tone, format or a small routing model, once the retrieval pipeline is solid. Not to teach the model facts that change weekly.

## What I'd remember

**Retrieval decides what the model can know.** Structure-aware chunks with metadata, hybrid search and a re-ranker matter more than which LLM you pick.

**Handoff is a feature.** Design the "I don't know" path and the transfer to a human as carefully as the answer path.

**Optimise resolved deflection, not deflection.** Raw deflection rises when you make humans hard to reach; recontact rate and CSAT keep it honest.

**Faithfulness is the metric to guard.** A wrong answer with a citation is worse than no answer, so gate every release on a golden set.

**Do the cost arithmetic out loud.** Tokens per turn times turns times price, dominated by retrieved context, and date the prices.

---

*This post is my own write-up; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
