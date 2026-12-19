---
author: Gopi Krishna Tummala
pubDatetime: 2025-12-18T00:00:00Z
modDatetime: 2026-12-19T00:00:00Z
title: "The MLOps Map: Infrastructure From Data to Agents"
featured: true
draft: false
tags:
  - mlops
  - infrastructure
  - roadmap
  - system-design
description: "A guide to this site's MLOps series: ten short modules that follow a model from the files its data lives in to the GPUs that serve it, with the one trade-off each layer is about."
track: MLOps & Production
series_id: mlops-map
series_order: 0
difficulty: Intermediate
interview_relevance:
  - System Design
  - ML-Infra
estimated_read_time: 7
---

*By Gopi Krishna Tummala*

*A guide to this site's MLOps series: ten short modules that follow a model from the files its data lives in to the GPUs that serve it, with the one trade-off each layer is about.*

---

Most MLOps advice starts with Git, Docker and a model registry. Those matter, but they're not where most of the money goes. A team can spend tens of thousands of dollars a month on GPUs that sit idle because data arrives too slowly, a training job that doesn't fit in memory, or a serving stack that handles a tenth of the users it could.

This series is about that layer: the infrastructure between a dataset and a model answering users. Each module follows the same idea through one part of the stack, and each one comes down to a single trade-off you should be able to explain.

One way to see how the modules connect is to follow a single image-captioning model through its life. Its training images sit in compressed columnar files in object storage (Module 1), or in a versioned multimodal table when you need random access, evolving embedding columns and search (Module 2). A dataloader has to stream them to the GPUs fast enough to keep them busy (Module 3). The model is too big for one GPU, so training is split across many (Module 4). A base model then gets fine-tuned to behave the way the product needs (Module 5). In production it serves thousands of requests at once (Modules 6 and 7), with a few hot operations hand-optimized for the hardware (Module 8). Some requests turn into multi-step agents that call tools (Module 9). And all of it runs on a schedule, with a record of which data and code produced which model (Module 10).

## The idea in one picture

```mermaid
mindmap
  root((MLOps map))
    Data
      1 Parquet and Arrow
        Parquet stores
        Arrow computes
        Columns plus compression
      2 Lance and LanceDB
        Random access
        Versioned tables
        Vector and hybrid search
      3 Dataloaders
        GPU never waits
        Prefetch and pinned memory
        Sharded streaming
    Training
      4 Training frameworks
        DDP FSDP ZeRO
        16 bytes per param
        Checkpoint and resume
      5 Post-training
        SFT and LoRA
        DPO and GRPO
    Serving
      6 vLLM
        PagedAttention
        Continuous batching
      7 Life of a request
        Prefill vs decode
        Latency budget
      8 Kernels
        Fusion
        FlashAttention
        Triton
    Systems
      9 Agents
        MCP
        Sandboxes
      10 Orchestration
        Scheduler vs pipeline vs compute
      Ray companion
        Tasks actors objects
        Data Train Serve
```

*The series in four groups. Numbered posts are the core path; Ray is a companion to the distributed modules next to it. Come back to this after each module: if you can explain every leaf out loud, you own that part of the stack.*

## The modules

- **Module 1: [Data DNA: Parquet and Arrow](/posts/mlops/parquet-arrow-quest-for-analytic-speed).** Store data in a compressed, column-oriented format; work on it in a shared in-memory format. The trade: CPU spent decompressing for far less disk and network traffic.
- **Module 2: [Beyond Parquet: Lance and LanceDB](/posts/mlops/lance-lancedb-data-layer-for-ml).** Keep multimodal blobs, evolving columns, exact versions and vector indexes in one open table format. The trade: moving past Parquet's universal BI interchange for fast random access, zero-copy column backfills and built-in search.
- **Module 3: [Datasets and Dataloaders](/posts/mlops/datasets-and-dataloaders).** The GPU should never wait for the CPU. The trade: host memory and CPU workers for GPU utilization.
- **Module 4: [Training Frameworks](/posts/mlops/hidden-engine-of-ai).** When a model doesn't fit on one GPU, split its memory across many. The trade: network bandwidth for per-GPU memory.
- **Module 5: [Post-Training](/posts/mlops/modern-post-training-peft-2026).** Turn a base model into a useful one with fine-tuning, preferences and rewards. The trade: a bit of quality ceiling (with LoRA) for much less compute.
- **Module 6: [LLM Serving with vLLM](/posts/mlops/vllm-trilogy-of-modern-llm-scaling).** Memory, not compute, limits how many users a GPU can serve. The trade: scheduling complexity for throughput.
- **Module 7: [Life of a Request](/posts/mlops/life-of-a-tensor-production-inference).** Follow one request from the network to the GPU and back. The trade: batch size and throughput against each user's latency.
- **Module 8: [Custom Kernels](/posts/mlops/custom-kernel-craze).** Most operations are slow because they move too much data, not because they do too much math. The trade: engineering effort for memory bandwidth.
- **Module 9: [Agentic MLOps](/posts/mlops/beyond-inference-agentic-mlops-mcp).** Models that use tools need sandboxes, permissions and traces. The trade: autonomy for control.
- **Module 10: [Pipeline Orchestration](/posts/mlops/ml-pipeline-orchestration-layers).** Schedulers, pipeline frameworks and compute engines are different layers. The trade: one more system to run for lineage and reproducibility.

The modules stack: each one is built on the one below, which is why the series starts at the data and not at the model.

```mermaid
flowchart BT
  L1["Modules 1 and 2: Data DNA & Lance<br/>the foundation"] --> L2["Module 3: Dataloaders<br/>the pump"]
  L2 --> L3["Module 4: Training frameworks<br/>coordination"]
  L3 --> L4["Module 5: Post-training<br/>specialization"]
  L4 --> L5["Modules 6 and 7: Serving<br/>reflexes"]
  L5 --> L6["Module 8: Custom kernels<br/>talking to silicon"]
  L6 --> L7["Module 9: Agentic MLOps<br/>hands and agency"]
  L7 --> L8["Module 10: Orchestration<br/>running it all on schedule"]
```

*Read from the bottom up. A data format chosen in Modules 1 and 2 decides whether the serving system in Module 6 can scale.*

Companion posts go deeper on pieces that span several modules: [the Ray Field Guide](/posts/mlops/ray-field-guide-core-to-production) covers the distributed runtime under parts of Modules 3, 4, 6 and 10; [Speculative Decoding](/posts/mlops/speculative-decoding-guess-and-verify) sits next to Module 6; and [The Multimodal Atlas](/posts/generative-ai/multimodal-foundation-models-end-to-end) and [Qwen3-VL and Mixture of Experts](/posts/generative-ai/vlm-moe-qwen-train-to-deploy) apply the same stack to vision-language models.

## Three ways through

- **If you have an infrastructure interview soon:** Modules 1, 2, 3, 4, 6 and 7, then the first section of the Ray guide. Make sure you can explain each module's trade-off out loud.
- **If you're moving from research to production:** Modules 2, 3, 4, 5, 6 and 10. They cover the gap between a training script and a service.
- **If you want the whole picture:** read in order, with each companion right after the module it extends.

## The trade-offs in one table

| Layer | The idea | What you give up for it |
|---|---|---|
| Storage | Compressed columns, shared memory format | CPU time to decompress |
| Data loading | Keep the GPU fed | Host memory and CPU workers |
| Training | Shard what doesn't fit | Network bandwidth |
| Post-training | Small adapters, preference signals | Some quality ceiling |
| Serving | Pack more users into GPU memory | Scheduler complexity and per-user latency |
| Kernels | Move fewer bytes | Engineering effort |
| Agents | Let models act | Control, which you buy back with guardrails |
| Orchestration | Know what produced what | Another system to run |

## What I'd remember

- **Infrastructure decides what models cost.** Idle GPUs, out-of-memory jobs and half-empty servers are infrastructure problems.
- **Each layer is one trade-off.** If you can name it and say when it's worth it, you understand the layer.
- **Data format choices made early limit what's possible later.** The layers are connected; a slow dataloader wastes the best training setup.

## Where to go next

Start with [Module 1: Data DNA](/posts/mlops/parquet-arrow-quest-for-analytic-speed). If you'd rather start from the middle, [Training Frameworks](/posts/mlops/hidden-engine-of-ai) and [LLM Serving with vLLM](/posts/mlops/vllm-trilogy-of-modern-llm-scaling) stand well on their own.
