---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-12T18:00:00Z
title: "NeurIPS 2026 Through the Lens of The Autonomous Stack"
featured: true
draft: false
tags:
  - autonomous-vehicles
  - robotics
  - conferences
  - neurips-2026
  - world-models
  - vla
description: "An agent-assisted digest of twelve NeurIPS 2026 papers that overlap with The Autonomous Stack series — covering latency-aware VLAs, map-free LiDAR localization, BEV robustness, reactive multi-agent rollouts, world-model planners, and text-action safety."
track: Robotics
type: deep-dive
difficulty: Intermediate
interview_relevance:
  - System Design
  - Theory
estimated_read_time: 9
---

*By Gopi Krishna Tummala*

*NeurIPS 2026 (December 6–12 in Sydney, with satellite sites in Atlanta and Paris on December 9–13) just wrapped up. Instead of dumping a hundred paper titles, I used an agent workflow to read the accepted driving and robotics papers, map them onto [The Autonomous Stack](/posts/robotics/autonomous-stack-module-1-architecture) series, verify primary-source PDFs and code links, and distill what actually moves the needle. For the filterable card view with every paper link in one place, visit [Conference Summaries](/conferences).*

---

## Why read a conference through a stack map?

Conference proceedings optimize for novelty per paper, not clarity per system. When you read **The Autonomous Stack**, every piece answers one question about a single left turn at a city intersection: what can the car measure, where is it, what's around it, what will others do, what should it do, and how fast can it decide?

Mapping NeurIPS 2026 onto those exact boxes makes four clear shifts jump out immediately:

1. **World models stopped being passive video generators.** Papers like *DriveFuture* and *GeRo* feed predicted future states directly into planning rather than treating prediction as a throwaway side loss.
2. **Real-time latency finally caught up with VLAs.** *GlanceDrive* and *FIVE-VLA* attack the exact compute and p99 latency constraints from [Module 1](/posts/robotics/autonomous-stack-module-1-architecture).
3. **Closed-loop interaction moved into latent space.** *MAPLE* runs multi-agent rollouts with RL inside latent space so ego learns how its actions change other agents' behavior.
4. **Natural-language explanations cannot certify safe control.** *Say the Same, Act Differently* shows a VLA can keep its text rationale word-for-word identical while flipping its physical driving action into a collision.

## Stack-by-stack digest

### 1. Architecture & Latency ([Module 1](/posts/robotics/autonomous-stack-module-1-architecture), [VLA Models](/posts/robotics/vla-models-data-architecture-evaluation))

- **GlanceDrive — *Glance to Update, One Pass to Decide*** ([Abstract](https://arxiv.org/abs/2612.12009) · [PDF](https://arxiv.org/pdf/2612.12009) · [Portal](https://neurips.cc/virtual/2026))
  Re-encoding multi-camera histories and decoding text token-by-token blows past an on-vehicle latency budget. GlanceDrive summarizes only what changed since the last full *Look* into compact delta tokens (*Glance*), uses a Gaze Policy to pick *Look / Glance / Hold*, and scores candidate action phrases in one forward pass. On top of that, its real-time **AlpaSim** protocol advances the car on its previous plan during measured inference delay — exposing lag that paused simulators hide. Reported speedup: **~6–10×** faster average compute per timestep on base models like Alpamayo 1.5 and Qwen-Drive-1.0.

- **FIVE-VLA — *Fast and EffectIVE Autonomous Driving with Recurrent Action Memory*** ([Abstract](https://arxiv.org/abs/2609.18623) · [PDF](https://arxiv.org/pdf/2609.18623) · [Portal](https://neurips.cc/virtual/2026))
  At 641M parameters, FIVE-VLA compresses high-resolution 448×896 frames into just 98 tokens, skips autoregressive text generation, and keeps temporal context through a lightweight Recurrent Action Memory (RAM). It runs around **30 FPS on an A100** (~4 FPS on a T4) — an 8–30× speedup over legacy VLAs while completing ~10% more infraction-free Bench2Drive routes.

### 2. Localization & Mapping ([Module 4](/posts/robotics/autonomous-stack-module-4-localization), [Module 5](/posts/robotics/autonomous-stack-module-5-mapping))

- **VeLoc-SPAR — *Trustworthy and Efficient Map-Free LiDAR Localization via Scan-Pose Alignment and Flow Matching*** ([Code](https://github.com/HaozeChang/VeLoc-SPAR) · [Schedule](https://neurips.cc/Conferences/2026/Schedule) · [Portal](https://neurips.cc/virtual/2026))
  Map-free LiDAR localization avoids the cost of keeping HD maps fresh, but knowing *when* a pose regressor failed is just as important as average accuracy. VeLoc uses flow matching for fast pose refinement, and SPAR adds a model-agnostic confidence estimator that scores scan-pose compatibility in a learned embedding space.

### 3. Sensors, Perception & BEV Robustness ([Module 2](/posts/robotics/autonomous-stack-module-2-sensors), [Module 6](/posts/robotics/autonomous-stack-module-6-perception))

- **RESBev — *Making BEV Perception More Robust*** ([Abstract](https://arxiv.org/abs/2603.09529) · [PDF](https://arxiv.org/pdf/2603.09529) · [Portal](https://neurips.cc/virtual/2026))
  A plug-and-play latent dynamic predictor that sits on top of existing BEV pipelines without modifying their backbones. By modeling spatiotemporal correlations across consecutive BEV frames, it reconstructs clean features under weather degradation, blur, and adversarial perturbations on nuScenes.

- **BEVCA — *Towards Effective and Transferable Physical Camouflage against Multi-View BEV-based 3D Perception*** ([Abstract](https://arxiv.org/abs/2610.32230) · [PDF](https://arxiv.org/pdf/2610.32230) · [Portal](https://neurips.cc/virtual/2026))
  Uses multi-view neural rendering plus a BEV feature-based adversarial loss to craft physical vehicle textures that transfer across viewing angles and BEV architectures. A sharp reminder of why sensor diversity (lidar, radar) still protects the stack when camera-only features share a single attack surface.

### 4. Prediction & Closed-Loop Interaction ([Module 7](/posts/robotics/autonomous-stack-module-7-prediction), [Closed-Loop Prediction](/posts/robotics/behavior-prediction-closed-loop-driving))

- **MAPLE — *Latent Multi-Agent Play for End-to-End Autonomous Driving*** ([Abstract](https://arxiv.org/abs/2605.14201) · [PDF](https://arxiv.org/pdf/2605.14201) · [Portal](https://neurips.cc/virtual/2026))
  Directly targets the reactive feedback loop from our prediction posts. Instead of imitating static logged clips, MAPLE controls ego and nearby agents independently inside latent multi-step rollouts, trained with SFT followed by RL using global, agent-specific, and diversity rewards. Achieves state-of-the-art closed-loop driving on Bench2Drive without requiring an expensive external simulator at every step.

- **GeRo — *Generative Scenario Rollouts for End-to-End Autonomous Driving*** ([Abstract](https://arxiv.org/abs/2601.11475) · [PDF](https://arxiv.org/pdf/2601.11475) · [Portal](https://neurips.cc/virtual/2026))
  A plug-and-play autoregressive rollout framework that jointly plans ego motion and generates language-grounded future traffic scenes, using a rollout-consistency loss to reduce compounding drift over longer horizons.

### 5. Planning & World Models ([Module 8](/posts/robotics/autonomous-stack-module-8-planning), [Module 9](/posts/robotics/autonomous-stack-module-9-foundation-models))

- **DriveFuture — *Future-Aware Latent World Models for Autonomous Driving*** ([Abstract](https://arxiv.org/abs/2605.09701) · [PDF](https://arxiv.org/pdf/2605.09701) · [Code](https://github.com/damonxzhou/DriveFuture) · [Portal](https://neurips.cc/virtual/2026))
  Rather than predicting future latents as an auxiliary loss and discarding them, DriveFuture conditions both its latent state and its diffusion trajectory planner directly on predicted future world states. State-of-the-art results on NAVSIM (including NAVSIM-v2 navhard and navtest).

- **AutoVLA-D — *Learning a Trajectory-Geometric Condition from Reasoning for VLA Planning*** ([Abstract](https://arxiv.org/abs/2611.12382) · [PDF](https://arxiv.org/pdf/2611.12382) · [Portal](https://neurips.cc/virtual/2026))
  Introduces *TrajCond*, a discrete differential action trajectory predicted between language reasoning and continuous waypoint regression — preserving crisp maneuver decisions (yield, creep, turn) that direct regression often smears out.

### 6. Foundation Models, VLAs & Safety ([Module 9](/posts/robotics/autonomous-stack-module-9-foundation-models), [VLA Models](/posts/robotics/vla-models-data-architecture-evaluation))

- **LaST-VLA — *Thinking in Latent Spatio-Temporal Space*** ([Abstract](https://arxiv.org/abs/2603.01928) · [PDF](https://arxiv.org/pdf/2603.01928) · [Portal](https://neurips.cc/virtual/2026))
  Replaces brittle text chain-of-thought with a physically grounded latent spatio-temporal reasoning space. Distills 3D geometry from foundation models (e.g., VGGT) and dynamic foresight from world models (e.g., Cosmos), then refines trajectories with GRPO. Reports 91.3 PDMS on NAVSIM v1 and 87.1 EPDMS on NAVSIM v2.

- **SelfCritic-VLA — *Language as Intrinsic Critic*** ([Schedule](https://neurips.cc/Conferences/2026/Schedule) · [Portal](https://neurips.cc/virtual/2026))
  Uses language as an intrinsic critic *only during RL training*: the model critiques its own sampled trajectories, proposes counterfactuals, filters them with grounded rewards, and optimizes via GRPO — keeping inference fast and single-stage. Reports 91.7 PDMS on NAVSIM v1 and 78.29 on Bench2Drive.

- **Say the Same, Act Differently — *Diagnosing and Steering Text–Action Divergence in Reasoning VLAs*** ([Abstract](https://arxiv.org/abs/2611.04166) · [PDF](https://arxiv.org/pdf/2611.04166) · [Portal](https://neurips.cc/virtual/2026))
  The must-read safety paper of the conference. Using the *Text-Neutral Action-Subspace* (TNAS) diagnostic, the authors show action-sensitive directions in hidden state space are nearly orthogonal to text-loss gradients. In Alpamayo evaluations, TNAS-guided visual perturbations caused new collisions in **over 50%** of tested obstacle scenes while leaving the text rationale completely unchanged. Takeaway for every AV team: safety monitors must audit the action channel directly, never just the explanation.

## Workshops, slides & recordings

- **[World Models for Physical AI](https://www.worldmodels-physicalai.com/)** — Focused on learned physical-world dynamics as a substrate for embodied AI, robotics, and autonomous driving (held Dec 11, 2026).
- **[NeurIPS 2026 Virtual Platform](https://neurips.cc/virtual/2026)** — Official portal for uploaded slides and talk recordings as sessions finalize.
- **[NeurIPS 2026 Official Schedule](https://neurips.cc/Conferences/2026/Schedule)** — Full schedule across Sydney, Atlanta, and Paris tracks.

*Links verified December 12, 2026. To filter these papers by stack topic or browse future conference digests, check the new [Conference Summaries](/conferences) section.*
