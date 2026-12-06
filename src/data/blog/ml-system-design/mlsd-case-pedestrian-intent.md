---
author: Gopi Krishna Tummala
pubDatetime: 2026-12-06T10:11:00Z
title: "ML System Design Case Study: Design Pedestrian Crossing-Intent Prediction"
featured: false
draft: false
tags:
  - ml-system-design
  - interview-prep
  - autonomous-driving
  - computer-vision
description: "Designing a system that predicts whether a pedestrian is about to step into the road, for a self-driving car: the object detection and tracking it builds on, a tight on-vehicle compute budget, camera and lidar input, labels mined from what happened next in driving logs, safety-weighted metrics, rare scenarios, and the replay and simulation that come before road testing."
track: ML System Design
series_id: mlsd-case-studies
series_order: 11
type: interview
difficulty: Advanced
interview_relevance:
  - System Design
estimated_read_time: 11
---

*By Gopi Krishna Tummala*

*How to design a model that tells a self-driving car a pedestrian is about to cross, a second or two before they do, inside a fixed onboard compute budget.*

---

A pedestrian stands at the kerb in the middle of a block, nowhere near a crosswalk. They glance over their shoulder at the traffic, shift their weight, and take a half step forward. A human driver reads that in a fraction of a second and eases off the accelerator. A car that only tracks the pedestrian's position sees someone standing still until they are already in the lane, and by then the stopping distance may be gone.

That is the problem: predict crossing intent before the motion starts. It's harder for pedestrians than for cars. A car mostly follows lanes and physics, while a pedestrian can turn, stop or start in a step, and the clues are in body pose, head direction and context rather than in velocity.

This post designs that system as an interview answer, from public knowledge of how such systems are generally built; it describes no particular company's stack. The running example: a self-driving car in a dense city, with cameras around the vehicle and a roof lidar, running perception on a fixed onboard computer. For every tracked pedestrian, the system should output the probability that they enter the drivable lane in the next few seconds, refreshed many times a second, for the planner to use.

## The idea in one picture

```mermaid
flowchart TB
  C["Cameras"] --> DET["Object detection<br/>2D and 3D boxes"]
  L["Lidar"] --> DET
  DET --> TR["Multi-object tracking<br/>IDs and history"]
  TR --> CROP["Per-pedestrian inputs<br/>image crops, pose, trajectory"]
  MAP["Map context<br/>kerbs, crosswalks, lanes"] --> INT
  CROP --> INT["Crossing-intent model<br/>P cross within T seconds"]
  INT --> PRED["Behaviour prediction<br/>and planner"]
  LOGS["Driving logs"] -. "auto-labels from<br/>what happened next" .-> INT
```

*Intent prediction is a small model at the end of a long chain. It can only be as good as the detection and tracking that feed it, and its labels come for free from the future recorded in the logs.*

## Frame the problem

The ML objective, in one sentence: for each tracked pedestrian, predict the probability that they enter the drivable area within the next $T$ seconds, given their recent history and the scene. $T$ of one to three seconds is a sensible range to propose: shorter is easy but useless for planning, and longer is mostly noise. The ML category is binary classification over a time series, per agent. A richer version predicts a full future trajectory; [behaviour prediction](/posts/robotics/autonomous-stack-module-7-prediction) covers that, and the binary intent signal is often one input to it.

The output is consumed by a planner, not shown to a person. That changes the framing questions ([Part 1](/posts/ml-system-design/mlsd-1-problem-framing) has the general method). The ones I'd ask: what horizon does the planner need, how often must it update, what is the compute budget, which sensors are available, and do we have years of driving logs. The last answer decides the label strategy, and it is usually yes.

## The building block: detection and tracking

Before intent, the car has to find pedestrians and follow each one over time. Interviewers often ask about this part directly.

Object detectors come in two families. Two-stage detectors, such as Faster R-CNN ([Ren et al. 2015](https://arxiv.org/abs/1506.01497)), first propose regions that might contain an object, then classify and refine each proposal. One-stage detectors, such as YOLO ([Redmon et al. 2015](https://arxiv.org/abs/1506.02640)), SSD and RetinaNet, predict boxes and classes directly from a dense grid of positions in one pass. Transformer detectors such as DETR ([Carion et al. 2020](https://arxiv.org/abs/2005.12872)) predict a set of objects directly.

| Detector family | How it works | Speed | Where it struggles |
|---|---|---|---|
| Two-stage | Propose regions, then classify and refine each | Slower, cost grows with proposals | Hard to fit a strict real-time budget |
| One-stage | Dense predictions over a grid in one pass | Fast, fixed cost | Historically weaker on small and occluded objects |
| Set prediction, DETR-style | Learned queries, one box per object, no NMS | Varies; efficient variants exist | Slower to train, small objects in early versions |

*An illustrative comparison. On a vehicle, the fixed cost per frame of one-stage detectors usually decides it.*

Dense detectors predict many overlapping boxes for each real object. Non-maximum suppression (NMS) cleans that up: sort boxes by confidence, keep the best, and drop any remaining box that overlaps it too much, measured by intersection over union:

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

In words: the area two boxes share divided by the area they cover together, so 1 is a perfect overlap and 0 is none. IoU also defines a correct detection when computing average precision. NMS has a known failure that matters for this problem: in a crowd of pedestrians, two real people standing close together overlap heavily, and NMS can delete one of them. That's a recall problem in exactly the scenes where pedestrians matter most.

On a car, detection is also 3D. Lidar gives each point a range, so pedestrians get a position in metres, not pixels. A common pattern is to detect in a bird's-eye view built from lidar and camera features, which the [perception module](/posts/robotics/autonomous-stack-module-6-perception) covers in depth.

Tracking links detections across frames into identities with histories. The classic recipe, as in SORT ([Bewley et al. 2016](https://arxiv.org/abs/1602.00763)), predicts each track's next position with a Kalman filter (a motion model that blends prediction and measurement by their uncertainties) and matches new detections to tracks by solving an assignment problem. Adding an appearance embedding helps re-identify someone after a brief occlusion. Tracking matters for intent because the intent model needs a clean history per person. An ID switch, where two people's tracks swap, hands the model someone else's past. The [computer vision series](/posts/computer-vision/computer-vision-module-8-video-and-tracking) has more on tracking-by-detection.

## The intent model and its compute budget

With a track per pedestrian, the intent model gathers its inputs:

- **Appearance:** image crops of the pedestrian over the last second or so, from which the model can read pose and head direction.
- **Motion:** the 3D trajectory from the tracker, with position, speed and heading relative to the kerb.
- **Context:** the map around them (distance to kerb, nearest crosswalk, road width), traffic light state, and nearby agents such as a gap in traffic.

```mermaid
flowchart LR
  A["Crop sequence"] --> E1["Image encoder<br/>shared with detector"]
  E1 --> T1["Temporal model<br/>GRU or small transformer"]
  B["Trajectory"] --> T2["Trajectory encoder"]
  M["Map and scene context"] --> E3["Context encoder"]
  T1 --> F["Fusion"]
  T2 --> F
  E3 --> F
  F --> O["P cross within T"]
```

*A typical intent model. Separate encoders for appearance, motion and context, fused late enough that each can be tested on its own. Reusing detector features keeps the appearance branch cheap.*

Research datasets for this task, such as JAAD and PIE, annotate pedestrians with crossing behaviour, and published models on them follow roughly this shape: a visual branch, a trajectory branch, and fusion. Which fusion works best is an empirical question, and an ablation that drops one branch at a time is how to answer it.

The compute budget shapes every choice. Sensors run at around 10 to 30 Hz, and the whole chain from sensor to planner might have on the order of 100 ms (illustrative). Detection takes the largest share. The intent model runs per pedestrian, so its cost scales with the crowd: twenty people at a busy corner means twenty inferences each cycle. Three habits keep it in budget. Reuse features the detector already computed instead of running a second image backbone on each crop. Batch all pedestrians into one inference. And prioritise: someone at the kerb ahead deserves full attention every frame, while someone fifty metres away on the far pavement can be scored less often. Quantisation and compilers such as TensorRT do the rest. [Part 7](/posts/ml-system-design/mlsd-7-serving) covers on-device serving in general.

## Labels from the future, and metrics that weight safety

This is the part of the design that makes the problem tractable. Hand-labelling intent is hard: a rater watching a clip has to guess what someone intended. But driving logs record what each pedestrian actually did next. For every frame at time $t$, look at the same track between $t$ and $t+T$: did it enter the drivable area? That answer is the label.

```mermaid
sequenceDiagram
  participant Log as Driving log
  participant Tr as Offline tracker
  participant Lb as Auto-labeller
  participant DS as Training set
  Log->>Tr: Full sequence, past and future
  Tr->>Lb: Clean tracks, smoothed with hindsight
  Lb->>Lb: For each frame t, did the track<br/>enter the lane before t plus T?
  Lb->>DS: Inputs up to t, label from the future
  Note over Lb,DS: Humans audit a sample<br/>and fix hard cases
```

*Auto-labelling with hindsight. The offline tracker can use future frames to fix mistakes, so labels are cleaner than anything computed live, and they cost almost nothing per example.*

Two cautions belong in the answer, and [Part 4](/posts/ml-system-design/mlsd-4-data-and-labels) has the general version. First, the car's own behaviour shapes the label. If the logged car slowed and the pedestrian then crossed, would they have crossed if it hadn't? Logs record one outcome, influenced by the car. Second, "entered the lane" is a geometric rule, and it needs care at edge cases: a pedestrian stepping into the gutter to pass a parked car, or someone walking along the road edge. A sample of auto-labels should be audited by people, and the rules refined.

For metrics, accuracy and F1 are the wrong summary, because the two errors have very different costs. A miss (the pedestrian crosses and the model said no) is a safety risk. A false alarm (the model said cross and they didn't) causes phantom braking, which is uncomfortable and can itself cause a rear-end collision. The metric I'd lead with is recall at a fixed false-positive rate: set the false-alarm rate the planner can tolerate, then maximise the share of real crossings caught.

The second metric is time-to-event: how many seconds before the pedestrian entered the lane did the model first cross the threshold? A detection 0.2 seconds before entry is almost useless; 1.5 seconds is enough to slow smoothly. Report recall at several lead times. Slice everything by distance, by occlusion, by lighting and by whether a crosswalk is present, because averages hide the scenes that matter. For detection itself, mAP with an IoU threshold is standard, but recall on pedestrians in the near range counts most. [Part 2](/posts/ml-system-design/mlsd-2-metrics) covers choosing metrics that match the cost of each error.

## Rare scenarios, replay and simulation

Most pedestrians in the logs are on pavements doing nothing interesting. Mid-block crossings, children running after a ball, someone stepping out from between parked vans: these are rare, and they are the cases the model exists for. Random sampling of logs gives a training set dominated by easy negatives.

So the data pipeline is a mining loop. Search the logs for signals that something interesting happened: hard braking, a safety driver taking over, a pedestrian track that entered the lane, a large disagreement between the model's prediction and what happened. Pull those scenes, label them, add them to training, retrain, and search again with the new model. Embeddings of scenes make "find more like this one" queries possible across years of driving. [Part 9](/posts/ml-system-design/mlsd-9-scaling-monitoring) covers retraining loops like this in general.

Nothing goes on the road until it has passed a ladder of offline checks.

```mermaid
flowchart TB
  A["Offline metrics<br/>on held-out logs"] --> B["Open-loop replay<br/>run on recorded drives"]
  B --> C["Closed-loop simulation<br/>agents react to the car"]
  C --> D["Closed test track<br/>staged crossings"]
  D --> E["Road testing<br/>with safety drivers"]
  E --> F["Gradual wider release"]
  E -. "new failure cases" .-> A
```

*The validation ladder. Each rung is more realistic and more expensive than the one before; a model only moves up when it passes, and failures found higher up become test cases lower down.*

Open-loop replay runs the new model on recorded drives and compares its outputs with what happened, including scenario regression suites built from past failures. Its limit is that the car can't react differently from the recording, so it says nothing about how a change in braking affects the pedestrian. Closed-loop simulation, where simulated agents respond to the car, fills that gap, at the cost of realism: simulated pedestrians are only as good as their behaviour models. Then a closed track with staged scenarios, then supervised road testing, then gradual release. This is the AV version of [Part 8](/posts/ml-system-design/mlsd-8-online-testing), with simulation in place of an A/B test.

## Where this question bends the formula

The latency budget is tens of milliseconds on a fixed computer that can't scale up under load. On a server you add machines; on a car you cut model size.

Metrics are about safety, not engagement, and they are asymmetric. The design is judged on its worst cases, not its average, which is why slicing and scenario suites carry more weight than a single score.

Labels come for free from the future, which is the rare case where data is easier than in most problems. The difficulty moves to finding the rare scenes worth labelling.

There's no online experiment in the usual sense. You can't randomise users into a riskier arm, so evaluation leans on replay, simulation and staged testing.

## In an interview

**"One-stage or two-stage detector?"** One-stage, for its fixed and predictable cost per frame, plus attention to small and occluded pedestrians through higher-resolution features and crowd-aware NMS.

**"Camera only, or lidar too?"** Lidar gives accurate range and works in the dark; cameras give pose, gaze and colour. Intent needs both: lidar for where the person is and how fast they move, camera for what they are about to do.

**"What about a pedestrian hidden behind a parked van?"** The model can't predict someone it can't see. The planner should treat occluded areas near the road as possibly containing a pedestrian and slow down, which is a planning choice, not an intent-model one.

**"How would you know the model is safe enough to ship?"** Recall at the agreed false-positive rate and lead time across every scenario slice, no regressions on the failure suite, then simulation and staged testing results. Not one aggregate number.

## What I'd remember

**Intent is the last link in a chain.** Detection recall and tracking quality cap what the intent model can do, so measure them first.

**The future is the label.** Logs record what each pedestrian did next, so auto-labelling with hindsight gives cheap labels at scale; audit them, and remember the logged car influenced the outcome.

**Lead with recall at a fixed false-positive rate, plus lead time.** A miss and a phantom brake have very different costs, and a late detection is barely a detection.

**The rare scenes are the product.** Build a mining loop that finds them in the logs, and judge the model on scenario slices rather than averages.

**Replay, simulate, stage, then drive.** Each rung catches what the one below can't.

---

*This post is my own write-up from public sources; the outline of topics draws on Alireza Dirafzoon's [ML system design notes](https://github.com/alirezadir/AIMLInterviews/tree/main/src/MLSD) (MIT licence).*
