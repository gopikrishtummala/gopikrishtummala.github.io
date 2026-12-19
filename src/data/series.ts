/**
 * Series: ordered learning journeys inside a track.
 *
 * A post joins a series with two frontmatter fields:
 *
 *   series_id: computer-vision
 *   series_order: 3
 *
 * `series_order` runs 1..N with no gaps or duplicates. A series may also have
 * one hub post at `series_order: 0` (a map or overview that the numbered parts
 * hang off). scripts/check-content.mjs enforces this at build time.
 *
 * `prerequisites` and `outcomes` appear on the track page above the module
 * list, so a reader can tell in a few seconds whether a series is for them.
 *
 * Order lives in frontmatter, not in filenames, so reordering a series never
 * changes a URL.
 */
export const SERIES = [
  {
    id: "computer-vision",
    title: "Computer Vision: How Machines See",
    track: "Computer Vision",
    description:
      "Ten modules from how images form to vision foundation models, followed through one self-checkout camera.",
    prerequisites: ["Comfort with basic linear algebra (vectors, matrices)", "A rough idea of what a neural network is; Backpropagation in the Fundamentals track helps"],
    outcomes: ["Explain how a camera turns light into pixels, and what filters and features do", "Compare CNNs and vision transformers and say when each fits", "Reason about detection, segmentation, tracking and 3D as one family of tasks", "Know what open-vocabulary and vision-language models change"],
  },
  {
    id: "autonomous-stack",
    title: "The Autonomous Stack",
    track: "Robotics",
    description:
      "Nine modules through a self-driving system: architecture, sensors, calibration, localization, mapping, perception, prediction, planning and foundation models.",
    prerequisites: ["No driving background needed", "Computer Vision Modules 1 and 6 help for the perception module"],
    outcomes: ["Sketch the modules of a self-driving stack and how data flows between them", "Explain why calibration, time sync and localization quietly decide safety", "Describe how prediction and planning interact", "Judge where foundation models fit in a driving system"],
  },
  {
    id: "diffusion",
    title: "Diffusion Models",
    track: "GenAI Systems",
    description:
      "Eight parts from the core idea of diffusion to images, sampling and guidance, video, training, action and physics-aware generation.",
    prerequisites: ["Basic probability (Gaussians, sampling)", "Familiarity with neural network training"],
    outcomes: ["Explain diffusion as learning to reverse noise", "Trace how images, video and trajectories are generated and guided", "Describe the data, pre-training and post-training lifecycle", "Tell looking right apart from being physically right"],
  },
  {
    id: "mlops-map",
    title: "Infrastructure-First MLOps",
    track: "MLOps & Production",
    description:
      "A map and ten modules covering the infrastructure under every model, from Parquet and Lance to dataloaders, serving, kernels and orchestration.",
    prerequisites: ["Have trained a model in PyTorch or similar", "Basic command line and Python"],
    outcomes: ["Place any ML infrastructure tool on the map from data to serving", "Explain why data layout and dataloaders often set training speed", "Reason about memory when splitting training or serving a model", "Choose the right layer for orchestration"],
  },
  {
    id: "agentic-ai",
    title: "Agentic AI Design Patterns",
    track: "Agentic AI",
    description:
      "A map and five parts: the agent loop, memory and tools, agents in the world, failure modes, and production.",
    prerequisites: ["Have used an LLM API or chat assistant", "No agent framework experience needed"],
    outcomes: ["Explain the agent loop and the ways agents think harder", "Design memory, tool use and orchestration for an agent", "Recognise common failure modes and how to catch them", "Plan what an agent needs before production"],
  },
  {
    id: "agent-harnesses",
    title: "Agent Harnesses",
    track: "Agentic AI",
    description:
      "The code around the model, two harnesses in depth (scientific discovery and rebuilding software), how to make your own repository one, what carries across coding tools, and how to design a team of agents for a large task.",
    prerequisites: ["Agentic AI Parts 1 and 2, or equivalent experience building with LLMs"],
    outcomes: ["Explain what a harness adds around a model", "Describe how discovery harnesses generate and test ideas", "Understand how agents can study and rebuild software", "Turn a large repository into one agents can work in, and know what to build first", "Tell apart what ports between coding agents and what you rewrite per tool", "Design an agent team for a large task, and know which decisions stay yours"],
  },
  {
    id: "mlsd-formula",
    title: "The ML System Design Formula",
    track: "ML System Design",
    description:
      "A map and ten parts: the nine steps of designing a production ML system, followed through one homepage video recommender, and the same steps applied to LLM systems.",
    prerequisites: ["Have trained and evaluated a model", "Basic idea of how a web service handles requests"],
    outcomes: ["Turn a vague product ask into an ML objective with inputs, outputs and a label", "Pick offline and online metrics and explain why they disagree", "Lay out a funnel of retrieval, ranking and re-ranking that meets a latency budget", "Plan data, features, models, serving, launch and monitoring as one system", "Adapt the same steps to RAG and agent systems"],
  },
  {
    id: "mlsd-case-studies",
    title: "ML System Design Case Studies",
    track: "ML System Design",
    description:
      "Twelve worked designs using the formula: recommendations, social graphs, feeds, ads, search, content safety, pedestrian perception and a retrieval-augmented assistant.",
    prerequisites: ["The ML System Design Formula map, or equivalent experience"],
    outcomes: ["Recognise which pattern a question is: funnel recommender, search, classifier or detector", "Make and defend the key trade-off in each design", "Spot the problems specific to each domain, such as cold start, position bias, label delay and adversaries", "Run a full design in about 45 minutes"],
  },
] as const;

export type SeriesDef = (typeof SERIES)[number];
export type SeriesId = SeriesDef["id"];

export const SERIES_IDS = SERIES.map(s => s.id) as unknown as [
  SeriesId,
  ...SeriesId[],
];

export const getSeriesById = (id: string | undefined) =>
  id ? SERIES.find(s => s.id === id) : undefined;
