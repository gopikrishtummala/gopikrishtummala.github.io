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
  },
  {
    id: "autonomous-stack",
    title: "The Autonomous Stack",
    track: "Robotics",
    description:
      "Nine modules through a self-driving system: architecture, sensors, calibration, localization, mapping, perception, prediction, planning and foundation models.",
  },
  {
    id: "diffusion",
    title: "Diffusion Models",
    track: "GenAI Systems",
    description:
      "Eight parts from the core idea of diffusion to images, sampling and guidance, video, training, action and physics-aware generation.",
  },
  {
    id: "mlops-map",
    title: "Infrastructure-First MLOps",
    track: "MLOps & Production",
    description:
      "A map and nine modules covering the infrastructure under every model, from data formats to serving, kernels and orchestration.",
  },
  {
    id: "agentic-ai",
    title: "Agentic AI Design Patterns",
    track: "Agentic AI",
    description:
      "A map and five parts: the agent loop, memory and tools, agents in the world, failure modes, and production.",
  },
  {
    id: "agent-harnesses",
    title: "Agent Harnesses",
    track: "Agentic AI",
    description:
      "The code around the model, and two harnesses in depth: scientific discovery and rebuilding software.",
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
