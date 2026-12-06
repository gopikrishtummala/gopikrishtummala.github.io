/**
 * Learning tracks: the subject areas of the site.
 *
 * This is the single source of truth for track names, URLs and copy. The post
 * schema (src/content.config.ts), the track pages, the homepage and the cards
 * all read from here. A track contains series (src/data/series.ts) and
 * standalone posts.
 *
 * `id` is the URL segment: /learn/<id>. Changing it changes the URL.
 * `icon` is a decorative emoji for tiles; it is hidden from screen readers.
 * `name` is what posts put in their `track:` frontmatter.
 * Learning-path steps may use **bold** for emphasis; nothing else is parsed.
 */
export const TRACKS = [
  {
    id: "fundamentals",
    icon: "📐",
    name: "Fundamentals",
    title: "ML Fundamentals",
    subtitle: "The theory round",
    blurb: "Gradient boosting, backprop, transformers, VAEs and RL, from intuition to math.",
    description:
      "Core machine learning ideas, from gradient boosting and backpropagation to transformers, VAEs and reinforcement learning, plus interview preparation.",
    path: [
      "Start with **XGBoost** for gradient boosting and second-order optimization",
      "Work through **Backpropagation** and **Transformers** for how networks learn and attend",
      "Explore **VAEs** for probabilistic generative models",
      "Finish with **Reinforcement Learning** for sequential decision-making",
    ],
    accent: "from-blue-500 to-indigo-500",
  },
  {
    id: "gen-ai",
    icon: "🧠",
    name: "GenAI Systems",
    title: "GenAI & LLM Systems",
    subtitle: "The system design round",
    blurb: "Diffusion, video generation, vision-language models and LLM evaluation.",
    description:
      "How generative models are built, trained, evaluated and deployed: diffusion for images, video and action, vision-language and mixture-of-experts models, RAG and evaluation.",
    path: [
      "Start with the **Diffusion** series, from foundations to video and physics-aware models",
      "Move to **Vision-Language Models** and **Mixture of Experts** for multimodal systems",
      "Learn **LLM Evaluation** to tell whether a model is actually better",
      "Finish with **Multi-Stage Generation Pipelines** for production image and video systems",
    ],
    accent: "from-purple-500 to-fuchsia-500",
  },
  {
    id: "mlops",
    icon: "⚙️",
    name: "MLOps & Production",
    title: "MLOps & Production",
    subtitle: "The infrastructure round",
    blurb: "Data formats, dataloaders, distributed training, serving and kernels.",
    description:
      "The infrastructure under every model: data formats, dataloaders, distributed training, post-training, serving with vLLM, custom kernels and pipeline orchestration.",
    path: [
      "Start with **the MLOps map** for how the layers fit together",
      "Build up from **Parquet and Arrow** and **Dataloaders** to **Training Frameworks**",
      "Serve models with **vLLM** and follow **the life of a request**",
      "Finish with **Custom Kernels** and **Pipeline Orchestration**",
    ],
    accent: "from-cyan-500 to-blue-500",
  },
  {
    id: "robotics",
    icon: "🏎️",
    name: "Robotics",
    title: "Autonomous & Real-World AI",
    subtitle: "Systems that act",
    blurb: "The autonomous driving stack, from sensors to planning, and VLA models.",
    description:
      "How self-driving cars and robots work: sensors, calibration, localization, mapping, perception, prediction, planning, and the foundation models that act in the world.",
    path: [
      "Start with **Module 1: Architecture** for the map of the autonomous stack",
      "Follow the stack from **Sensors** and **Calibration** to **Perception** and **Prediction**",
      "Finish with **Planning** and **Foundation Models** for driving",
      "Go further with **Vision-Language-Action Models**",
    ],
    accent: "from-orange-500 to-red-500",
  },
  {
    id: "agentic-ai",
    icon: "🤖",
    name: "Agentic AI",
    title: "Agentic AI",
    subtitle: "Models that act",
    blurb: "Agent loops, tools, memory, orchestration and the harnesses around them.",
    description:
      "From the agent loop to production: tools, memory, orchestration, failure modes, and the harnesses that turn a model into a working agent.",
    path: [
      "Start with **the agentic AI map** for the design patterns",
      "Work through **Parts 1 to 5**, from the loop to production",
      "Then read **Agent Harnesses** for the code around the model",
      "Finish with the **discovery** and **software-rebuilding** harnesses",
    ],
    accent: "from-pink-500 to-rose-500",
  },
  {
    id: "computer-vision",
    icon: "👁️",
    name: "Computer Vision",
    title: "Computer Vision",
    subtitle: "How machines see",
    blurb: "From image formation and filters to vision foundation models.",
    description:
      "From image formation and filters to vision foundation models: classification, detection, segmentation, video, 3D and open-vocabulary vision, explained through intuition.",
    path: [
      "Start with **Module 1** for the map of vision tasks and how the field evolved",
      "Build the foundations: **Image Formation and Filtering**, then **Feature Detection and Matching**",
      "Move through **CNNs** and **Vision Transformers** for the backbones",
      "Then **Detection**, **Segmentation**, **Video** and **3D** for the core tasks",
      "Finish with **Vision Foundation Models** for open-vocabulary vision and VLMs",
    ],
    accent: "from-teal-500 to-cyan-500",
  },
  {
    id: "ml-system-design",
    icon: "🧭",
    name: "ML System Design",
    title: "ML System Design",
    subtitle: "The ML design round",
    blurb: "A nine-step formula and worked designs for recommendation, search, ranking and safety.",
    description:
      "A repeatable formula for designing production ML systems, from framing the problem and choosing metrics to serving, testing and monitoring, applied to recommendation, search, ads, content safety, perception and LLM systems.",
    path: [
      "Start with **the formula** for the nine steps on one page",
      "Work through the steps, from **framing** and **metrics** to **serving** and **monitoring**",
      "Apply it to **GenAI and LLM systems**",
      "Then practise on the **case studies**: recommendations, search, ads, safety and perception",
    ],
    accent: "from-emerald-500 to-teal-500",
  },
] as const;

export type TrackDef = (typeof TRACKS)[number];
export type TrackId = TrackDef["id"];
export type TrackName = TrackDef["name"];

export const TRACK_NAMES = TRACKS.map(t => t.name) as unknown as [
  TrackName,
  ...TrackName[],
];

export const getTrackByName = (name: string) =>
  TRACKS.find(t => t.name === name);

export const getTrackById = (id: string) => TRACKS.find(t => t.id === id);

/** Render a learning-path step: escape HTML, then turn **x** into <strong>. */
export const renderPathStep = (step: string) =>
  step
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
