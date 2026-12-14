/**
 * Conference Summaries: agent-assisted paper digests mapped across all tracks
 * of the site (Fundamentals, GenAI, MLOps, Robotics, Agentic AI, Vision, MLSD).
 *
 * Every external URL here is a canonical primary source (arXiv abstract/PDF,
 * GitHub repository, or official conference/workshop page). Where conference
 * slides or recordings are hosted behind the attendee virtual platform or not
 * yet posted publicly, links point to the official conference portal rather
 * than unverified URLs.
 */

export type ModuleLink = {
  label: string;
  href: string;
};

export type PaperLink = {
  label: "Abstract" | "PDF" | "Code" | "Workshop" | "Slides / Video Portal" | "Schedule";
  href: string;
  note?: string;
};

export const TOPICS = [
  "All",
  "Best Papers & Awards",
  "Generative AI & World Models",
  "Agentic AI & Reasoning",
  "ML Fundamentals & Theory",
  "Robotics & Embodied AI",
  "Autonomous Driving",
] as const;

export type ConferenceTopic = Exclude<(typeof TOPICS)[number], "All">;

export type ConferencePaper = {
  id: string;
  title: string;
  shortName: string;
  authors: string;
  track: string;
  award?: "Best Paper" | "Oral" | "Spotlight" | "Test of Time";
  topic: ConferenceTopic;
  problem: string;
  coreIdea: string;
  whyItMatters: string;
  keyResult: string;
  stackLinks: ModuleLink[];
  links: PaperLink[];
};

export type ConferenceDigest = {
  id: string;
  icon: string;
  name: string;
  shortName: string;
  edition: string;
  dates: string;
  locations: string;
  lastVerified: string;
  tagline: string;
  intro: string;
  workflowNote: string;
  keyThemes: { title: string; summary: string }[];
  workshops: { name: string; focus: string; url: string; urlLabel: string }[];
  officialLinks: PaperLink[];
  papers: ConferencePaper[];
};

export const CONFERENCES: ConferenceDigest[] = [
  {
    id: "neurips-2026",
    icon: "🏛️",
    name: "NeurIPS 2026",
    shortName: "NeurIPS 2026",
    edition: "40th Annual Conference on Neural Information Processing Systems",
    dates: "Sydney main site: Dec 6–12, 2026 · Atlanta & Paris satellites: Dec 9–13, 2026",
    locations: "Sydney, Australia · Atlanta, GA · Paris, France",
    lastVerified: "December 13, 2026",
    tagline:
      "Best papers, orals, and thought-provoking digests across reasoning, generative models, agentic AI, robotics, and autonomous driving.",
    intro:
      "Eighteen standout NeurIPS 2026 papers selected from over 30,000 submissions — including the Main Track Best Papers, Test of Time award, single-step generative modeling orals, recursive agentic architectures, human-aware robotics, and autonomous driving.",
    workflowNote:
      "Compiled with an agent workflow: scan accepted awards, orals, spotlights, and domain tracks; map each paper onto the learning tracks in this site; verify primary-source arXiv PDFs and code links; and publish concise community digests.",
    keyThemes: [
      {
        title: "Cascaded & recursive reasoning replaces brute-force scaling",
        summary:
          "Best Paper winner Nemotron-Cascade avoids cross-domain RL interference via sequential domain-by-domain training, while Recursive Language Models treat long prompts as executable environments.",
      },
      {
        title: "Single-step generation & world models grow up",
        summary:
          "Kaiming He's Drifting oral generates high-quality images in one step, SplitMoE fixes video diffusion routing, and LeCun's LeJEPA pins down when world models actually learn latent dynamics.",
      },
      {
        title: "Agents learn reusable skills, not just trajectories",
        summary:
          "SkillRL turns execution successes and failures into reusable skills via RL, moving agent harnesses from hand-coded prompts toward self-improving skill libraries.",
      },
      {
        title: "Physical AI hits latency budgets and safety reality checks",
        summary:
          "In robotics and driving, HABIT models human-robot coordination, GlanceDrive and FIVE-VLA slash inference latency, and TNAS proves text rationales alone cannot certify safe control.",
      },
    ],
    workshops: [
      {
        name: "World Models for Physical AI",
        focus:
          "Learned models of physical-world dynamics as a computational backbone for embodied AI, robotics, and autonomous driving (Dec 11, 2026).",
        url: "https://www.worldmodels-physicalai.com/",
        urlLabel: "Workshop site",
      },
      {
        name: "NeurIPS 2026 Virtual Platform & Proceedings",
        focus:
          "Official hub for session recordings, uploaded slides, and poster details. Registered attendees can access full talk videos here as sessions finalize.",
        url: "https://neurips.cc/virtual/2026",
        urlLabel: "Virtual portal",
      },
      {
        name: "NeurIPS 2026 Official Schedule",
        focus:
          "Full conference schedule across Sydney, Atlanta, and Paris tracks, including Best Paper sessions, Generative AI, Agentic Systems, and Robotics.",
        url: "https://neurips.cc/Conferences/2026/Schedule",
        urlLabel: "Conference schedule",
      },
    ],
    officialLinks: [
      { label: "Schedule", href: "https://neurips.cc/Conferences/2026/Schedule" },
      { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026" },
      { label: "Workshop", href: "https://www.worldmodels-physicalai.com/" },
    ],
    papers: [
      {
        id: "nemotron-cascade",
        shortName: "Nemotron-Cascade",
        title: "Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models",
        authors: "Boxin Wang, Chankyu Lee, Nayeon Lee, Sheng-Chieh Lin, Wenliang Dai, Yang Chen, Yangyi Chen, Zhuolin Yang, Zihan Liu, Mohammad Shoeybi, Bryan Catanzaro, Wei Ping (NVIDIA)",
        track: "NeurIPS 2026 · Best Paper · arXiv:2512.13607",
        award: "Best Paper",
        topic: "Best Papers & Awards",
        problem:
          "Training one reasoning model with RL across math, code, alignment, and tool-use simultaneously causes severe cross-domain interference and uneven verification latency.",
        coreIdea:
          "Replaces mixed multi-domain RL with Cascade RL — sequential, domain-by-domain reinforcement learning stages (followed by multi-domain on-policy distillation in Nemotron-Cascade 2) so each capability stabilizes without fighting the others.",
        whyItMatters:
          "A blueprint for post-training general-purpose reasoning models at scale without blowing up RL infrastructure or regressing on earlier domains.",
        keyResult:
          "Selected as a NeurIPS 2026 Main Track Best Paper out of 30,000+ submissions; their 14B model achieves state-of-the-art reasoning and coding benchmarks.",
        stackLinks: [
          { label: "Reinforcement Learning", href: "/posts/fundamentals/reinforcement-learning-intuition-to-algorithms" },
          { label: "MLOps & Production", href: "/learn/mlops" },
          { label: "Post-Training Cheatsheet", href: "/cheatsheets/post-training" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2512.13607" },
          { label: "PDF", href: "https://arxiv.org/pdf/2512.13607" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "geometry-aware-similarity",
        shortName: "Metric Similarity Analysis",
        title: "Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds",
        authors: "N. Alex Cayco-Gajic, Arthur Pellegrino (ENS-PSL / UCL)",
        track: "NeurIPS 2026 · Best Paper · arXiv:2603.28764",
        award: "Best Paper",
        topic: "Best Papers & Awards",
        problem:
          "Standard representation similarity metrics (like CKA or linear Procrustes) compare neural activations in flat Euclidean ambient space, missing the curved intrinsic manifold where representations actually live.",
        coreIdea:
          "Introduces Metric Similarity Analysis (MSA), which uses Riemannian and statistical manifold geometry to compare neural representations by their intrinsic geodesic distances rather than ambient coordinates.",
        whyItMatters:
          "Gives ML researchers a principled way to tell whether two models learned genuinely different internal algorithms or merely rotated the same geometry.",
        keyResult:
          "NeurIPS 2026 Main Track Best Paper; cleanly distinguishes deep learning training regimes and representation dynamics that Euclidean metrics conflate.",
        stackLinks: [
          { label: "ML Fundamentals", href: "/learn/fundamentals" },
          { label: "Interpretability", href: "/cheatsheets/interpretability-fairness" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2603.28764" },
          { label: "PDF", href: "https://arxiv.org/pdf/2603.28764" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "scale-sensitive-shattering",
        shortName: "Scale-Sensitive Shattering",
        title: "Scale-Sensitive Shattering: Learnability and Evaluability at Optimal Scale",
        authors: "Shashaank Aiyer, Yishay Mansour, Shay Moran, Han Shao, Tom Waknine (UMD, Tel Aviv University, Technion, Google Research)",
        track: "NeurIPS 2026 · Best Paper · arXiv:2605.13684",
        award: "Best Paper",
        topic: "Best Papers & Awards",
        problem:
          "Classical VC-dimension theory breaks down for continuous, real-valued function classes, leaving open long-standing gaps between uniform convergence, agnostic learnability, and evaluability.",
        coreIdea:
          "Establishes near-optimal scale-sensitive connections using fat-shattering dimensions, proving tight characterization bounds for when real-valued predictors are both learnable and reliably evaluable.",
        whyItMatters:
          "Directly underpins statistical learning theory and evaluation — telling us when an empirical benchmark score can actually generalize to real-world error.",
        keyResult:
          "NeurIPS 2026 Main Track Best Paper; resolves decades-old open problems in statistical learning theory.",
        stackLinks: [
          { label: "Stats & Learning Theory", href: "/cheatsheets/stats-learning-theory" },
          { label: "LLM Evaluation", href: "/posts/generative-ai/llm-evaluation-is-it-actually-better" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2605.13684" },
          { label: "PDF", href: "https://arxiv.org/pdf/2605.13684" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "equality-of-opportunity",
        shortName: "Equality of Opportunity",
        title: "Equality of Opportunity in Supervised Learning (Test of Time Award)",
        authors: "Moritz Hardt, Eric Price, Nathan Srebro",
        track: "NeurIPS 2026 · Test of Time (2016)",
        award: "Test of Time",
        topic: "Best Papers & Awards",
        problem:
          "Simply removing sensitive attributes from training data ('fairness through unawareness') fails when proxy features encode the same demographic correlations.",
        coreIdea:
          "Introduced the foundational definitions of equalized odds and equality of opportunity, showing how to post-process any learned predictor to balance true-positive rates across groups.",
        whyItMatters:
          "Ten years on, every production ranking, lending, and safety-auditing pipeline still leans on these exact post-processing and disparity metrics.",
        keyResult:
          "Awarded the NeurIPS 2026 Test of Time Award for reshaping algorithmic fairness across theory and deployed ML systems.",
        stackLinks: [
          { label: "Interpretability & Fairness", href: "/cheatsheets/interpretability-fairness" },
          { label: "ML System Design", href: "/learn/ml-system-design" },
        ],
        links: [
          { label: "Schedule", href: "https://neurips.cc/Conferences/2026/Schedule" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS Test of Time session" },
        ],
      },
      {
        id: "generative-drifting",
        shortName: "Drifting Models",
        title: "Generative Modeling via Drifting",
        authors: "Kaiming He et al. (MIT & Harvard)",
        track: "NeurIPS 2026 · Oral · arXiv:2602.04770",
        award: "Oral",
        topic: "Generative AI & World Models",
        problem:
          "Diffusion and flow-matching models achieve remarkable visual quality, but require dozens of iterative denoising steps at inference time unless distilled afterwards.",
        coreIdea:
          "Formulates generative modeling as directly drifting a generator's output distribution toward the real data distribution during training — eliminating iterative sampling steps natively.",
        whyItMatters:
          "Challenges the assumption that high-fidelity generative models must pay an iterative sampling tax, connecting directly to our diffusion distillation and sampling posts.",
        keyResult:
          "Accepted as a NeurIPS 2026 Oral; delivers single-step image generation quality competitive with multi-step diffusion.",
        stackLinks: [
          { label: "Diffusion Distillation", href: "/posts/generative-ai/diffusion-distillation-fewer-steps" },
          { label: "Sampling & Guidance", href: "/posts/generative-ai/sampling-guidance-diffusion-models" },
          { label: "GenAI Systems", href: "/learn/gen-ai" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2602.04770" },
          { label: "PDF", href: "https://arxiv.org/pdf/2602.04770" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS Oral session" },
        ],
      },
      {
        id: "splitmoe-video",
        shortName: "SplitMoE",
        title: "Breaking the Uniformity Trap: Scaling Video Diffusion Model via SplitMoE",
        authors: "Yu Xu, Yuxin Zhang, et al.",
        track: "NeurIPS 2026 · Spotlight · arXiv:2609.17325",
        award: "Spotlight",
        topic: "Generative AI & World Models",
        problem:
          "Applying standard Mixture-of-Experts (MoE) layers uniformly to video diffusion transformers causes routing fragmentation across frames and temporal flickering.",
        coreIdea:
          "Splits the expert pool into Semantic Experts and Generic Experts with prototype-guided routing, matching capacity to visual semantics while keeping temporal consistency intact.",
        whyItMatters:
          "Directly bridges two core GenAI series topics — video diffusion scaling and sparse MoE routing — showing why naive MoE routing breaks on spatiotemporal tokens.",
        keyResult:
          "NeurIPS 2026 Spotlight; accelerates video diffusion convergence while improving temporal stability and visual fidelity.",
        stackLinks: [
          { label: "Video Diffusion", href: "/posts/generative-ai/video-diffusion-fundamentals" },
          { label: "VLM & MoE", href: "/posts/generative-ai/vlm-moe-qwen-train-to-deploy" },
          { label: "Modern Video Models", href: "/posts/generative-ai/modern-video-models-sora-veo-opensora" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2609.17325" },
          { label: "PDF", href: "https://arxiv.org/pdf/2609.17325" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS Spotlight" },
        ],
      },
      {
        id: "lejepa-world-model",
        shortName: "LeJEPA World Model",
        title: "When Does LeJEPA Learn a World Model?",
        authors: "David Klindt, Yann LeCun, Randall Balestriero (NYU)",
        track: "NeurIPS 2026 · arXiv:2605.26379",
        topic: "Generative AI & World Models",
        problem:
          "Joint-Embedding Predictive Architectures (JEPAs) avoid pixel-level reconstruction, yet it remained unclear when their latent space actually recovers true physical state variables rather than shortcuts.",
        coreIdea:
          "Proves a sharp identifiability theorem: LeJEPA (combining prediction alignment with Gaussian regularization such as SIGReg) linearly recovers the world's true latent variables from nonlinear observations if and only if those latents follow Gaussian dynamics.",
        whyItMatters:
          "Gives theoretical grounding to world-model debates in both GenAI and Robotics: predicting in latent space only works for planning when the representation preserves the underlying state geometry.",
        keyResult:
          "Establishes necessary and sufficient conditions for linear identifiability in predictive world models.",
        stackLinks: [
          { label: "Physics-Aware Video Models", href: "/posts/generative-ai/physics-aware-video-diffusion-models" },
          { label: "Multimodal Foundation Models", href: "/posts/generative-ai/multimodal-foundation-models-end-to-end" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2605.26379" },
          { label: "PDF", href: "https://arxiv.org/pdf/2605.26379" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "recursive-language-models",
        shortName: "Recursive Language Models",
        title: "Recursive Language Models",
        authors: "Alex Zhang, Tim Kraska, Omar Khattab (MIT)",
        track: "NeurIPS 2026 · arXiv:2512.24601",
        topic: "Agentic AI & Reasoning",
        problem:
          "Even frontier LLMs degrade when dense reasoning is required across massive contexts — attention dilutes and context windows hit hard ceilings.",
        coreIdea:
          "Instead of stuffing everything into one forward pass, Recursive Language Models treat the prompt as an external object that the model inspects, slices, and delegates recursively via executable code and sub-calls.",
        whyItMatters:
          "Blurring the line between model architecture and agent harness: this is literally the Agentic AI map (tool loop + sub-delegation) built straight into the reasoning loop.",
        keyResult:
          "Sustains high reasoning accuracy far beyond standard context-window limits on dense information tasks.",
        stackLinks: [
          { label: "Agentic AI Design Patterns", href: "/posts/agentic-ai/agentic-ai-design-patterns-part-1" },
          { label: "Agent Harness Engineering", href: "/posts/agentic-ai/agent-harness-engineering" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2512.24601" },
          { label: "PDF", href: "https://arxiv.org/pdf/2512.24601" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "skillrl",
        shortName: "SkillRL",
        title: "SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning",
        authors: "Peng Xia, Jianwen Chen, Huaxiu Yao (University of Chicago)",
        track: "NeurIPS 2026 · arXiv:2602.08234",
        topic: "Agentic AI & Reasoning",
        problem:
          "LLM agents trained only on raw action trajectories forget structural lessons across tasks and struggle to transfer strategies to new websites or tool environments.",
        coreIdea:
          "Distills both successful and failed agent rollouts into reusable, structured skills, then co-evolves the skill library and policy recursively with reinforcement learning.",
        whyItMatters:
          "Connects directly to Agentic AI Part 2 (memory & tools) and Designing Agent Teams — turning ad-hoc trial-and-error into durable, compounding skills.",
        keyResult:
          "Substantial generalization gains across web navigation, search, and interactive tool-use benchmarks compared to trajectory-only RL.",
        stackLinks: [
          { label: "Agentic AI: Memory & Tools", href: "/posts/agentic-ai/agentic-ai-design-patterns-part-2" },
          { label: "Designing Agent Teams", href: "/posts/agentic-ai/designing-agent-teams" },
          { label: "Agents Cheatsheet", href: "/cheatsheets/agents" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2602.08234" },
          { label: "PDF", href: "https://arxiv.org/pdf/2602.08234" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "habit-robotics",
        shortName: "HABIT",
        title: "HABIT: Human-Aware Behavior and Interaction Training Dataset for Robot Manipulation",
        authors: "Jaehwi Song, Suchae Jeong, Kimin Lee (KAIST)",
        track: "NeurIPS 2026 · Oral · arXiv:2606.31682",
        award: "Oral",
        topic: "Robotics & Embodied AI",
        problem:
          "Most robot manipulation datasets assume an empty tabletop, leaving policies brittle when a human reaches into the workspace, passes an object, or signals intent.",
        coreIdea:
          "Introduces a large-scale human-aware manipulation dataset and training benchmark focused on active coordination: yielding to avoid collisions, handing over objects, and reacting to human gestures in real time.",
        whyItMatters:
          "Brings general robotics closer to the interactive prediction problem we study in driving: once another intelligent actor shares your workspace, passive imitation is no longer enough.",
        keyResult:
          "Accepted as a NeurIPS 2026 Oral; enables robot policies to coordinate safely and fluidly alongside moving human partners.",
        stackLinks: [
          { label: "Robotics Track", href: "/learn/robotics" },
          { label: "VLA Models", href: "/posts/robotics/vla-models-data-architecture-evaluation" },
          { label: "Closed-Loop Prediction", href: "/posts/robotics/behavior-prediction-closed-loop-driving" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2606.31682" },
          { label: "PDF", href: "https://arxiv.org/pdf/2606.31682" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS Oral session" },
        ],
      },
      {
        id: "glancedrive",
        shortName: "GlanceDrive",
        title: "Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving",
        authors: "Arash Akbari, Nirav Savaliya, Vikrant Nagpure, Haruya Ishikawa, Yuki Kizumi, Yanzhi Wang, Nakul Agarwal",
        track: "NeurIPS 2026 · arXiv:2612.12009",
        topic: "Autonomous Driving",
        problem:
          "Deploying VLAs on a car breaks the latency budget: re-encoding multi-camera histories and decoding chain-of-thought text token-by-token takes too long for real-time control.",
        coreIdea:
          "Glance encodes only visual changes since the last full Look into delta tokens; a Gaze Policy chooses Look, Glance, or Hold; and One-Pass Decide scores candidate action phrases in a single forward pass.",
        whyItMatters:
          "Directly answers the Module 1 latency-budget trade-off and introduces a real-time AlpaSim protocol that advances the car during measured inference delay.",
        keyResult:
          "~6–10× faster average compute per timestep on base models like Alpamayo 1.5 and Qwen-Drive-1.0 while matching or improving minADE and driving scores.",
        stackLinks: [
          { label: "Module 1: Architecture", href: "/posts/robotics/autonomous-stack-module-1-architecture" },
          { label: "Module 9: Foundation Models", href: "/posts/robotics/autonomous-stack-module-9-foundation-models" },
          { label: "VLA Models", href: "/posts/robotics/vla-models-data-architecture-evaluation" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2612.12009" },
          { label: "PDF", href: "https://arxiv.org/pdf/2612.12009" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "five-vla",
        shortName: "FIVE-VLA",
        title: "FIVE-VLA: Fast and EffectIVE Autonomous Driving with Recurrent Action Memory",
        authors: "Kemal Oksuz, Alexandru Buburuzan, Yuhan Yao, Puneet K. Dokania",
        track: "NeurIPS 2026 · arXiv:2609.18623",
        topic: "Autonomous Driving",
        problem:
          "Most driving VLAs are oversized, burn hundreds of tokens per high-resolution frame, and lack lightweight temporal memory across consecutive maneuvers.",
        coreIdea:
          "Pairs an efficient high-resolution vision encoder (448×896 into just 98 tokens) with Recurrent Action Memory (RAM), conditioning current actions on prior action tokens while skipping autoregressive text generation.",
        whyItMatters:
          "Shows you do not need a multi-billion-parameter language loop to get strong VLA closed-loop driving within on-vehicle compute limits.",
        keyResult:
          "At 641M parameters, runs ~30 FPS on an A100 (~4 FPS on T4), an 8–30× speedup over legacy VLAs while completing ~10% more infraction-free Bench2Drive routes.",
        stackLinks: [
          { label: "Module 1: Architecture", href: "/posts/robotics/autonomous-stack-module-1-architecture" },
          { label: "VLA Models", href: "/posts/robotics/vla-models-data-architecture-evaluation" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2609.18623" },
          { label: "PDF", href: "https://arxiv.org/pdf/2609.18623" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "veloc-spar",
        shortName: "VeLoc-SPAR",
        title: "Trustworthy and Efficient Map-Free LiDAR Localization via Scan-Pose Alignment and Flow Matching",
        authors: "Haoze Chang, Dunqiang Liu, Minghang Zhu, Wen Li, Sheng Ao, Siqi Shen, Chenglu Wen, Cheng Wang",
        track: "NeurIPS 2026 · Main Track",
        topic: "Autonomous Driving",
        problem:
          "Map-free LiDAR localization removes the cost of maintaining heavy HD maps, but existing regressors struggle to signal when a predicted pose is actually unreliable.",
        coreIdea:
          "Combines VeLoc (a fast flow-matching pose regressor) with SPAR (a model-agnostic confidence estimator scoring scan-pose compatibility in a learned embedding space).",
        whyItMatters:
          "Connects directly to Modules 4 and 5: knowing when localization is untrustworthy matters as much as centimeter accuracy when GPS drops out.",
        keyResult:
          "Improves both map-free pose accuracy and failure detection efficiency; open-source implementation released on GitHub.",
        stackLinks: [
          { label: "Module 4: Localization", href: "/posts/robotics/autonomous-stack-module-4-localization" },
          { label: "Module 5: Mapping", href: "/posts/robotics/autonomous-stack-module-5-mapping" },
        ],
        links: [
          { label: "Code", href: "https://github.com/HaozeChang/VeLoc-SPAR" },
          { label: "Schedule", href: "https://neurips.cc/Conferences/2026/Schedule" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "resbev",
        shortName: "RESBev",
        title: "RESBev: Making BEV Perception More Robust",
        authors: "Lifeng Zhuo, Kefan Jin, Zhe Liu, Hesheng Wang",
        track: "NeurIPS 2026 · arXiv:2603.09529",
        topic: "Autonomous Driving",
        problem:
          "Bird's-eye-view (BEV) perception backbones degrade sharply under real-world weather, motion blur, sensor dropouts, and adversarial perturbations.",
        coreIdea:
          "Plug-and-play latent dynamic predictor that models spatiotemporal correlations across sequential BEV frames to reconstruct clean features without modifying the underlying backbone.",
        whyItMatters:
          "A clean architectural upgrade to the BEV workspace in Module 6: temporal dynamics act as a learned prior that catches corrupted single-frame measurements.",
        keyResult:
          "Significant robustness gains against both natural corruptions and adversarial attacks on nuScenes with a strong latency/efficiency trade-off.",
        stackLinks: [
          { label: "Module 6: Perception", href: "/posts/robotics/autonomous-stack-module-6-perception" },
          { label: "Module 2: Sensors", href: "/posts/robotics/autonomous-stack-module-2-sensors" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2603.09529" },
          { label: "PDF", href: "https://arxiv.org/pdf/2603.09529" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "maple",
        shortName: "MAPLE",
        title: "MAPLE: Latent Multi-Agent Play for End-to-End Autonomous Driving",
        authors: "Rajeev Yasarla, Deepti Hegde, Hsin-Pai Cheng, et al.",
        track: "NeurIPS 2026 · arXiv:2605.14201",
        topic: "Autonomous Driving",
        problem:
          "End-to-end planners trained via imitation learning on logged driving clips fail in closed loop because they never learn how their own actions make nearby road users react.",
        coreIdea:
          "Builds reactive multi-agent rollouts inside the VLA's latent space, controlling ego and nearby agents independently via SFT followed by RL with global, agent-specific, and diversity rewards.",
        whyItMatters:
          "Directly tackles the closed-loop feedback loop highlighted in Module 7 and the behavior-prediction essay without needing an external simulator at every RL step.",
        keyResult:
          "State-of-the-art closed-loop driving performance on Bench2Drive via reactive latent multi-agent training.",
        stackLinks: [
          { label: "Module 7: Prediction", href: "/posts/robotics/autonomous-stack-module-7-prediction" },
          { label: "Closed-Loop Prediction", href: "/posts/robotics/behavior-prediction-closed-loop-driving" },
          { label: "Module 8: Planning", href: "/posts/robotics/autonomous-stack-module-8-planning" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2605.14201" },
          { label: "PDF", href: "https://arxiv.org/pdf/2605.14201" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "drivefuture",
        shortName: "DriveFuture",
        title: "DriveFuture: Future-Aware Latent World Models for Autonomous Driving",
        authors: "damonxzhou et al.",
        track: "NeurIPS 2026 · arXiv:2605.09701",
        topic: "Autonomous Driving",
        problem:
          "Existing latent world models treat future latent states merely as auxiliary prediction targets, leaving trajectory planning largely decoupled from genuine foresight.",
        coreIdea:
          "Explicitly conditions current latent state modeling and a diffusion-based trajectory planner on predicted future world states (refined during training via cross-attention against ground-truth future latents).",
        whyItMatters:
          "A textbook Module 8 & 9 milestone: foresight becomes an input to planning rather than a side head thrown away at inference time.",
        keyResult:
          "State-of-the-art results on NAVSIM (including top rankings on NAVSIM-v2 navhard and navtest splits); code released on GitHub.",
        stackLinks: [
          { label: "Module 8: Planning", href: "/posts/robotics/autonomous-stack-module-8-planning" },
          { label: "Module 9: Foundation Models", href: "/posts/robotics/autonomous-stack-module-9-foundation-models" },
          { label: "Diffusion for Action", href: "/posts/generative-ai/diffusion-for-action-trajectories-policy" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2605.09701" },
          { label: "PDF", href: "https://arxiv.org/pdf/2605.09701" },
          { label: "Code", href: "https://github.com/damonxzhou/DriveFuture" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "last-vla",
        shortName: "LaST-VLA",
        title: "LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving",
        authors: "Yuechen Luo, Fang Li, Shaoqing Xu, et al.",
        track: "NeurIPS 2026 · arXiv:2603.01928",
        topic: "Robotics & Embodied AI",
        problem:
          "Explicit text Chain-of-Thought (CoT) in driving VLAs creates latency overhead and semantic-perceptual conflicts, while ungrounded latent CoT lacks 3D geometry and physical dynamics.",
        coreIdea:
          "Reasons inside a physically grounded latent spatio-temporal space using dual-feature alignment — distilling 3D geometry from foundation models (VGGT) and dynamic foresight from world models (Cosmos) — then refines trajectories with GRPO.",
        whyItMatters:
          "Shows where embodied foundation models are heading: keeping reasoning power while replacing brittle text tokens with geometrically grounded latent thought.",
        keyResult:
          "Reports 91.3 PDMS on NAVSIM v1 and 87.1 EPDMS on NAVSIM v2 alongside strong spatial-temporal reasoning on SURDS and NuDynamics.",
        stackLinks: [
          { label: "Module 9: Foundation Models", href: "/posts/robotics/autonomous-stack-module-9-foundation-models" },
          { label: "VLA Models", href: "/posts/robotics/vla-models-data-architecture-evaluation" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2603.01928" },
          { label: "PDF", href: "https://arxiv.org/pdf/2603.01928" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "text-action-divergence",
        shortName: "TNAS",
        title: "Say the Same, Act Differently: Diagnosing and Steering Text–Action Divergence in Reasoning VLAs",
        authors: "Zihao Feng, Qingzhao Zhang, Chunyu Xia, Bo Yu, Z. Morley Mao, Ramesh Govindan",
        track: "NeurIPS 2026 · arXiv:2611.04166",
        topic: "Agentic AI & Reasoning",
        problem:
          "Safety monitors and human reviewers increasingly trust a reasoning VLA's natural-language explanation as evidence that the system understands the scene and will act safely.",
        coreIdea:
          "Introduces the Text-Neutral Action-Subspace (TNAS) diagnostic, revealing that the directions most sensitive to physical actions are nearly orthogonal to text-loss gradients — allowing visual perturbations to flip actions while leaving text rationales word-for-word identical.",
        whyItMatters:
          "Crucial safety takeaway for both Agentic AI and Physical AI: a safe-sounding explanation never certifies a safe action. Guardrails must audit the action channel directly.",
        keyResult:
          "In Alpamayo evaluations, TNAS-guided perturbations triggered new collisions in over 50% of tested obstacle scenes under completely unchanged text explanations.",
        stackLinks: [
          { label: "Module 9: Foundation Models", href: "/posts/robotics/autonomous-stack-module-9-foundation-models" },
          { label: "VLA Models", href: "/posts/robotics/vla-models-data-architecture-evaluation" },
          { label: "Agentic Failure Modes", href: "/posts/agentic-ai/agentic-ai-design-patterns-part-4" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2611.04166" },
          { label: "PDF", href: "https://arxiv.org/pdf/2611.04166" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
    ],
  },
];

export const getConferenceById = (id: string) =>
  CONFERENCES.find(c => c.id === id);
