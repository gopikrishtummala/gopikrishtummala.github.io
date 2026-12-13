/**
 * Conference Summaries: agent-assisted paper digests mapped directly onto
 * the series and modules of this site.
 *
 * Every external URL here is a canonical primary source (arXiv abstract/PDF,
 * GitHub repository, or official conference/workshop page). Where conference
 * slides or recordings are hosted behind the attendee virtual platform or not
 * yet posted publicly, we label the link as the conference portal rather than
 * inventing a direct video URL.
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

export type ConferencePaper = {
  id: string;
  title: string;
  shortName: string;
  authors: string;
  track: string;
  topic:
    | "Architecture & Latency"
    | "Localization & Mapping"
    | "Perception & BEV"
    | "Prediction & Closed-Loop"
    | "Planning & World Models"
    | "VLA & Safety";
  problem: string;
  coreIdea: string;
  whyItMatters: string;
  keyResult: string;
  stackLinks: ModuleLink[];
  links: PaperLink[];
};

export type ConferenceDigest = {
  id: string;
  name: string;
  edition: string;
  dates: string;
  locations: string;
  lastVerified: string;
  seriesTitle: string;
  seriesHref: string;
  intro: string;
  workflowNote: string;
  keyThemes: { title: string; summary: string }[];
  workshops: { name: string; focus: string; url: string; urlLabel: string }[];
  officialLinks: PaperLink[];
  papers: ConferencePaper[];
};

export const TOPICS = [
  "All",
  "Architecture & Latency",
  "Localization & Mapping",
  "Perception & BEV",
  "Prediction & Closed-Loop",
  "Planning & World Models",
  "VLA & Safety",
] as const;

export const CONFERENCES: ConferenceDigest[] = [
  {
    id: "neurips-2026",
    name: "NeurIPS 2026",
    edition: "40th Annual Conference on Neural Information Processing Systems",
    dates: "Sydney main site: Dec 6–12, 2026 · Atlanta & Paris satellites: Dec 9–13, 2026",
    locations: "Sydney, Australia · Atlanta, GA · Paris, France",
    lastVerified: "December 12, 2026",
    seriesTitle: "The Autonomous Stack",
    seriesHref: "/posts/robotics/autonomous-stack-module-1-architecture",
    intro:
      "Twelve NeurIPS 2026 papers that directly overlap with The Autonomous Stack series — from latency-aware VLAs and map-free LiDAR localization to BEV robustness, reactive multi-agent rollouts, world-model planners, and text–action safety auditing.",
    workflowNote:
      "These digests were compiled with an agent workflow: discover accepted papers across the main track and physical AI workshops, map each paper back to the module it updates, verify primary-source links (arXiv PDF, code, conference portal), and publish the distilled notes here for the community.",
    keyThemes: [
      {
        title: "World models become planning-conditioned, not passive video",
        summary:
          "Papers like DriveFuture and GeRo stop treating future prediction as a decorative auxiliary loss and instead condition ego-action generation directly on latent future world states.",
      },
      {
        title: "Real-time latency budgets finally hit VLA research",
        summary:
          "GlanceDrive and FIVE-VLA tackle the exact p99 compute bottleneck from Module 1: compact delta updates, recurrent action memory, and single-pass scoring replace slow token-by-token reasoning.",
      },
      {
        title: "Closed-loop multi-agent interaction moves into latent space",
        summary:
          "MAPLE models ego and nearby-agent evolution jointly inside latent rollouts with RL, directly addressing the feedback loop explored in Module 7 and the closed-loop prediction post.",
      },
      {
        title: "Text rationales cannot certify safe physical actions",
        summary:
          "Say the Same, Act Differently proves that adversarial perturbations can flip a VLA's steering or braking while keeping its natural-language explanation word-for-word identical.",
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
          "Full conference schedule across Sydney, Atlanta, and Paris tracks, including Robot Learning, RoboPAD, and autonomous driving sessions.",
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
        id: "glancedrive",
        shortName: "GlanceDrive",
        title: "Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving",
        authors: "Arash Akbari, Nirav Savaliya, Vikrant Nagpure, Haruya Ishikawa, Yuki Kizumi, Yanzhi Wang, Nakul Agarwal",
        track: "NeurIPS 2026 · arXiv:2612.12009",
        topic: "Architecture & Latency",
        problem:
          "Deploying Vision-Language-Action (VLA) models on a car breaks the latency budget: re-encoding multi-camera video histories and generating chain-of-thought text token-by-token takes far too long for real-time control.",
        coreIdea:
          "Three-part acceleration: Glance encodes only visual changes since the last full Look into compact delta tokens; a Gaze Policy dynamically chooses Look, Glance, or Hold; and One-Pass Decide scores candidate action phrases in a single forward pass.",
        whyItMatters:
          "Directly answers the Module 1 latency-budget trade-off and introduces a real-time AlpaSim protocol that advances the vehicle on its previous plan during measured inference delay — exposing lag hidden by paused simulators.",
        keyResult:
          "~6–10× faster average compute per timestep on base models like Alpamayo 1.5 and Qwen-Drive-1.0 while matching or improving minADE and driving scores on PhysicalAI-AV and nuReasoning.",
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
        topic: "Architecture & Latency",
        problem:
          "Most driving VLAs are oversized, burn hundreds of tokens per high-resolution camera frame, and lack lightweight temporal memory across consecutive maneuvers like emergency braking or overtaking.",
        coreIdea:
          "Pairs an efficient high-resolution vision encoder (448×896 into just 98 tokens) with Recurrent Action Memory (RAM), conditioning current actions on prior action tokens while skipping autoregressive text generation entirely.",
        whyItMatters:
          "Shows you do not need a multi-billion-parameter language loop to get strong VLA closed-loop driving — hitting the on-vehicle compute envelope discussed in Module 1.",
        keyResult:
          "At 641M parameters, runs ~30 FPS on an A100 (~4 FPS on T4), an 8–30× speedup over legacy VLAs, completing ~10% more infraction-free Bench2Drive routes.",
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
        topic: "Localization & Mapping",
        problem:
          "Map-free LiDAR localization removes the cost of maintaining heavy HD maps, but existing regressors struggle to tell the rest of the stack when a predicted pose is actually wrong.",
        coreIdea:
          "Combines VeLoc (a fast flow-matching pose regressor for rapid refinement) with SPAR (a model-agnostic confidence estimator that scores scan-pose compatibility in a learned embedding space).",
        whyItMatters:
          "Connects directly to Modules 4 and 5: knowing your pose is unreliable matters as much as centimeter precision when GPS drops out or the road changes faster than an HD map.",
        keyResult:
          "Improves both map-free pose accuracy and failure detection efficiency; open-source implementation released under HaozeChang/VeLoc-SPAR.",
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
        topic: "Perception & BEV",
        problem:
          "Bird's-eye-view (BEV) perception backbones degrade sharply under real-world weather, motion blur, sensor dropouts, and adversarial perturbations.",
        coreIdea:
          "Plug-and-play latent dynamic predictor that reframes robustness as latent semantic prediction — modeling spatiotemporal correlations across sequential BEV frames to reconstruct clean features without modifying the underlying backbone.",
        whyItMatters:
          "A clean architectural upgrade to the BEV workspace covered in Module 6: temporal dynamics act as a learned prior that catches corrupted single-frame measurements before they poison prediction and planning.",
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
        id: "bevca",
        shortName: "BEVCA",
        title: "Towards Effective and Transferable Physical Camouflage against Multi-View BEV-based 3D Perception in Autonomous Driving",
        authors: "Linye Lyu, Jiawei Zhou, Daojing He, Yu Li",
        track: "NeurIPS 2026 · arXiv:2610.32230",
        topic: "Perception & BEV",
        problem:
          "Most adversarial camouflage research targets single-view 2D detectors. Multi-view BEV perception fuses several camera angles into one 3D space, raising the question of whether physical textures can still fool it.",
        coreIdea:
          "Pairs multi-view neural rendering with a BEV feature-based adversarial loss to optimize physical vehicle textures that remain effective and transferable across viewing angles and BEV model architectures.",
        whyItMatters:
          "Stress-tests the multi-camera fusion story in Modules 2 and 6 — reminding engineers why sensor diversity (lidar, radar) and redundancy still matter when camera-only BEV features share a single attack surface.",
        keyResult:
          "Demonstrates transferable evasion of 3D detection and segmentation across simulated and physical-world test conditions.",
        stackLinks: [
          { label: "Module 2: Sensors", href: "/posts/robotics/autonomous-stack-module-2-sensors" },
          { label: "Module 6: Perception", href: "/posts/robotics/autonomous-stack-module-6-perception" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2610.32230" },
          { label: "PDF", href: "https://arxiv.org/pdf/2610.32230" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "maple",
        shortName: "MAPLE",
        title: "MAPLE: Latent Multi-Agent Play for End-to-End Autonomous Driving",
        authors: "Rajeev Yasarla, Deepti Hegde, Hsin-Pai Cheng, et al.",
        track: "NeurIPS 2026 · arXiv:2605.14201",
        topic: "Prediction & Closed-Loop",
        problem:
          "End-to-end planners trained via imitation learning on logged driving clips fail in closed loop because they never learn how their own actions make nearby drivers, cyclists, and pedestrians react.",
        coreIdea:
          "Builds reactive multi-agent rollouts directly inside the VLA's latent space, controlling ego and nearby agents independently across multi-step horizons using supervised fine-tuning followed by RL with global, agent-specific, and diversity rewards.",
        whyItMatters:
          "Directly tackles the closed-loop feedback loop highlighted in Module 7 and the behavior-prediction essay — without needing an expensive external simulator at every RL step.",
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
        id: "gero",
        shortName: "GeRo",
        title: "Generative Scenario Rollouts for End-to-End Autonomous Driving",
        authors: "Rajeev Yasarla, Deepti Hegde, Shizhong Han, et al.",
        track: "NeurIPS 2026 · arXiv:2601.11475",
        topic: "Prediction & Closed-Loop",
        problem:
          "Standard VLA planners imitate a single ground-truth trajectory and drift quickly when rolled out over longer closed-loop horizons.",
        coreIdea:
          "A plug-and-play autoregressive rollout framework that jointly performs ego motion planning and language-grounded future traffic scene generation, regularized with a rollout-consistency loss to reduce compounding drift.",
        whyItMatters:
          "Bridges Module 7 (multi-agent futures), Module 8 (planning), and Module 9 (world models) inside one token interface — turning the planner itself into a lightweight scenario generator.",
        keyResult:
          "Consistently improves long-horizon closed-loop stability across driving benchmarks when attached to VLA backbones.",
        stackLinks: [
          { label: "Module 7: Prediction", href: "/posts/robotics/autonomous-stack-module-7-prediction" },
          { label: "Module 8: Planning", href: "/posts/robotics/autonomous-stack-module-8-planning" },
          { label: "Module 9: Foundation Models", href: "/posts/robotics/autonomous-stack-module-9-foundation-models" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2601.11475" },
          { label: "PDF", href: "https://arxiv.org/pdf/2601.11475" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "drivefuture",
        shortName: "DriveFuture",
        title: "DriveFuture: Future-Aware Latent World Models for Autonomous Driving",
        authors: "damonxzhou et al.",
        track: "NeurIPS 2026 · arXiv:2605.09701",
        topic: "Planning & World Models",
        problem:
          "Existing latent world models treat future latent states merely as auxiliary prediction targets, entangling current and future features and leaving the trajectory planner largely decoupled from genuine foresight.",
        coreIdea:
          "Explicitly conditions current latent state modeling and a diffusion-based trajectory planner on predicted future world states (refined during training via cross-attention against ground-truth future latents).",
        whyItMatters:
          "A textbook Module 8 & 9 milestone: foresight becomes an input to planning rather than a side head thrown away at inference time.",
        keyResult:
          "State-of-the-art results on NAVSIM (including top rankings on NAVSIM-v2 navhard and navtest splits); code released on GitHub.",
        stackLinks: [
          { label: "Module 8: Planning", href: "/posts/robotics/autonomous-stack-module-8-planning" },
          { label: "Module 9: Foundation Models", href: "/posts/robotics/autonomous-stack-module-9-foundation-models" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2605.09701" },
          { label: "PDF", href: "https://arxiv.org/pdf/2605.09701" },
          { label: "Code", href: "https://github.com/damonxzhou/DriveFuture" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "autovla-d",
        shortName: "AutoVLA-D",
        title: "AutoVLA-D: Learning a Trajectory-Geometric Condition from Reasoning for VLA Planning",
        authors: "Yuguang Yang, Zhewen Tan, Canyu Chen, et al.",
        track: "NeurIPS 2026 · arXiv:2611.12382",
        topic: "Planning & World Models",
        problem:
          "High-level language reasoning describes discrete maneuvers (yield, creep, turn), while continuous trajectory regression struggles to preserve those sharp semantic transitions.",
        coreIdea:
          "Introduces TrajCond — a discrete differential action trajectory predicted first as a geometric condition — bridging high-level language reasoning and final continuous waypoint regression in a two-stage pipeline.",
        whyItMatters:
          "Speaks directly to the interface gap between semantic reasoning and physical control in Module 8 and the VLA architecture post.",
        keyResult:
          "Improves both open-loop and closed-loop planning accuracy by decoupling maneuver geometry from fine continuous smoothing.",
        stackLinks: [
          { label: "Module 8: Planning", href: "/posts/robotics/autonomous-stack-module-8-planning" },
          { label: "VLA Models", href: "/posts/robotics/vla-models-data-architecture-evaluation" },
        ],
        links: [
          { label: "Abstract", href: "https://arxiv.org/abs/2611.12382" },
          { label: "PDF", href: "https://arxiv.org/pdf/2611.12382" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "NeurIPS virtual portal" },
        ],
      },
      {
        id: "last-vla",
        shortName: "LaST-VLA",
        title: "LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving",
        authors: "Yuechen Luo, Fang Li, Shaoqing Xu, et al.",
        track: "NeurIPS 2026 · arXiv:2603.01928",
        topic: "VLA & Safety",
        problem:
          "Explicit text Chain-of-Thought (CoT) in driving VLAs creates latency overhead and semantic-perceptual conflicts, while ungrounded latent CoT lacks 3D geometry and physical dynamics.",
        coreIdea:
          "Reasons inside a physically grounded latent spatio-temporal space using dual-feature alignment — distilling 3D geometry from foundation models (e.g., VGGT) and dynamic foresight from world models (e.g., Cosmos) — then refines trajectories with GRPO.",
        whyItMatters:
          "Shows where Module 9 is heading: keeping the reasoning power of foundation models while replacing brittle text tokens with geometrically grounded latent thought.",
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
        id: "selfcritic-vla",
        shortName: "SelfCritic-VLA",
        title: "SelfCritic-VLA: Language as Intrinsic Critic for Vision Language Action Models in Autonomous Driving",
        authors: "Fang Li, Shaoqing Xu, Yuechen Luo, Hanbing Li, Zhi-Xin Yang",
        track: "NeurIPS 2026 · Poster",
        topic: "VLA & Safety",
        problem:
          "RL for driving VLAs typically relies on sparse scalar rewards, which give poor credit assignment in rare, interactive long-tail maneuvers.",
        coreIdea:
          "Uses language as an intrinsic critic during RL training only: the model critiques its own sampled trajectories, proposes refined counterfactual candidates, filters them via grounded driving rewards, and optimizes with GRPO — keeping inference single-stage.",
        whyItMatters:
          "A smart answer to the evaluation-and-training tension in the VLA post: get dense semantic feedback during training without paying the runtime cost of a multi-stage critic on the car.",
        keyResult:
          "Strong gains over standard VLA baselines on NAVSIM and Bench2Drive (e.g., 91.7 PDMS on NAVSIM v1 and 78.29 on Bench2Drive).",
        stackLinks: [
          { label: "Module 8: Planning", href: "/posts/robotics/autonomous-stack-module-8-planning" },
          { label: "VLA Models", href: "/posts/robotics/vla-models-data-architecture-evaluation" },
        ],
        links: [
          { label: "Schedule", href: "https://neurips.cc/Conferences/2026/Schedule" },
          { label: "Slides / Video Portal", href: "https://neurips.cc/virtual/2026", note: "OpenReview & NeurIPS portal" },
        ],
      },
      {
        id: "text-action-divergence",
        shortName: "TNAS",
        title: "Say the Same, Act Differently: Diagnosing and Steering Text–Action Divergence in Reasoning VLAs",
        authors: "Zihao Feng, Qingzhao Zhang, Chunyu Xia, Bo Yu, Z. Morley Mao, Ramesh Govindan",
        track: "NeurIPS 2026 · arXiv:2611.04166",
        topic: "VLA & Safety",
        problem:
          "Safety monitors and human reviewers increasingly trust a reasoning VLA's natural-language explanation as evidence that the vehicle understands the scene and will act safely.",
        coreIdea:
          "Introduces the Text-Neutral Action-Subspace (TNAS) diagnostic, revealing that the directions most sensitive to physical actions are nearly orthogonal to text-loss gradients — allowing visual perturbations to flip actions while leaving text rationales word-for-word identical.",
        whyItMatters:
          "Crucial safety takeaway for Module 9 and the VLA evaluation post: a safe-sounding rationale never certifies a safe action. Guardrails and safety layers must audit the action channel directly.",
        keyResult:
          "In Alpamayo driving evaluations, TNAS-guided perturbations triggered new collisions in over 50% of tested obstacle scenes under completely unchanged text explanations.",
        stackLinks: [
          { label: "Module 9: Foundation Models", href: "/posts/robotics/autonomous-stack-module-9-foundation-models" },
          { label: "VLA Models", href: "/posts/robotics/vla-models-data-architecture-evaluation" },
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
