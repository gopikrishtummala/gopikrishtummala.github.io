/**
 * Resources: the people, labs, blogs and projects worth following, rendered at
 * /resources.
 *
 * Rules for this file, so the page stays useful rather than becoming a link dump:
 *
 *   - Every entry answers "what will I learn from this?", not "who is this?".
 *   - Primary sources (people who publish their own work, labs, repositories)
 *     come before curated ones (newsletters, podcasts).
 *   - Every URL was opened and returned a page on LAST_VERIFIED. Re-check before
 *     changing that date; links rot, accounts go quiet and companies get absorbed.
 *   - If an entry can't be verified, leave it out rather than guessing.
 */

/** The date every link here last returned a live page. */
export const LAST_VERIFIED = "December 2026";

export interface Person {
  name: string;
  /** X handle without the @. Verified to resolve, not merely plausible. */
  x?: string;
  /** Personal site or blog, when they publish long-form work. */
  site?: string;
  siteLabel?: string;
  /** What you learn by following them. */
  why: string;
}

export interface PersonGroup {
  name: string;
  blurb: string;
  people: Person[];
}

export const PEOPLE: PersonGroup[] = [
  {
    name: "Systems and AI engineering",
    blurb: "People who build and operate the things, and write about what broke.",
    people: [
      { name: "Andrej Karpathy", x: "karpathy", why: "Model internals explained from first principles, usually by building the thing from scratch." },
      { name: "Simon Willison", x: "simonw", site: "https://simonwillison.net/", siteLabel: "Blog", why: "Runs the experiment the same week a model ships, and is unusually clear about prompt injection and agent security." },
      { name: "Chip Huyen", x: "chipro", site: "https://huyenchip.com/", siteLabel: "Blog", why: "Production ML as an engineering discipline: system design, evaluation, what fails after deployment." },
      { name: "Sebastian Raschka", x: "rasbt", site: "https://magazine.sebastianraschka.com/", siteLabel: "Ahead of AI", why: "Architecture and training explained by implementing them, with the details most summaries skip." },
      { name: "Eugene Yan", x: "eugeneyan", site: "https://eugeneyan.com/", siteLabel: "Blog", why: "Applied ML and recommender systems, written from inside real production constraints." },
      { name: "Hamel Husain", x: "HamelHusain", site: "https://hamel.dev/", siteLabel: "Blog", why: "Evaluation done properly: looking at your data, building task-specific evals instead of trusting vibes." },
      { name: "Tri Dao", x: "tri_dao", why: "FlashAttention and the kernel-level work behind efficient attention and long context." },
      { name: "Tim Dettmers", x: "Tim_Dettmers", why: "Quantization and memory-efficient training; why a model does or doesn't fit on your GPU." },
      { name: "Shreya Shankar", x: "sh_reya", why: "Data-centric ML and the messy operational reality of evaluating LLM pipelines." },
      { name: "Jay Alammar", site: "https://jalammar.github.io/", siteLabel: "Blog", why: "The visual explanations of transformers and embeddings that most people learned attention from." },
    ],
  },
  {
    name: "Agents and coding agents",
    blurb: "The area moving fastest, where primary sources matter most.",
    people: [
      { name: "swyx", x: "swyx", site: "https://www.latent.space/", siteLabel: "Latent Space", why: "AI engineering as a discipline, and consistently early on where agent tooling is heading." },
      { name: "Harrison Chase", x: "hwchase17", why: "Agent architecture and orchestration arguments, from building LangChain and LangGraph." },
      { name: "Jerry Liu", x: "jerryjliu0", why: "Retrieval and document agents; where RAG stops working and what replaces it." },
      { name: "Shunyu Yao", x: "ShunyuYao14", why: "ReAct and the research line underneath how agents reason and use tools." },
      { name: "Jason Wei", x: "_jasonwei", why: "Chain-of-thought and reasoning models, from someone who worked on them." },
      { name: "Boris Cherny", x: "bcherny", why: "Claude Code's design decisions, from the person who built much of it." },
      { name: "Alex Albert", x: "alexalbert__", why: "Model capabilities and developer-facing changes at Anthropic as they land." },
      { name: "Addy Osmani", x: "addyosmani", why: "AI-assisted development viewed as a software engineering practice, not a demo." },
    ],
  },
  {
    name: "Research and model architecture",
    blurb: "Researchers who explain their own work, and argue about where the field is wrong.",
    people: [
      { name: "Lilian Weng", x: "lilianweng", site: "https://lilianweng.github.io/", siteLabel: "Lil'Log", why: "The deepest free explainers on agents, diffusion and RL. Often better than the papers they survey." },
      { name: "Nathan Lambert", x: "natolambert", site: "https://www.interconnects.ai/", siteLabel: "Interconnects", why: "Post-training, RLHF and open-weight models, with the politics of the field made legible." },
      { name: "François Chollet", x: "fchollet", why: "Generalization and what current benchmarks fail to measure; the ARC line of argument." },
      { name: "Yann LeCun", x: "ylecun", why: "World models and self-supervised learning, and a sustained argument against LLM maximalism." },
      { name: "Noam Brown", x: "polynoamial", why: "Test-time search and reasoning, from poker and Diplomacy through to reasoning models." },
      { name: "Kaiming He", x: "kaiminghe", why: "ResNets, masked autoencoders, and representation learning that keeps staying relevant." },
      { name: "Fei-Fei Li", x: "drfeifei", why: "Computer vision and spatial intelligence, with a long view of where the field has been." },
      { name: "Jeremy Howard", x: "jeremyphoward", why: "Practical deep learning teaching, and sharp takes on the open-model ecosystem." },
    ],
  },
  {
    name: "Robotics and physical AI",
    blurb: "Where models meet actuators and the error budget gets real.",
    people: [
      { name: "Chelsea Finn", x: "ChelseaFinn", why: "Robot learning and generalization; meta-learning and robot foundation models." },
      { name: "Sergey Levine", x: "svlevine", why: "Deep RL and robot learning, with a steady stream of results and honest negative ones." },
      { name: "Jim Fan", x: "DrJimFan", why: "Embodied agents, simulation and world models, explained for a general engineering audience." },
      { name: "David Ha", x: "hardmaru", why: "World models and generative systems, plus a good filter on what's actually novel." },
    ],
  },
];

export interface Org {
  name: string;
  why: string;
  links: { label: string; url: string }[];
}

export interface OrgGroup {
  name: string;
  blurb: string;
  orgs: Org[];
}

export const ORGS: OrgGroup[] = [
  {
    name: "Frontier labs",
    blurb: "The ones training the models you build on. Their research pages are the primary source.",
    orgs: [
      {
        name: "Anthropic",
        why: "The engineering archive is the single best public source on agent harnesses, context management and evaluation.",
        links: [
          { label: "Engineering", url: "https://www.anthropic.com/engineering" },
          { label: "Research", url: "https://www.anthropic.com/research" },
        ],
      },
      {
        name: "OpenAI",
        why: "Reasoning models, Codex and the agent tooling around them.",
        links: [
          { label: "Research", url: "https://openai.com/research/" },
          { label: "Developer blog", url: "https://developers.openai.com/blog/" },
        ],
      },
      {
        name: "Google DeepMind",
        why: "Gemini, AlphaFold, robotics and world models, with papers attached.",
        links: [{ label: "Blog", url: "https://deepmind.google/blog/" }],
      },
      {
        name: "Microsoft Research",
        why: "Systems and infrastructure research that often predates the industry noticing.",
        links: [{ label: "Research", url: "https://www.microsoft.com/en-us/research/" }],
      },
      {
        name: "Meta AI (FAIR)",
        why: "Open models and vision research. The code is the most reliable entry point.",
        links: [{ label: "GitHub", url: "https://github.com/facebookresearch" }],
      },
    ],
  },
  {
    name: "Infrastructure and serving",
    blurb: "Where the cost per token actually gets decided.",
    orgs: [
      { name: "NVIDIA", why: "GPU architecture, CUDA and inference optimization, straight from the people shipping the hardware.", links: [{ label: "Developer blog", url: "https://developer.nvidia.com/blog/" }, { label: "Isaac (robotics)", url: "https://developer.nvidia.com/isaac" }] },
      { name: "Hugging Face", why: "Open models, training recipes and the libraries most of the ecosystem is built on.", links: [{ label: "Blog", url: "https://huggingface.co/blog" }, { label: "Papers", url: "https://huggingface.co/papers" }] },
      { name: "PyTorch", why: "Framework internals and compiler work, explained by the maintainers.", links: [{ label: "Blog", url: "https://pytorch.org/blog/" }] },
      { name: "Anyscale", why: "Ray and distributed training and serving patterns.", links: [{ label: "Blog", url: "https://www.anyscale.com/blog" }] },
      { name: "Modal", why: "Serverless GPU execution, with unusually candid engineering write-ups.", links: [{ label: "Blog", url: "https://modal.com/blog" }] },
      { name: "Baseten", why: "Model serving in production: latency, autoscaling, cold starts.", links: [{ label: "Blog", url: "https://www.baseten.co/blog/" }] },
      { name: "Together AI", why: "Open-model inference and training at scale.", links: [{ label: "Blog", url: "https://www.together.ai/blog" }] },
      { name: "Databricks", why: "Data engineering and ML platform work, and the lakehouse side of ML.", links: [{ label: "Blog", url: "https://www.databricks.com/blog" }] },
      { name: "Cloudflare", why: "Edge compute and the networking layer agents increasingly run on.", links: [{ label: "Blog", url: "https://blog.cloudflare.com/" }] },
    ],
  },
  {
    name: "Agent tooling",
    blurb: "Read the specs and the changelogs; this layer moves monthly.",
    orgs: [
      { name: "Model Context Protocol", why: "The standard for connecting agents to tools and data. Read the spec, not the summaries.", links: [{ label: "Specification", url: "https://modelcontextprotocol.io/" }] },
      { name: "GitHub", why: "Copilot's agent workflows, and how a very large codebase adopts them.", links: [{ label: "Blog", url: "https://github.blog/" }] },
      { name: "LangChain", why: "LangGraph and the orchestration arguments around stateful agents.", links: [{ label: "Blog", url: "https://blog.langchain.com/" }] },
      { name: "LlamaIndex", why: "Retrieval and document agents.", links: [{ label: "Blog", url: "https://www.llamaindex.ai/blog" }] },
      { name: "Cursor", why: "AI-native editing workflows and the engineering behind them.", links: [{ label: "Blog", url: "https://cursor.com/blog" }] },
      { name: "Cognition", why: "Autonomous software engineering, and honest write-ups of where it falls over.", links: [{ label: "Blog", url: "https://cognition.ai/blog" }] },
      { name: "Vercel", why: "The AI SDK and application-layer patterns.", links: [{ label: "Blog", url: "https://vercel.com/blog" }] },
    ],
  },
  {
    name: "Robotics and autonomy",
    blurb: "Systems that have to be right in the physical world.",
    orgs: [
      { name: "Waymo", why: "Autonomous driving operated at scale, with safety methodology published.", links: [{ label: "Blog", url: "https://waymo.com/blog/" }] },
      { name: "Figure", why: "Humanoid robotics and the integration problems that come with it.", links: [{ label: "News", url: "https://www.figure.ai/news" }] },
      { name: "Skild AI", why: "General-purpose robot foundation models.", links: [{ label: "Site", url: "https://www.skild.ai/" }] },
      { name: "Toyota Research Institute", why: "Robot learning and autonomy research, published openly.", links: [{ label: "Research", url: "https://www.tri.global/" }] },
      { name: "Berkeley AI Research", why: "Robotics and RL research explained at blog length.", links: [{ label: "BAIR Blog", url: "https://bair.berkeley.edu/blog/" }] },
    ],
  },
];

export interface Resource {
  name: string;
  url: string;
  by?: string;
  why: string;
}

export const PUBLICATIONS: Resource[] = [
  { name: "The Gradient", url: "https://thegradient.pub/", why: "Long-form essays on research directions, with more scepticism than most outlets." },
  { name: "Distill", url: "https://distill.pub/", why: "Archived, not dead. The interactive explanations of neural networks remain unmatched." },
  { name: "SemiAnalysis", url: "https://semianalysis.com/", why: "Compute, chips and the economics underneath every model release." },
  { name: "The Batch", url: "https://www.deeplearning.ai/the-batch/", by: "DeepLearning.AI", why: "A weekly research and industry roundup that stays readable." },
];

export const PODCASTS: Resource[] = [
  { name: "Latent Space", url: "https://www.latent.space/", by: "swyx and Alessio Fanelli", why: "AI engineering, agents and inference, with the people actually building the tools." },
  { name: "Dwarkesh Podcast", url: "https://www.dwarkesh.com/", by: "Dwarkesh Patel", why: "Long-form interviews that show how frontier researchers reason, not just what they conclude." },
  { name: "The TWIML AI Podcast", url: "https://twimlai.com/", by: "Sam Charrington", why: "Research and production ML interviews, consistently technical." },
  { name: "Practical AI", url: "https://changelog.com/practicalai", by: "Changelog", why: "Applied AI and deployment from a practitioner's angle." },
  { name: "The Cognitive Revolution", url: "https://www.cognitiverevolution.ai/", by: "Nathan Labenz", why: "Frontier capabilities and what they mean for products." },
  { name: "No Priors", url: "https://www.nopriors.com/", by: "Sarah Guo and Elad Gil", why: "Founders and researchers, with the company-building perspective." },
];

export const NEWSLETTERS: Resource[] = [
  { name: "Ahead of AI", url: "https://magazine.sebastianraschka.com/", by: "Sebastian Raschka", why: "Architecture and training, explained at implementation depth." },
  { name: "Interconnects", url: "https://www.interconnects.ai/", by: "Nathan Lambert", why: "Post-training, RL and open models." },
  { name: "Import AI", url: "https://importai.substack.com/", by: "Jack Clark", why: "Research and policy, by someone with a view of both." },
  { name: "Latent Space", url: "https://www.latent.space/", by: "swyx and team", why: "The AI engineering companion to the podcast." },
  { name: "The Sequence", url: "https://thesequence.substack.com/", why: "Research and applied AI summaries, useful for breadth." },
];

export const REPOS: Resource[] = [
  { name: "vLLM", url: "https://github.com/vllm-project/vllm", why: "Read the scheduler and paged attention to understand how serving really works." },
  { name: "SGLang", url: "https://github.com/sgl-project/sglang", why: "Structured generation and an instructive contrast with vLLM's design." },
  { name: "Triton", url: "https://github.com/triton-lang/triton", why: "Writing GPU kernels without writing CUDA." },
  { name: "PyTorch", url: "https://github.com/pytorch/pytorch", why: "Autograd, dispatch and the compiler stack, in the source." },
  { name: "Transformers", url: "https://github.com/huggingface/transformers", why: "Reference implementations of nearly every architecture, side by side." },
  { name: "Diffusers", url: "https://github.com/huggingface/diffusers", why: "Schedulers and pipelines for diffusion models, readable end to end." },
  { name: "Ray", url: "https://github.com/ray-project/ray", why: "Distributed execution primitives underneath a lot of ML infrastructure." },
  { name: "LangGraph", url: "https://github.com/langchain-ai/langgraph", why: "Stateful agent orchestration, when a conversation loop isn't enough." },
  { name: "MLX", url: "https://github.com/ml-explore/mlx", why: "A clean, readable array framework; good for learning how one is built." },
  { name: "LeRobot", url: "https://github.com/huggingface/lerobot", why: "Robot learning with real datasets and policies you can run." },
];

export const COMMUNITIES: Resource[] = [
  { name: "Hugging Face Papers", url: "https://huggingface.co/papers", why: "Daily papers with discussion, and where Papers with Code now redirects." },
  { name: "arXiv", url: "https://arxiv.org/", why: "The primary source. Read the paper before the thread about the paper." },
  { name: "AI Engineer", url: "https://www.ai.engineer/", why: "Talks and events for the engineering side of the field." },
  { name: "MLOps Community", url: "https://mlops.community/", why: "Production ML discussion among people operating it." },
];
