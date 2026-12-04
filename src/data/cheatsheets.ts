import type { TrackId } from "./tracks";

/**
 * Cheatsheets: two-minute intuition cards, one page per file in
 * src/pages/cheatsheets/. Each sheet names the track it supports, or null when
 * it stands alone. Track pages list their related sheets from here, and
 * scripts/check-content.mjs fails the build if a sheet file is missing from
 * this list (or listed without a file).
 */
export interface Cheatsheet {
  id: string;
  track: TrackId | null;
  title: string;
  description: string;
}

export interface CheatsheetGroup {
  name: string;
  sheets: Cheatsheet[];
}

export const CHEATSHEET_GROUPS: CheatsheetGroup[] = [
  {
    name: "Foundations",
    sheets: [
      { id: "intro-to-ml", track: "fundamentals", title: "ML Foundations", description: "Learning paradigms, generalization, overfitting, bias-variance, leakage" },
      { id: "stats-learning-theory", track: "fundamentals", title: "Probability, Stats & Learning Theory", description: "Bayes, MLE vs MAP, p-values, A/B tests, entropy, calibration" },
      { id: "data-evaluation", track: "fundamentals", title: "Data & Evaluation", description: "Scaling, imbalance, precision vs recall, ROC vs PR, drift" },
      { id: "optimization-ml", track: "fundamentals", title: "Optimization", description: "Gradient descent, backprop, Adam, learning rates, debugging training" },
    ],
  },
  {
    name: "Classical ML",
    sheets: [
      { id: "classical-supervised", track: "fundamentals", title: "Classical Supervised Learning", description: "Linear and logistic regression, k-NN, Naive Bayes, trees" },
      { id: "advanced-classical", track: "fundamentals", title: "SVMs & Bayesian Methods", description: "Margins, kernels, priors, Gaussian processes, MCMC" },
      { id: "ensemble-methods", track: "fundamentals", title: "Trees & Ensembles", description: "Random forests, boosting, XGBoost, LightGBM, CatBoost" },
      { id: "unsupervised-learning", track: "fundamentals", title: "Unsupervised Learning", description: "Clustering, PCA, t-SNE / UMAP, anomaly detection" },
      { id: "probabilistic-graphical", track: "fundamentals", title: "Probabilistic & Graphical Models", description: "Bayesian networks, EM, HMMs, Kalman filters" },
    ],
  },
  {
    name: "Deep Learning",
    sheets: [
      { id: "modern-deep-learning", track: "fundamentals", title: "Deep Learning", description: "Activations, normalization, residuals, CNNs, RNNs, embeddings" },
      { id: "computer-vision", track: "computer-vision", title: "Computer Vision", description: "CNNs, ViT, detection, segmentation, 3D, CLIP" },
      { id: "modern-topics", track: "fundamentals", title: "Learning Paradigms", description: "Self-supervised, transfer, few-shot, federated, continual learning" },
    ],
  },
  {
    name: "LLMs & Generative AI",
    sheets: [
      { id: "transformers-llms", track: "gen-ai", title: "Transformers & LLMs", description: "Attention, tokenization, scaling, decoding, KV cache, MoE" },
      { id: "post-training", track: "gen-ai", title: "Post-Training & Alignment", description: "SFT, LoRA, RLHF, DPO, GRPO, distillation, prompting" },
      { id: "retrieval-rag", track: "gen-ai", title: "Embeddings, Search & RAG", description: "Vector search, hybrid search, reranking, chunking" },
      { id: "agents", track: "agentic-ai", title: "Agents", description: "Agent loop, tools, MCP, memory, harnesses, failure modes" },
      { id: "generative-models", track: "gen-ai", title: "Generative Models", description: "VAEs, GANs, diffusion, guidance, flow matching" },
    ],
  },
  {
    name: "Acting in the World",
    sheets: [
      { id: "reinforcement-learning", track: "fundamentals", title: "Reinforcement Learning", description: "Value functions, Q-learning, policy gradients, PPO" },
      { id: "autonomous-driving", track: "robotics", title: "Autonomous Driving", description: "Sensors, localization, perception, prediction, planning" },
    ],
  },
  {
    name: "Production & Practice",
    sheets: [
      { id: "scaling-production", track: "mlops", title: "Scaling & Production ML", description: "Parallelism, quantization, serving, monitoring, MLOps" },
      { id: "interpretability-fairness", track: "fundamentals", title: "Interpretability & Fairness", description: "SHAP, counterfactuals, fairness definitions" },
      { id: "project-research-skills", track: null, title: "Project & Research Skills", description: "Framing, baselines, ablations, error analysis" },
    ],
  },
];

export const CHEATSHEETS = CHEATSHEET_GROUPS.flatMap(g => g.sheets);

export const getCheatsheetsForTrack = (track: TrackId) =>
  CHEATSHEETS.filter(c => c.track === track);
