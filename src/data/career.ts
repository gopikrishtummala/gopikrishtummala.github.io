/**
 * Career timeline, newest first. Rendered on the homepage (src/pages/index.astro).
 * `icon` names a logo in public/icons/organizations (see OrgIcon.astro).
 */
export type OrgName =
  | "latitude" | "adobe" | "microsoft" | "qualcomm" | "osu"
  | "iit-madras" | "zoox" | "standard-chartered" | "tata-elxsi";

export interface CareerEntry {
  title: string;
  subtitle: string;
  meta: string;
  icon: OrgName;
  description: string;
}

export const CAREER: CareerEntry[] = [
  {
    title: "Staff Machine Learning Engineer",
    subtitle: "Latitude AI · Autonomous Driving",
    meta: "2026 — Present",
    icon: "latitude",
    description:
      "Responsible for the training ecosystem powering Ford's vision and behavioral prediction models for autonomous driving.",
  },
  {
    title: "Staff Machine Learning Engineer",
    subtitle: "Adobe · Creative Cloud & Firefly",
    meta: "2024 — 2026",
    icon: "adobe",
    description:
      "Led large-scale data pipelines, training infrastructure, and responsible generative AI initiatives that power Firefly and Creative Cloud surfaces.",
  },
  {
    title: "Software Engineer, Prediction",
    subtitle: "Zoox · Autonomous Vehicle Systems",
    meta: "2022 — 2024",
    icon: "zoox",
    description:
      "Shipped multi-agent prediction models for L3/L4/L5 autonomous vehicle fleets and co-designed the training framework and dataloaders that kept the stack fed with fresh data.",
  },
  {
    title: "Senior Systems Engineer",
    subtitle: "Qualcomm Research",
    meta: "2018 — 2022",
    icon: "qualcomm",
    description:
      "Led prediction for Qualcomm's L3 highway autonomous driving stack—owning forecasting models, simulation harnesses, and post-drive analytics. Earlier built integration and test automation for the stack.",
  },
  {
    title: "Graduated from The Ohio State University",
    subtitle: "Ph.D. Computer Science & Engineering",
    meta: "2018",
    icon: "osu",
    description:
      "Dissertation on collaborative perception and behavior prediction for intelligent transportation systems.",
  },
  {
    title: "Research Intern",
    subtitle: "Microsoft Research",
    meta: "2016",
    icon: "microsoft",
    description:
      "Designed AutoCalib—large-scale traffic camera calibration with <10% speed error—in Microsoft's video analytics platform.",
  },
  {
    title: "Graduate Research Assistant",
    subtitle: "The Ohio State University",
    meta: "2013 — 2018",
    icon: "osu",
    description:
      "Built SmartDashCam, Soft-Swipe, RoadView, and RoadMap; taught introductory programming; collaborated with Honda on live calibration and lane-level localization.",
  },
  {
    title: "Software Analyst",
    subtitle: "Standard Chartered Bank",
    meta: "2012 — 2013",
    icon: "standard-chartered",
    description:
      "Developed reporting systems and automation scripts for global private banking infrastructure.",
  },
  {
    title: "Project Intern",
    subtitle: "Tata Elxsi",
    meta: "2011",
    icon: "tata-elxsi",
    description:
      "Optimized LTE PDCCH blind decoding algorithms and explored DSP-based radio prototyping.",
  },
  {
    title: "B.Tech Electrical Engineering & Minor in Mathematics",
    subtitle: "Indian Institute of Technology Madras",
    meta: "2008 — 2012",
    icon: "iit-madras",
    description:
      "Graduated with honors; led hostel council committees.",
  },
];
