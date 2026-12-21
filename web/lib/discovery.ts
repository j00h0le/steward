export type Coverage = "handled" | "handoff" | "not_covered";
export type Cluster = {
  id: number;
  name_en: string;
  name_ko: string;
  size: number;
  share: number;
  coverage: Coverage;
  why: string;
  top_intent: string;
  purity: number;
  examples: { ko: string; en: string }[];
};
export type Discovery = {
  source: string;
  messages: number;
  embedding_model: string;
  clusters_found: number;
  true_intents: number;
  adjusted_rand_index: { ko: number; en: number };
  normalized_mutual_info_ko: number;
  coverage_share: Partial<Record<Coverage, number>>;
  clusters: Cluster[];
  points: { x: number; y: number; c: number }[];
};

export const COVERAGE_LABELS: Record<Coverage, string> = {
  handled: "Agent handles it",
  handoff: "Agent hands it to a person",
  not_covered: "Not covered yet",
};

// Categorical slots 1-3 of the validated default palette: the only three that pass
// all-pairs separation, which a scatter needs. Slots 2 and 3 are under 3:1 on white,
// so the legend, the share bars' labels and the table carry the same information.
export const COVERAGE_COLORS: Record<Coverage, string> = {
  handled: "#257de0",
  handoff: "#f47230",
  not_covered: "#00b894",
};
