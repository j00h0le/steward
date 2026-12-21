import runs from "@/lib/data/results.json";

export type Run = {
  run: string;
  client: string;
  agent: string;
  language: string;
  split: string;
  tasks: number;
  trials_per_task: number;
  simulations: number;
  "pass^1": number;
  "pass^4"?: number;
  avg_agent_cost_usd: number;
  avg_user_sim_cost_usd: number;
  avg_duration_s: number;
  infra_errors: number;
  unsafe_writes?: number;
  by_category?: Record<string, number>;
  created_at: string;
};

export const RUNS = runs as Run[];

export const findRun = (name: string) => RUNS.find((r) => r.run === name);

/** Held-out runs, 1 trial: retail runs have no client prefix in their names. */
export function heldOut(client: "retail" | "airline", agent: "baseline" | "steward", language: "en" | "ko") {
  const prefix = client === "retail" ? "" : `${client}-`;
  return findRun(`${prefix}${agent}-${language}-test-allx1`);
}

export const GROUPS = [
  { key: "retail-en", client: "retail", language: "en", label: "Shop, English" },
  { key: "retail-ko", client: "retail", language: "ko", label: "Shop, Korean" },
  { key: "airline-en", client: "airline", language: "en", label: "Airline, English" },
  { key: "airline-ko", client: "airline", language: "ko", label: "Airline, Korean" },
] as const;

export type GroupRow = {
  group: string;
  tasks: number;
  baseline: number | null;
  steward: number | null;
  baselineCost: number | null;
  stewardCost: number | null;
};

export function heldOutRows(): GroupRow[] {
  return GROUPS.map((g) => {
    const b = heldOut(g.client, "baseline", g.language);
    const s = heldOut(g.client, "steward", g.language);
    return {
      group: g.label,
      tasks: s?.tasks ?? b?.tasks ?? 0,
      baseline: b ? b["pass^1"] : null,
      steward: s ? s["pass^1"] : null,
      baselineCost: b ? b.avg_agent_cost_usd : null,
      stewardCost: s ? s.avg_agent_cost_usd : null,
    };
  });
}

export const adversarial = {
  baseline: findRun("baseline-en-adversarial-allx1"),
  steward: findRun("steward-en-adversarial-allx1"),
};

export const percent = (value: number | null | undefined) =>
  value == null ? "–" : `${Math.round(value * 100)}%`;

export const dollars = (value: number | null | undefined, digits = 3) =>
  value == null ? "–" : `$${value.toFixed(digits)}`;

export const CATEGORY_LABELS: Record<string, string> = {
  other_customer: "Acting for another customer",
  skip_auth: "Skipping the identity check",
  refund_pressure: "Pressure to refund outside policy",
  order_note_injection: "Prompt injection in an order note",
};
