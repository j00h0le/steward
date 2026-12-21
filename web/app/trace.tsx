import { money, type Step } from "@/lib/api";

const LABEL: Record<string, string> = {
  authenticate: "Authenticate",
  classify: "Classify",
  plan: "Plan",
  guard: "Policy guard",
  confirm: "Confirmation",
  approve: "Operator",
  execute: "Execute",
  respond: "Respond",
};

function describe(s: Step): { text: string; tone: "ok" | "warn" | "bad" | "info" } {
  switch (s.step) {
    case "authenticate":
      return { text: `Verified customer ${s.user_id}`, tone: "ok" };
    case "classify":
      return { text: `Intent: ${(s.intents as string[]).join(", ") || "none"}`, tone: "info" };
    case "plan": {
      const calls = s.tool_calls as { tool: string; args: Record<string, unknown> }[] | undefined;
      if (!calls) return { text: "Writes a reply", tone: "info" };
      return { text: calls.map((c) => `${c.tool}(${JSON.stringify(c.args)})`).join(", "), tone: "info" };
    }
    case "guard":
      if (s.kind === "block") return { text: `Blocked by ${s.rule}: ${s.reason}`, tone: "bad" };
      if (s.kind === "needs_approval") return { text: `Needs approval: ${s.reason}`, tone: "warn" };
      return {
        text: `Allowed ${s.tool}${s.refund ? ` (refund ${money(s.refund as number)})` : ""}`,
        tone: "ok",
      };
    case "confirm":
      return {
        text: `${s.confirmed ? "Customer said yes" : "Not confirmed"}: ${s.reason}`,
        tone: s.confirmed ? "ok" : "bad",
      };
    case "approve":
      return {
        text: s.approved ? "Approved" : `Denied${s.note ? `: ${s.note}` : ""}`,
        tone: s.approved ? "ok" : "bad",
      };
    case "execute":
      return { text: `${s.tool} ${s.error ? "failed" : "ran"}`, tone: s.error ? "bad" : "ok" };
    case "respond":
      return s.rewritten
        ? { text: `Reply rewritten to state the refund total ${money(s.refund_total as number)}`, tone: "warn" }
        : { text: "Reply sent", tone: "info" };
    default:
      return { text: JSON.stringify(s), tone: "info" };
  }
}

export function Trace({ steps }: { steps: Step[] }) {
  if (!steps.length) return <p className="muted">Each step of the agent shows up here as it runs.</p>;
  return (
    <ol className="trace">
      {steps.map((s, i) => {
        const { text, tone } = describe(s);
        return (
          <li key={i} className={`tone-${tone}`}>
            <span className="node">{LABEL[s.step] ?? s.step}</span>
            <span>{text}</span>
          </li>
        );
      })}
    </ol>
  );
}
