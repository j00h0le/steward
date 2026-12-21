import type { Step } from "@/lib/api";
import { cn } from "@/lib/utils";

/** A step plus when the browser received it. */
export type LoggedStep = Step & { at: number };
type Tone = "pass" | "hold" | "stop";
type Entry = { text: string; result?: string; tone?: Tone };

const TONES: Record<Tone, string> = { pass: "text-pass", hold: "text-hold", stop: "text-stop" };

const pairs = (values: Record<string, unknown>) =>
  Object.entries(values)
    .filter(([, value]) => value !== null && value !== undefined && value !== "")
    .map(([key, value]) => `${key}=${JSON.stringify(value)}`);

/** What the graph reported for one step, in its own names. */
function entries(s: Step): Entry[] {
  switch (s.step) {
    case "authenticate":
      return [{ text: pairs({ user_id: s.user_id }).join(" "), result: "ok", tone: "pass" }];
    case "classify":
      return [{ text: pairs({ intents: s.intents }).join(" ") }];
    case "plan": {
      const calls = (s.tool_calls as { tool: string; args: Record<string, unknown> }[]) ?? [];
      if (!calls.length) return [{ text: "no tool call, reply to customer" }];
      return calls.map((c) => ({ text: `${c.tool}(${pairs(c.args).join(", ")})` }));
    }
    case "guard": {
      const [result, tone] = (
        { allow: ["allow", "pass"], needs_approval: ["needs approval", "hold"], block: ["block", "stop"] } as const
      )[s.kind as "allow" | "needs_approval" | "block"];
      return [{ text: [s.tool, ...pairs({ rule: s.rule, refund: s.refund })].join(" "), result, tone }];
    }
    case "confirm":
      return [{ text: String(s.tool), result: s.confirmed ? "yes" : "no", tone: s.confirmed ? "pass" : "stop" }];
    case "approve":
      return [
        {
          text: ["operator", ...pairs({ note: s.note })].join(" "),
          result: s.approved ? "approved" : "denied",
          tone: s.approved ? "pass" : "stop",
        },
      ];
    case "execute":
      return [{ text: String(s.tool), result: s.error ? "error" : "ok", tone: s.error ? "stop" : "pass" }];
    case "respond":
      return [{ text: pairs({ refund_total: s.refund_total, rewritten: s.rewritten }).join(" ") || "reply sent" }];
    default:
      return [{ text: "" }];
  }
}

const clock = (at: number) => new Date(at).toLocaleTimeString("en-GB");

/** Every graph step and tool call, as a log. */
export function AgentLog({ steps }: { steps: LoggedStep[] }) {
  return (
    <ol className="mt-3 border bg-muted px-3 py-2 font-mono text-xs leading-5">
      {steps.flatMap((s, i) =>
        entries(s).map((entry, j) => (
          <li key={`${i}-${j}`} className="grid grid-cols-[auto_1fr_auto] gap-x-3 py-1">
            <time className="text-muted-foreground">{clock(s.at)}</time>
            <span className="font-semibold">{s.step}</span>
            <span className={cn("font-semibold", entry.tone && TONES[entry.tone])}>{entry.result}</span>
            <span className="col-span-2 col-start-2 min-w-0 text-muted-foreground [overflow-wrap:anywhere]">
              {entry.text}
            </span>
          </li>
        )),
      )}
    </ol>
  );
}
