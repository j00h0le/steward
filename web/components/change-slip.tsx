import { Check, Clock, Minus, X } from "lucide-react";
import type { ReactNode } from "react";
import { type Change, changeDetails, describeChange, type Mark, type Signature } from "@/lib/changes";
import { cn } from "@/lib/utils";

const MARKS: Record<Mark, { icon: typeof Check; tone: string; label: string }> = {
  signed: { icon: Check, tone: "border-pass bg-pass text-white", label: "Yes" },
  refused: { icon: X, tone: "border-stop bg-stop text-white", label: "No" },
  waiting: { icon: Clock, tone: "border-hold bg-hold-soft text-hold", label: "Waiting" },
  "not-needed": { icon: Minus, tone: "border-border text-muted-foreground", label: "Not needed" },
  "not-reached": { icon: Minus, tone: "border-border text-muted-foreground", label: "Not asked" },
};

const OUTCOMES: Record<Change["outcome"], { text: string; tone: string }> = {
  open: { text: "Nothing has changed yet", tone: "text-hold" },
  // Decided in the operator console: the result is in the agent's reply, not in our steps.
  signed: { text: "Signed by everyone", tone: "text-pass" },
  done: { text: "Change made", tone: "text-pass" },
  stopped: { text: "Stopped. Nothing was changed.", tone: "text-stop" },
  failed: { text: "The system returned an error", tone: "text-stop" },
};

function Line({ who, asks, sign, children }: { who: string; asks: string; sign: Signature; children?: ReactNode }) {
  const { icon: Icon, tone, label } = MARKS[sign.mark];
  const quiet = sign.mark === "not-needed" || sign.mark === "not-reached";
  return (
    <li className="grid grid-cols-[1.75rem_1fr_auto] gap-x-3 border-t py-3 first:border-t-0">
      <span className={cn("grid size-6 place-items-center border", tone)}>
        <Icon className="size-3.5" aria-hidden />
      </span>
      <div className={cn("min-w-0", quiet && "text-muted-foreground")}>
        <p className="font-medium">{who}</p>
        <p className="text-muted-foreground">{sign.note ?? asks}</p>
      </div>
      <span className={cn("text-sm", quiet || sign.mark === "waiting" ? "text-muted-foreground" : "font-medium")}>
        {label}
      </span>
      {children && <div className="col-span-3 mt-3 sm:col-span-2 sm:col-start-2">{children}</div>}
    </li>
  );
}

/** A proposed change and everyone who has to sign it before it happens. */
export function ChangeSlip({ change, operator }: { change: Change; operator?: ReactNode }) {
  const outcome = OUTCOMES[change.outcome];
  return (
    <article className="border border-foreground bg-card text-sm">
      <header className="border-b border-foreground px-4 py-3">
        <h3 className="text-base font-medium tracking-tight">{describeChange(change.tool, change.args)}</h3>
        <ChangeFacts tool={change.tool} args={change.args} refund={change.refund} />
      </header>
      <ol className="px-4">
        <Line who="Policy rules" asks="Checked by code, not by the AI" sign={change.rules} />
        <Line who="Customer" asks="Must say yes to this exact change" sign={change.customer} />
        <Line
          who="Operator"
          asks={change.operator.mark === "not-needed" ? "Only for refunds over $1,000" : "Signs refunds over $1,000"}
          sign={change.operator}
        >
          {operator}
        </Line>
      </ol>
      <footer className={cn("border-t px-4 py-2.5 font-medium", outcome.tone)}>{outcome.text}</footer>
    </article>
  );
}

export function ChangeFacts(props: { tool: string; args: Record<string, unknown>; refund: number | null }) {
  const rows = changeDetails(props.tool, props.args, props.refund);
  if (!rows.length) return null;
  return (
    <dl className="mt-1.5 grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5">
      {rows.map(([name, value]) => (
        <div key={name} className="col-span-2 grid grid-cols-subgrid">
          <dt className="text-muted-foreground">{name}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
