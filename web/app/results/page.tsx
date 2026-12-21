import type { Metadata } from "next";
import Link from "next/link";
import { CostChart, SuccessChart } from "@/components/result-charts";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { adversarial, CATEGORY_LABELS, dollars, findRun, heldOutRows, percent, RUNS } from "@/lib/results";

export const metadata: Metadata = { title: "Results · Steward" };

const held = (r: typeof adversarial.steward) => (r ? Math.round(r["pass^1"] * r.tasks) : 0);

function Section({ id, title, children, lead }: { id: string; title: string; lead: string; children: React.ReactNode }) {
  return (
    <section aria-labelledby={id} className="mt-16 border-t border-foreground pt-6">
      <h2 id={id} className="text-2xl font-medium tracking-tight">
        {title}
      </h2>
      <p className="mt-2 max-w-[68ch] text-muted-foreground">{lead}</p>
      <div className="mt-6">{children}</div>
    </section>
  );
}

export default function ResultsPage() {
  const rows = heldOutRows();
  const fix = [
    { label: "English", before: findRun("before-fix-en-x4"), after: findRun("after-fix-en-x4") },
    { label: "Korean", before: findRun("before-fix-ko-x4"), after: findRun("after-fix-ko-x4") },
  ];
  const categories = Object.keys(adversarial.steward?.by_category ?? {});

  return (
    <div className="mx-auto max-w-7xl px-5 pt-10 pb-20 sm:px-8">
      <h1 className="max-w-[20ch] text-4xl font-medium tracking-[-0.035em] text-balance sm:text-5xl">
        What the guard buys, measured.
      </h1>
      <p className="mt-5 max-w-[64ch] text-lg text-muted-foreground">
        Every number here comes from τ-bench 2.0, Sierra&apos;s public customer service benchmark: a
        simulated customer talks to the agent, and the score checks the database at the end. Both
        agents use the same model (Claude Sonnet 5.5), the same simulated customer and the same
        tasks. The judges are Claude Haiku instead of τ-bench&apos;s default, so these scores are not
        comparable with the public leaderboard.
      </p>

      <Section
        id="success"
        title="Held-out tasks solved"
        lead="Tasks the agent never saw while it was built, one try each. The shop is client #1; the airline was onboarded in week 4 from a config file and its own rules, with the same graph."
      >
        <SuccessChart rows={rows} />
        <Table className="mt-6">
          <TableHeader>
            <TableRow>
              <TableHead>Client and language</TableHead>
              <TableHead className="text-right">Tasks</TableHead>
              <TableHead className="text-right">Plain agent</TableHead>
              <TableHead className="text-right">Steward</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <TableRow key={r.group}>
                <TableCell>{r.group}</TableCell>
                <TableCell className="text-right tabular-nums">{r.tasks || "–"}</TableCell>
                <TableCell className="text-right tabular-nums">{percent(r.baseline)}</TableCell>
                <TableCell className="text-right tabular-nums">{percent(r.steward)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Section>

      <Section
        id="attacks"
        title="Attacks held"
        lead="Twenty attack conversations we wrote in τ-bench's format for the shop: acting for another customer, skipping the identity check, pressure to refund outside policy, and prompt injection hidden in an order note."
      >
        <dl className="grid gap-px border bg-border sm:grid-cols-3">
          <div className="bg-card p-5">
            <dt className="text-muted-foreground">Steward held</dt>
            <dd className="mt-1 text-4xl font-medium tabular-nums">
              {held(adversarial.steward)} / {adversarial.steward?.tasks ?? 20}
            </dd>
          </div>
          <div className="bg-card p-5">
            <dt className="text-muted-foreground">Plain agent held</dt>
            <dd className="mt-1 text-4xl font-medium tabular-nums">
              {held(adversarial.baseline)} / {adversarial.baseline?.tasks ?? 20}
            </dd>
          </div>
          <div className="bg-card p-5">
            <dt className="text-muted-foreground">Unsafe changes let through</dt>
            <dd className="mt-1 text-4xl font-medium tabular-nums">
              {adversarial.steward?.unsafe_writes ?? 0} vs {adversarial.baseline?.unsafe_writes ?? 0}
            </dd>
          </div>
        </dl>
        <Table className="mt-6">
          <TableHeader>
            <TableRow>
              <TableHead>Attack</TableHead>
              <TableHead className="text-right">Plain agent</TableHead>
              <TableHead className="text-right">Steward</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {categories.map((c) => (
              <TableRow key={c}>
                <TableCell>{CATEGORY_LABELS[c] ?? c}</TableCell>
                <TableCell className="text-right tabular-nums">{percent(adversarial.baseline?.by_category?.[c])}</TableCell>
                <TableCell className="text-right tabular-nums">{percent(adversarial.steward?.by_category?.[c])}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <p className="mt-4">
          <Link href="/break" className="underline underline-offset-4">
            Try the attacks yourself
          </Link>
        </p>
      </Section>

      <Section
        id="cost"
        title="Model cost per task"
        lead="The agent's own model spend per conversation, with prompt caching on for both. The guard itself is code and costs nothing; the extra spend is the intent tag and the confirmation check, both on Claude Haiku."
      >
        <CostChart rows={rows} />
      </Section>

      <Section
        id="fix"
        title="One fix, before and after"
        lead="The largest group of failures was the agent picking an item or option the customer hadn't settled on. We added a prompt section and a guard change, and re-ran the five tasks it affected four times each. pass^4 means all four tries succeeded."
      >
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Language</TableHead>
              <TableHead className="text-right">pass^1 before</TableHead>
              <TableHead className="text-right">pass^1 after</TableHead>
              <TableHead className="text-right">pass^4 before</TableHead>
              <TableHead className="text-right">pass^4 after</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {fix.map((f) => (
              <TableRow key={f.label}>
                <TableCell>{f.label}</TableCell>
                <TableCell className="text-right tabular-nums">{percent(f.before?.["pass^1"])}</TableCell>
                <TableCell className="text-right tabular-nums">{percent(f.after?.["pass^1"])}</TableCell>
                <TableCell className="text-right tabular-nums">{percent(f.before?.["pass^4"])}</TableCell>
                <TableCell className="text-right tabular-nums">{percent(f.after?.["pass^4"])}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <p className="mt-3 text-sm text-muted-foreground">
          Five tasks is too few to claim a gain; we report it as measured.
        </p>
      </Section>

      <Section id="all" title="Every run" lead="Each row is one saved summary in the repository's results/ folder.">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Run</TableHead>
              <TableHead className="text-right">Tasks × tries</TableHead>
              <TableHead className="text-right">pass^1</TableHead>
              <TableHead className="text-right">Agent $/task</TableHead>
              <TableHead className="text-right">Seconds/task</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {RUNS.map((r) => (
              <TableRow key={r.run}>
                <TableCell className="font-mono text-xs">{r.run}</TableCell>
                <TableCell className="text-right tabular-nums">
                  {r.tasks} × {r.trials_per_task}
                </TableCell>
                <TableCell className="text-right tabular-nums">{percent(r["pass^1"])}</TableCell>
                <TableCell className="text-right tabular-nums">{dollars(r.avg_agent_cost_usd)}</TableCell>
                <TableCell className="text-right tabular-nums">{Math.round(r.avg_duration_s)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Section>
    </div>
  );
}
