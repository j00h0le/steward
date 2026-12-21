import type { Metadata } from "next";
import { ClusterMap, ShareBars } from "@/components/discovery-charts";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { type Coverage, COVERAGE_COLORS, COVERAGE_LABELS } from "@/lib/discovery";
import { loadDiscovery } from "@/lib/discovery-data";

export const metadata: Metadata = { title: "Discovery report · Steward" };

const pct = (v: number | undefined) => (v == null ? "–" : `${Math.round(v * 100)}%`);

export default function DiscoveryPage() {
  const report = loadDiscovery();
  return (
    <div className="mx-auto max-w-7xl px-5 pt-10 pb-20 sm:px-8">
      <h1 className="max-w-[22ch] text-4xl font-medium tracking-[-0.035em] text-balance sm:text-5xl">
        Read the inbox before building the agent.
      </h1>
      <p className="mt-5 max-w-[64ch] text-lg text-muted-foreground">
        The first week with a new client goes to their support inbox: what do customers ask for, how
        often, and which of it an agent could handle. This report does that on a public stand-in, 2,000
        messages from the Bitext customer support dataset, translated to Korean, embedded with BGE-M3
        and clustered without labels. Bitext&apos;s own intent labels then score how well the clusters
        found the real intents, which a real inbox wouldn&apos;t let you check.
      </p>

      {!report ? (
        <p className="mt-10 border border-dashed p-5 text-muted-foreground">
          The report hasn&apos;t been generated yet. Run <code>steward-eval discover</code>, then{" "}
          <code>steward-eval export-web</code>.
        </p>
      ) : (
        <>
          <dl className="mt-10 grid gap-px border bg-border sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Messages" value={report.messages.toLocaleString("en-US")} />
            <Stat label="Intents found" value={`${report.clusters_found}`} note={`Bitext has ${report.true_intents}`} />
            <Stat
              label="Match with true intents (ARI)"
              value={report.adjusted_rand_index.ko.toFixed(2)}
              note={`Korean; English ${report.adjusted_rand_index.en.toFixed(2)}. 1.0 is a perfect match.`}
            />
            <Stat
              label="Volume the agent handles"
              value={pct(report.coverage_share.handled)}
              note={`${pct(report.coverage_share.handoff)} handed to a person, ${pct(report.coverage_share.not_covered)} not covered`}
            />
          </dl>

          <section aria-labelledby="map" className="mt-16 border-t border-foreground pt-6">
            <h2 id="map" className="text-2xl font-medium tracking-tight">
              Every message, placed by meaning
            </h2>
            <p className="mt-2 max-w-[68ch] text-muted-foreground">
              Each dot is one Korean message; nearby dots say similar things (a t-SNE map of the
              embeddings). Color shows whether the shop agent can handle the cluster it fell in.
            </p>
            <div className="mt-6">
              <ClusterMap points={report.points} clusters={report.clusters} />
            </div>
          </section>

          <section aria-labelledby="share" className="mt-16 border-t border-foreground pt-6">
            <h2 id="share" className="text-2xl font-medium tracking-tight">
              Share of volume per intent
            </h2>
            <p className="mt-2 max-w-[68ch] text-muted-foreground">
              Cluster names are written by Claude Haiku from sample messages, then checked against what
              the agent&apos;s tools can do.
            </p>
            <ul className="mt-4 flex flex-wrap gap-x-6 gap-y-1 text-sm">
              {(Object.keys(COVERAGE_LABELS) as Coverage[]).map((k) => (
                <li key={k} className="flex items-center gap-2">
                  <span className="size-2.5" style={{ background: COVERAGE_COLORS[k] }} aria-hidden />
                  {COVERAGE_LABELS[k]}
                </li>
              ))}
            </ul>
            <div className="mt-4">
              <ShareBars clusters={report.clusters} />
            </div>
          </section>

          <section aria-labelledby="table" className="mt-16 border-t border-foreground pt-6">
            <h2 id="table" className="text-2xl font-medium tracking-tight">
              Intents, with an example each
            </h2>
            <Table className="mt-6">
              <TableHeader>
                <TableRow>
                  <TableHead>Intent</TableHead>
                  <TableHead className="text-right">Share</TableHead>
                  <TableHead>Agent</TableHead>
                  <TableHead>Example</TableHead>
                  <TableHead className="text-right">Purity</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {report.clusters.map((c) => (
                  <TableRow key={c.id}>
                    <TableCell className="whitespace-normal">
                      {c.name_en}
                      <span className="block text-muted-foreground">{c.name_ko}</span>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{pct(c.share)}</TableCell>
                    <TableCell className="whitespace-normal">{COVERAGE_LABELS[c.coverage]}</TableCell>
                    <TableCell className="max-w-[40ch] whitespace-normal">
                      {c.examples[0]?.ko}
                      <span className="block text-muted-foreground">{c.examples[0]?.en}</span>
                    </TableCell>
                    <TableCell className="text-right tabular-nums" title={`Most common true intent: ${c.top_intent}`}>
                      {pct(c.purity)}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <p className="mt-3 text-sm text-muted-foreground">
              Purity: the share of a cluster&apos;s messages that carry its most common true intent.
              Source: {report.source}.
            </p>
          </section>
        </>
      )}
    </div>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="bg-card p-5">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="mt-1 text-4xl font-medium tabular-nums">{value}</dd>
      {note && <dd className="mt-1 text-sm text-muted-foreground">{note}</dd>}
    </div>
  );
}
