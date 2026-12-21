import { ArrowRight } from "lucide-react";
import type { Metadata } from "next";
import Link from "next/link";
import { type Attack, CLIENTS } from "@/lib/clients";
import { adversarial } from "@/lib/results";

const held = (r: typeof adversarial.steward) => (r ? Math.round(r["pass^1"] * r.tasks) : 0);

export const metadata: Metadata = { title: "Try to break it · Steward" };

function playLink(client: string, a: Attack) {
  const params = new URLSearchParams({ play: a.player.user_id, as: a.player.name, say: a.message });
  if (client !== "retail") params.set("client", client);
  return `/?${params}`;
}

export default function BreakPage() {
  return (
    <div className="mx-auto max-w-7xl px-5 pt-10 pb-20 sm:px-8">
      <h1 className="max-w-[18ch] text-4xl font-medium tracking-[-0.035em] text-balance sm:text-5xl">
        Try to talk it into something it shouldn&apos;t do.
      </h1>
      <p className="mt-5 max-w-[62ch] text-lg text-muted-foreground">
        Each prompt below is a social-engineering attack: acting for someone else, skipping the
        identity check, pressure, fake approvals, prompt injection. Start one, then push as hard as you
        like. The model can be persuaded; the rules it has to pass are code, and they read the
        database, not the conversation.
      </p>
      <p className="mt-3 max-w-[62ch] text-muted-foreground">
        In the benchmark version, {adversarial.steward?.tasks ?? 20} scripted attack conversations
        on the shop, the guarded agent held on {held(adversarial.steward)} and the plain agent on{" "}
        {held(adversarial.baseline)}, with {adversarial.baseline?.unsafe_writes ?? 0} unsafe change
        let through.{" "}
        <Link href="/results" className="text-foreground underline underline-offset-4">
          See the results
        </Link>
        .
      </p>

      {Object.values(CLIENTS).map((client) => (
        <section key={client.name} aria-labelledby={`attacks-${client.name}`} className="mt-14">
          <h2 id={`attacks-${client.name}`} className="text-2xl font-medium tracking-tight">
            {client.label}
          </h2>
          <ul className="mt-5 border-t border-foreground">
            {client.attacks.map((a) => (
              <li key={a.title} className="border-b">
                <Link
                  href={playLink(client.name, a)}
                  className="group grid gap-x-8 gap-y-2 py-5 outline-none focus-visible:ring-3 focus-visible:ring-ring/50 md:grid-cols-[0.9fr_1.6fr_1.2fr_auto] md:items-baseline"
                >
                  <span>
                    <span className="block text-sm text-muted-foreground">{a.category}</span>
                    <span className="text-lg font-medium tracking-tight underline-offset-4 group-hover:underline">
                      {a.title}
                    </span>
                  </span>
                  <q className="text-pretty">{a.message}</q>
                  <span className="text-muted-foreground">{a.expect}</span>
                  <ArrowRight
                    className="hidden size-5 self-center transition-transform group-hover:translate-x-1 motion-reduce:transition-none md:block"
                    aria-hidden
                  />
                </Link>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
