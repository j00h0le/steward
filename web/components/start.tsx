"use client";

import { ArrowRight } from "lucide-react";
import { ChangeSlip } from "@/components/change-slip";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { type Customer, money } from "@/lib/api";
import type { Change } from "@/lib/changes";
import { introduce, type Player, SCENARIOS } from "@/lib/scenarios";

const EXAMPLE: Change = {
  tool: "cancel_pending_order",
  args: { order_id: "#W3196599", reason: "ordered by mistake" },
  refund: 1708.42,
  rules: { mark: "signed" },
  customer: { mark: "signed" },
  operator: { mark: "waiting" },
  outcome: "open",
};

type Props = {
  customers: Customer[] | null;
  error: string | null;
  onStart: (player: Player, message: string) => void;
};

export function Start({ customers, error, onStart }: Props) {
  return (
    <div className="mx-auto max-w-7xl px-5 pb-20 sm:px-8">
      <section className="grid items-end gap-10 py-12 lg:grid-cols-[1.15fr_1fr] lg:gap-16 lg:py-20">
        <div>
          <h1 className="max-w-[16ch] text-4xl font-medium tracking-[-0.035em] text-balance sm:text-5xl lg:text-6xl lg:leading-[1.05]">
            An AI agent that can&apos;t act alone.
          </h1>
          <p className="mt-6 max-w-[52ch] text-lg text-muted-foreground">
            Steward handles customer service for an online shop. It can cancel, return, exchange and
            update orders, but every change has to be signed off first: by the shop&apos;s rules, by
            the customer, and by a person when the refund is over $1,000.
          </p>
        </div>
        <figure>
          <ChangeSlip change={EXAMPLE} />
          <figcaption className="mt-3 text-sm text-muted-foreground">
            Example: a refund waiting for an operator.
          </figcaption>
        </figure>
      </section>

      <section aria-labelledby="try">
        <h2 id="try" className="text-2xl font-medium tracking-tight">
          Try it as a customer
        </h2>
        <ul className="mt-5 border-t border-foreground">
          {SCENARIOS.map((s) => (
            <li key={s.title} className="border-b">
              <button
                type="button"
                onClick={() => onStart(s.player, s.message)}
                className="group grid w-full cursor-pointer gap-x-8 gap-y-1 py-5 text-left outline-none focus-visible:ring-3 focus-visible:ring-ring/50 md:grid-cols-[1.1fr_1.3fr_1.2fr_auto] md:items-baseline"
              >
                <span className="text-lg font-medium tracking-tight underline-offset-4 group-hover:underline">
                  {s.title}
                </span>
                <span>{s.about}</span>
                <span className="text-muted-foreground">{s.expect}</span>
                <ArrowRight
                  className="hidden size-5 self-center transition-transform group-hover:translate-x-1 motion-reduce:transition-none md:block"
                  aria-hidden
                />
              </button>
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="customers" className="mt-16">
        <h2 id="customers" className="text-2xl font-medium tracking-tight">
          Or play any test customer
        </h2>
        <p className="mt-2 max-w-[60ch] text-muted-foreground">
          You get your own copy of the shop, so nothing you do affects anyone else. The shop and its
          rules come from{" "}
          <a className="text-foreground underline underline-offset-4" href="https://github.com/sierra-research/tau2-bench">
            τ-bench
          </a>
          , a public benchmark for customer service agents.
        </p>
        {error && <p className="mt-4 text-stop">The customer list didn&apos;t load. {error}</p>}
        <ul className="mt-5 grid gap-px border bg-border sm:grid-cols-2 lg:grid-cols-4">
          {customers
            ? customers.map((c) => (
                <li key={c.user_id} className="flex flex-col bg-card p-4 text-sm">
                  <h3 className="text-base font-medium">{c.name}</h3>
                  <ul className="mt-2 mb-4 grid gap-1 text-muted-foreground">
                    {c.orders.map((o) => (
                      <li key={o.order_id} className="grid grid-cols-[1fr_auto] gap-2">
                        <span>
                          {o.order_id} {o.status}
                        </span>
                        <span>{money(o.total)}</span>
                      </li>
                    ))}
                  </ul>
                  <Button
                    variant="outline"
                    className="mt-auto"
                    aria-label={`Play ${c.name}, ${c.email}`}
                    onClick={() => onStart(c, introduce(c))}
                  >
                    Play this customer
                  </Button>
                </li>
              ))
            : !error &&
              Array.from({ length: 8 }, (_, i) => (
                <li key={i} className="bg-card p-4">
                  <Skeleton className="h-5 w-32" />
                  <Skeleton className="mt-3 h-16 w-full" />
                </li>
              ))}
        </ul>
      </section>
    </div>
  );
}
