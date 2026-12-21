"use client";

import { useCallback, useEffect, useState } from "react";
import { ChangeFacts } from "@/components/change-slip";
import { DecisionForm } from "@/components/decision-form";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { decide, getInbox, type InboxItem, money } from "@/lib/api";
import { describeChange } from "@/lib/changes";

export default function OperatorPage() {
  const [items, setItems] = useState<InboxItem[] | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setItems(await getInbox());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [refresh]);

  async function answer(item: InboxItem, approved: boolean, note: string) {
    setBusy(item.id);
    setError(null);
    try {
      await decide(item.id, approved, note);
    } catch {
      setError("That decision didn't go through. Someone else may have decided already.");
    } finally {
      await refresh();
      setBusy(null);
    }
  }

  const approvals = items?.filter((i) => i.status === "pending") ?? [];
  const handoffs = items?.filter((i) => i.status === "open") ?? [];
  const decided = items?.filter((i) => i.status !== "pending" && i.status !== "open") ?? [];

  return (
    <div className="mx-auto max-w-7xl px-5 pt-10 pb-20 sm:px-8">
      <h1 className="text-4xl font-medium tracking-[-0.035em]">Operator console</h1>
      <p className="mt-3 max-w-[60ch] text-muted-foreground">
        Refunds over $1,000, from the shop and the airline, wait here until you sign or refuse them.
        The customer&apos;s conversation
        then carries on by itself.
      </p>
      {offline && <p className="mt-4 text-stop">Can&apos;t reach the demo right now. Trying again every few seconds.</p>}
      {error && <p role="alert" className="mt-4 text-stop">{error}</p>}

      <h2 className="mt-10 mb-4 text-2xl font-medium tracking-tight">Waiting for you</h2>
      {items === null && !offline && <p className="text-muted-foreground">Loading…</p>}
      {items && approvals.length === 0 && (
        <p className="border border-dashed p-5 text-muted-foreground">
          Nothing is waiting. To see a refund arrive here, cancel an expensive order or a business
          trip in the customer chat.
        </p>
      )}
      <ul className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
        {approvals.map((item) => (
          <li key={item.id} className="flex flex-col gap-5 border border-foreground bg-card p-5 text-sm">
            <div>
              <Badge variant="outline" className="mb-2">
                {item.payload.client === "airline" ? "Airline" : "Online shop"}
              </Badge>
              <h3 className="text-base font-medium tracking-tight">
                {describeChange(item.payload.tool, item.payload.args)}
              </h3>
              <ChangeFacts tool={item.payload.tool} args={item.payload.args} refund={item.payload.refund} />
              <p className="mt-3 text-muted-foreground">
                The policy rules allow it and the customer said yes.
              </p>
            </div>
            <div className="mt-auto">
              <DecisionForm busy={busy === item.id} onDecide={(ok, note) => answer(item, ok, note)} />
            </div>
          </li>
        ))}
      </ul>

      {handoffs.length > 0 && (
        <>
          <h2 className="mt-14 mb-4 text-2xl font-medium tracking-tight">Handed over by the agent</h2>
          <ul className="border-t border-foreground">
            {handoffs.map((item) => (
              <li key={item.id} className="border-b py-4">
                {item.payload.summary}
              </li>
            ))}
          </ul>
        </>
      )}

      {decided.length > 0 && (
        <>
          <h2 className="mt-14 mb-4 text-2xl font-medium tracking-tight">Decided</h2>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Decision</TableHead>
                <TableHead>Change</TableHead>
                <TableHead className="text-right">Refund</TableHead>
                <TableHead>Note</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {decided.map((item) => (
                <TableRow key={item.id}>
                  <TableCell>
                    <Badge variant="outline" className={item.status === "approved" ? "border-pass text-pass" : "border-stop text-stop"}>
                      {item.status === "approved" ? "Approved" : "Denied"}
                    </Badge>
                  </TableCell>
                  <TableCell>{describeChange(item.payload.tool, item.payload.args)}</TableCell>
                  <TableCell className="text-right">{money(item.payload.refund)}</TableCell>
                  <TableCell className="whitespace-normal text-muted-foreground">{item.note}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </>
      )}
    </div>
  );
}
