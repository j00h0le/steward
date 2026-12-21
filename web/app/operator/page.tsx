"use client";

import { useCallback, useEffect, useState } from "react";
import { decide, getInbox, type InboxItem, money } from "@/lib/api";

export default function OperatorPage() {
  const [items, setItems] = useState<InboxItem[]>([]);
  const [notes, setNotes] = useState<Record<number, string>>({});
  const [busy, setBusy] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(() => {
    getInbox().then(setItems).catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [refresh]);

  async function answer(item: InboxItem, approved: boolean) {
    setBusy(item.id);
    setError(null);
    try {
      await decide(item.id, approved, notes[item.id] ?? "");
      refresh();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
    }
  }

  const pending = items.filter((i) => i.status === "pending" || i.status === "open");
  const done = items.filter((i) => !pending.includes(i));

  return (
    <section className="operator">
      <h1>Operator console</h1>
      <p className="muted">
        Refunds over the limit pause here until you decide; the customer&apos;s conversation then
        continues. Handoffs from the agent land here too.
      </p>
      {error && <p className="error">{error}</p>}
      <h2>Waiting ({pending.length})</h2>
      {pending.length === 0 && <p className="muted">Nothing waiting.</p>}
      {pending.map((item) => (
        <article key={item.id} className="item">
          {item.kind === "approval" ? (
            <>
              <header>
                <strong>Refund {money(item.payload.refund)}</strong> for {item.payload.user_id}
              </header>
              <p>
                <code>{item.payload.tool}</code> {JSON.stringify(item.payload.args)}
              </p>
              <p className="muted">
                Passed every policy rule and the customer confirmed. {item.payload.reason}
              </p>
              <div className="actions">
                <input
                  placeholder="Note to the agent (optional)"
                  value={notes[item.id] ?? ""}
                  onChange={(e) => setNotes({ ...notes, [item.id]: e.target.value })}
                />
                <button disabled={busy === item.id} onClick={() => answer(item, true)}>
                  Approve
                </button>
                <button
                  className="deny"
                  disabled={busy === item.id}
                  onClick={() => answer(item, false)}
                >
                  Deny
                </button>
              </div>
            </>
          ) : (
            <>
              <header>
                <strong>Handoff</strong> from conversation {item.thread_id.slice(0, 8)}
              </header>
              <p>{item.payload.summary}</p>
            </>
          )}
        </article>
      ))}
      <h2>Decided</h2>
      <ul className="history">
        {done.map((item) => (
          <li key={item.id}>
            {item.status} · {money(item.payload.refund)} · {item.payload.user_id}
            {item.note ? ` · “${item.note}”` : ""}
          </li>
        ))}
      </ul>
    </section>
  );
}
