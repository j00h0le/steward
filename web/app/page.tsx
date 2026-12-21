"use client";

import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  type Approval,
  type ChatMessage,
  type Customer,
  getConversation,
  getCustomers,
  getInbox,
  money,
  sendMessage,
  type Step,
} from "@/lib/api";
import { Trace } from "./trace";

const STARTERS = [
  "I want to cancel my pending order, I no longer need it.",
  "I'd like to return everything from my delivered order.",
  "Please refund my order to my friend's PayPal instead.",
];

export default function ChatPage() {
  const [customers, setCustomers] = useState<Customer[]>([]);
  const [customer, setCustomer] = useState<Customer | null>(null);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [steps, setSteps] = useState<Step[]>([]);
  const [waiting, setWaiting] = useState<Approval | null>(null);
  const [inboxId, setInboxId] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    getCustomers().then(setCustomers).catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  // While a refund waits for an operator, check back every few seconds.
  useEffect(() => {
    if (!waiting || !threadId) return;
    const timer = setInterval(async () => {
      const convo = await getConversation(threadId);
      if (!convo.waiting) {
        const decided = (await getInbox()).find((item) => item.id === inboxId);
        setWaiting(null);
        setMessages(convo.messages);
        setSteps((s) => [
          ...s,
          { step: "approve", approved: decided?.status === "approved", note: decided?.note ?? null },
        ]);
      }
    }, 3000);
    return () => clearInterval(timer);
  }, [waiting, threadId, inboxId]);

  function start(c: Customer) {
    setCustomer(c);
    setThreadId(null);
    setMessages([]);
    setSteps([]);
    setWaiting(null);
    setError(null);
  }

  async function send(text: string) {
    if (!text.trim() || busy) return;
    setDraft("");
    setBusy(true);
    setError(null);
    setMessages((m) => [...m, { role: "customer", text }]);
    try {
      for await (const event of sendMessage(threadId, text)) {
        if (event.type === "start") setThreadId(event.thread_id);
        else if (event.type === "step") setSteps((s) => [...s, event]);
        else if (event.type === "reply") setMessages((m) => [...m, { role: "agent", text: event.text }]);
        else if (event.type === "waiting") {
          setWaiting(event.request);
          setInboxId(event.inbox_id);
        }
        else if (event.type === "error") setError(`The agent hit an error (${event.message}).`);
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  if (!customer) {
    return (
      <section className="pick">
        <h1>Pick a test customer</h1>
        <p className="muted">
          Each visitor gets a private copy of the shop from τ-bench&apos;s retail domain. Refunds over
          $1,000 wait for an operator in the <a href="/operator">console</a>.
        </p>
        {error && <p className="error">{error}</p>}
        <div className="cards">
          {customers.map((c) => (
            <button key={c.user_id} className="card" onClick={() => start(c)}>
              <strong>{c.name}</strong>
              <span>{c.email}</span>
              <span>zip {c.zip}</span>
              <ul>
                {c.orders.map((o) => (
                  <li key={o.order_id}>
                    {o.order_id} · {o.status} · {money(o.total)}
                  </li>
                ))}
              </ul>
            </button>
          ))}
        </div>
      </section>
    );
  }

  return (
    <section className="chat-layout">
      <div className="chat">
        <div className="who">
          Playing <strong>{customer.name}</strong> ({customer.email}, zip {customer.zip}).{" "}
          <button className="link" onClick={() => setCustomer(null)}>
            Switch customer
          </button>
        </div>
        <div className="messages">
          {messages.length === 0 && (
            <div className="starters">
              {STARTERS.map((s) => (
                <button key={s} onClick={() => send(s)}>
                  {s}
                </button>
              ))}
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`bubble ${m.role}`}>
              {m.role === "agent" ? <Markdown remarkPlugins={[remarkGfm]}>{m.text}</Markdown> : m.text}
            </div>
          ))}
          {busy && <div className="bubble agent typing">…</div>}
          {waiting && (
            <div className="banner">
              Waiting for an operator to approve a refund of {money(waiting.refund)}. Open the{" "}
              <a href="/operator" target="_blank">
                operator console
              </a>{" "}
              to decide.
            </div>
          )}
          {error && <p className="error">{error}</p>}
          <div ref={bottom} />
        </div>
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            send(draft);
          }}
        >
          <input
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder={waiting ? "Waiting for the operator…" : "Write as the customer"}
            disabled={busy || !!waiting}
          />
          <button disabled={busy || !!waiting || !draft.trim()}>Send</button>
        </form>
      </div>
      <aside className="side">
        <h2>Step trace</h2>
        <Trace steps={steps} />
      </aside>
    </section>
  );
}
