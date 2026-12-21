"use client";

import { ArrowUp } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AgentLog, type LoggedStep } from "@/components/agent-log";
import { ChangeSlip } from "@/components/change-slip";
import { DecisionForm } from "@/components/decision-form";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  type Approval,
  type ChatMessage,
  decide,
  getConversation,
  getInbox,
  LimitError,
  money,
  sendMessage,
  type Step,
} from "@/lib/api";
import { changesFrom, describeStep } from "@/lib/changes";
import type { ClientName, Player } from "@/lib/clients";
import { cn } from "@/lib/utils";

const QUICK_REPLIES = ["Yes, please go ahead.", "No, leave it as it is."];

/** "Shall I go ahead?" can be answered with a tap; "Which would you like?" can't. */
function endsInYesNo(text: string) {
  const question = text.match(/[^.!?\n]*\?/g)?.at(-1);
  return !!question && !/\b(which|what|how|who|where|when|anything else)\b/i.test(question);
}

type Props = { client: ClientName; player: Player; opening: string; onLeave: () => void };

export function Conversation({ client, player, opening, onLeave }: Props) {
  const [threadId, setThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [steps, setSteps] = useState<LoggedStep[]>([]);
  const [waiting, setWaiting] = useState<Approval | null>(null);
  const [inboxId, setInboxId] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const [slow, setSlow] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState("chat");
  const log = useRef<HTMLDivElement>(null);
  const opened = useRef(false);

  function record(fresh: Step[]) {
    const at = Date.now();
    setSteps((s) => [...s, ...fresh.map((step) => ({ ...step, at }))]);
  }

  async function send(text: string) {
    if (!text.trim() || busy || waiting) return;
    setDraft("");
    setBusy(true);
    setError(null);
    setMessages((m) => [...m, { role: "customer", text }]);
    try {
      for await (const event of sendMessage(threadId, text, client)) {
        setSlow(false);
        if (event.type === "start") setThreadId(event.thread_id);
        else if (event.type === "step") record([event]);
        else if (event.type === "reply") setMessages((m) => [...m, { role: "agent", text: event.text }]);
        else if (event.type === "waiting") {
          setWaiting(event.request);
          setInboxId(event.inbox_id);
        } else if (event.type === "error") {
          setError("The agent hit an error. Send your message again, or start over.");
        }
      }
    } catch (err) {
      setError(
        err instanceof LimitError
          ? err.message
          : "The message didn't go through. Check your connection and send it again.",
      );
    } finally {
      setBusy(false);
      setSlow(false);
    }
  }

  useEffect(() => {
    if (opened.current) return; // React runs effects twice in development
    opened.current = true;
    void send(opening);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    log.current?.scrollTo({ top: log.current.scrollHeight, behavior: "smooth" });
  }, [messages, busy, waiting, tab]);

  // The API sleeps when nobody uses it; say so instead of leaving a silent wait.
  useEffect(() => {
    if (!busy) return;
    const timer = setTimeout(() => setSlow(steps.length === 0), 4000);
    return () => clearTimeout(timer);
  }, [busy, steps.length]);

  /** Read the conversation back after a decision; a second approval may already wait. */
  async function catchUp(thread: string) {
    const convo = await getConversation(thread);
    const next = convo.waiting
      ? (await getInbox()).find((i) => i.thread_id === thread && i.status === "pending")
      : undefined;
    setMessages(convo.messages);
    setInboxId(next?.id ?? null);
    setWaiting(convo.waiting);
  }

  // Someone may decide in the operator console instead of here.
  useEffect(() => {
    if (!waiting || !threadId || inboxId === null || deciding) return;
    let live = true;
    const timer = setInterval(async () => {
      try {
        const item = (await getInbox()).find((i) => i.id === inboxId);
        if (!live || !item || item.status === "pending") return;
        const convo = await getConversation(threadId);
        if (!live || (convo.waiting && convo.messages.length === messages.length)) return; // still resuming
        clearInterval(timer);
        const approved = item.status === "approved";
        record([{ step: "approve", approved, note: item.note }]);
        await catchUp(threadId);
      } catch {
        // A missed check is fine; the next one is three seconds away.
      }
    }, 3000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [waiting, threadId, inboxId, deciding, messages.length]);

  async function answer(approved: boolean, note: string) {
    if (inboxId === null || !threadId) return;
    setDeciding(true);
    setError(null);
    try {
      const result = await decide(inboxId, approved, note);
      record(result.steps);
      await catchUp(threadId);
      setTab("chat");
    } catch {
      setError("The decision didn't go through. Try again.");
    } finally {
      setDeciding(false);
    }
  }

  const changes = changesFrom(steps);
  const last = messages.at(-1);
  const askedYesNo = !busy && !waiting && last?.role === "agent" && endsInYesNo(last.text);

  return (
    <Tabs value={tab} onValueChange={setTab} className="mx-auto h-[calc(100dvh-4rem)] w-full max-w-7xl gap-0 px-5 pb-5 sm:px-8">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 py-4">
        <h1 className="text-lg font-medium tracking-tight">
          You are {player.name}, {client === "airline" ? "an airline passenger" : "a shop customer"}
        </h1>
        <Button variant="link" className="h-auto p-0 text-base underline" onClick={onLeave}>
          Start over
        </Button>
      </div>
      <TabsList className="mb-3 w-full lg:hidden">
        <TabsTrigger value="chat">Chat</TabsTrigger>
        <TabsTrigger value="changes">
          Changes{changes.length > 0 && ` (${changes.length})`}
          {waiting && <span className="size-2 bg-hold" aria-label="waiting for you" />}
        </TabsTrigger>
      </TabsList>

      <div className="grid min-h-0 flex-1 lg:grid-cols-[1fr_26rem] lg:gap-8">
        <TabsContent
          value="chat"
          forceMount
          className="flex min-h-0 flex-col border data-[state=inactive]:hidden lg:data-[state=inactive]:flex"
        >
          <div ref={log} aria-live="polite" className="flex flex-1 flex-col gap-4 overflow-y-auto p-4 sm:p-6">
            {messages.map((m, i) => (
              <div
                key={i}
                className={cn(
                  "max-w-[88%] px-4 py-3 text-[0.9375rem] leading-relaxed sm:max-w-[80%]",
                  m.role === "customer" ? "self-end bg-primary text-primary-foreground" : "self-start bg-muted",
                )}
              >
                {m.role === "agent" ? (
                  <div className="agent-text">
                    <Markdown remarkPlugins={[remarkGfm]}>{m.text}</Markdown>
                  </div>
                ) : (
                  <p className="whitespace-pre-wrap">{m.text}</p>
                )}
              </div>
            ))}
            {busy && (
              <p className="self-start text-sm text-muted-foreground">
                {slow
                  ? "Waking the agent up. The first reply can take about 20 seconds."
                  : `${(steps.at(-1) && describeStep(steps.at(-1)!)) ?? "Thinking"}…`}
              </p>
            )}
            {waiting && (
              <div className="grid gap-3 border border-hold bg-hold-soft p-4 text-sm">
                <p>
                  The agent has stopped. A refund of {money(waiting.refund)} needs an operator&apos;s
                  signature before anything happens. In this demo you can play the operator too.
                </p>
                <Button className="justify-self-start lg:hidden" onClick={() => setTab("changes")}>
                  Decide as the operator
                </Button>
              </div>
            )}
            {error && (
              <p role="alert" className="text-sm text-stop">
                {error}
              </p>
            )}
          </div>
          <div className="border-t p-3 sm:p-4">
            {askedYesNo && (
              <div className="mb-3 flex flex-wrap gap-2">
                {QUICK_REPLIES.map((text) => (
                  <Button key={text} variant="outline" onClick={() => send(text)}>
                    {text}
                  </Button>
                ))}
              </div>
            )}
            <form
              className="flex gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                void send(draft);
              }}
            >
              <Input
                aria-label="Your message as the customer"
                className="h-10 text-base"
                value={draft}
                maxLength={2000}
                onChange={(e) => setDraft(e.target.value)}
                placeholder={waiting ? "Waiting for the operator" : `Write as ${player.name.split(" ")[0]}`}
                disabled={busy || !!waiting}
              />
              <Button type="submit" className="size-10" aria-label="Send" disabled={busy || !!waiting || !draft.trim()}>
                <ArrowUp />
              </Button>
            </form>
          </div>
        </TabsContent>

        <TabsContent
          value="changes"
          forceMount
          className="min-h-0 overflow-y-auto data-[state=inactive]:hidden lg:data-[state=inactive]:block"
        >
          <h2 className="mb-3 hidden text-base font-medium lg:block">Changes the agent proposed</h2>
          {changes.length === 0 && (
            <p className="border border-dashed p-4 text-sm text-muted-foreground">
              None yet. When the agent wants to change something, it shows up here with
              everyone who has to sign it.
            </p>
          )}
          <div className="grid gap-4">
            {changes
              .map((change, i) => (
                <ChangeSlip
                  key={i}
                  change={change}
                  operator={
                    waiting && i === changes.length - 1 && change.operator.mark === "waiting" ? (
                      <DecisionForm busy={deciding} onDecide={answer} />
                    ) : undefined
                  }
                />
              ))
              .reverse()}
          </div>
          {steps.length > 0 && (
            <details open className="mt-5 text-sm">
              <summary className="cursor-pointer underline-offset-4 hover:underline">
                Everything the agent did
              </summary>
              <AgentLog steps={steps} />
            </details>
          )}
        </TabsContent>
      </div>
    </Tabs>
  );
}
