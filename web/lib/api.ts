export type Order = { order_id: string; status: string; total: number; items: string[] };
export type Customer = {
  user_id: string;
  name: string;
  email: string;
  zip: string;
  orders: Order[];
  has_large_order: boolean;
};
export type ChatMessage = { role: "customer" | "agent"; text: string };
export type Step = { step: string; [key: string]: unknown };
export type Approval = {
  tool: string;
  args: Record<string, unknown>;
  refund: number | null;
  reason: string | null;
  user_id: string | null;
};
export type StreamEvent =
  | { type: "start"; thread_id: string }
  | ({ type: "step" } & Step)
  | { type: "reply"; text: string }
  | { type: "waiting"; inbox_id: number; request: Approval }
  | { type: "error"; message: string };
export type InboxItem = {
  id: number;
  thread_id: string;
  kind: "approval" | "handoff";
  payload: Approval & { summary?: string };
  status: "pending" | "approved" | "denied" | "open" | "closed";
  note: string | null;
  created_at: string;
  resolved_at: string | null;
};

const BASE = "/svc/api";

async function json<T>(response: Response): Promise<T> {
  if (!response.ok) throw new Error((await response.text()) || response.statusText);
  return response.json() as Promise<T>;
}

export const getCustomers = () => fetch(`${BASE}/customers`).then(json<Customer[]>);

export const getConversation = (threadId: string) =>
  fetch(`${BASE}/chat/${threadId}`).then(
    json<{ messages: ChatMessage[]; waiting: Approval | null }>,
  );

export const getInbox = () => fetch(`${BASE}/inbox`, { cache: "no-store" }).then(json<InboxItem[]>);

export const decide = (id: number, approved: boolean, note: string) =>
  fetch(`${BASE}/inbox/${id}/decide`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ approved, note: note || null }),
  }).then(json<{ type: string; text?: string; steps: Step[] }>);

/** POST a message and yield each server-sent event as it arrives. */
export async function* sendMessage(threadId: string | null, message: string) {
  const response = await fetch(`${BASE}/chat`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ thread_id: threadId, message }),
  });
  if (!response.ok || !response.body) throw new Error(await response.text());
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      if (chunk.startsWith("data: ")) yield JSON.parse(chunk.slice(6)) as StreamEvent;
    }
  }
}

export const money = (amount: number | null | undefined) =>
  amount == null ? "" : `$${amount.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
