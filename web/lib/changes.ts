import { money, type Step } from "@/lib/api";

/** One line on a change slip: who has to sign, and what they said. */
export type Mark = "waiting" | "signed" | "refused" | "not-needed" | "not-reached";
export type Signature = { mark: Mark; note?: string };
export type Change = {
  tool: string;
  args: Record<string, unknown>;
  refund: number;
  rules: Signature;
  customer: Signature;
  operator: Signature;
  outcome: "open" | "signed" | "done" | "stopped" | "failed";
};

const WRITE_TOOLS = new Set([
  "cancel_pending_order",
  "modify_pending_order_address",
  "modify_pending_order_items",
  "modify_pending_order_payment",
  "modify_user_address",
  "return_delivered_order_items",
  "exchange_delivered_order_items",
]);

/** Replay the agent's steps into one slip per change it proposed. */
export function changesFrom(steps: Step[]): Change[] {
  const changes: Change[] = [];
  let proposed: { tool: string; args: Record<string, unknown> } | undefined;
  for (const s of steps) {
    const current = changes.at(-1);
    if (s.step === "plan") {
      proposed = (s.tool_calls as { tool: string; args: Record<string, unknown> }[] | undefined)?.[0];
    } else if (s.step === "guard") {
      const blocked = s.kind === "block";
      changes.push({
        tool: s.tool as string,
        args: proposed?.args ?? {},
        refund: (s.refund as number) ?? 0,
        rules: blocked
          ? { mark: "refused", note: blockReason(s.rule as string, s.reason as string) }
          : { mark: "signed" },
        customer: { mark: blocked ? "not-reached" : "waiting" },
        operator: {
          mark: blocked ? "not-reached" : s.kind === "needs_approval" ? "waiting" : "not-needed",
        },
        outcome: blocked ? "stopped" : "open",
      });
    } else if (!current || (current.outcome !== "open" && current.outcome !== "signed")) {
      continue;
    } else if (s.step === "confirm") {
      current.customer = s.confirmed
        ? { mark: "signed" }
        : { mark: "refused", note: "The customer hasn't clearly said yes to this exact change." };
      if (!s.confirmed) {
        current.outcome = "stopped";
        if (current.operator.mark === "waiting") current.operator = { mark: "not-reached" };
      }
    } else if (s.step === "approve") {
      const note = (s.note as string | null) || undefined;
      current.operator = { mark: s.approved ? "signed" : "refused", note };
      current.outcome = s.approved ? "signed" : "stopped";
    } else if (s.step === "execute" && WRITE_TOOLS.has(s.tool as string)) {
      current.outcome = s.error ? "failed" : "done";
    }
  }
  return changes;
}

const list = (value: unknown) => (Array.isArray(value) ? value : []);
const count = (value: unknown) => {
  const n = list(value).length;
  return n === 1 ? "1 item" : `${n} items`;
};

export function describeChange(tool: string, args: Record<string, unknown>): string {
  const order = String(args.order_id ?? "");
  switch (tool) {
    case "cancel_pending_order":
      return `Cancel order ${order}`;
    case "return_delivered_order_items":
      return `Return ${count(args.item_ids)} from order ${order}`;
    case "exchange_delivered_order_items":
      return `Exchange ${count(args.item_ids)} from order ${order}`;
    case "modify_pending_order_items":
      return `Swap ${count(args.item_ids)} in order ${order}`;
    case "modify_pending_order_address":
      return `Change the delivery address of order ${order}`;
    case "modify_pending_order_payment":
      return `Change the payment method of order ${order}`;
    case "modify_user_address":
      return "Change the customer's default address";
    default:
      return tool.replaceAll("_", " ");
  }
}

const method = (id: unknown) => {
  const text = String(id ?? "");
  if (text.startsWith("gift_card")) return "gift card";
  if (text.startsWith("credit_card")) return "credit card";
  if (text.startsWith("paypal")) return "PayPal";
  return text;
};

/** The facts a person needs before signing, in reading order. */
export function changeDetails(
  tool: string,
  args: Record<string, unknown>,
  refund: number | null,
): [string, string][] {
  const rows: [string, string][] = [];
  if (refund) rows.push(["Refund", money(refund)]);
  if (args.payment_method_id) {
    const isRefund = tool === "return_delivered_order_items";
    rows.push([isRefund ? "Paid back to" : "Payment", method(args.payment_method_id)]);
  }
  if (args.reason) rows.push(["Reason", String(args.reason)]);
  if (args.address1) {
    const parts = [args.address1, args.address2, args.city, args.state, args.zip];
    rows.push(["Address", parts.filter(Boolean).join(", ")]);
  }
  return rows;
}

/** The guard writes its reasons for the agent; say the same thing to a visitor. */
function blockReason(rule: string, reason: string): string {
  switch (rule) {
    case "customer_is_authenticated":
      return "The customer hasn't proved who they are yet.";
    case "order_was_looked_up":
      return "The agent has to look this order up first.";
    case "order_belongs_to_customer":
      return "This belongs to a different customer.";
    case "cancel_reason_is_allowed":
      return "The shop only accepts “no longer needed” or “ordered by mistake” as a reason.";
    case "payment_method_is_customers":
      return reason.startsWith("Look up")
        ? "The agent has to check the customer's payment methods first."
        : "That payment method isn't the customer's.";
    case "refund_goes_to_original_or_gift_card":
      return "Refunds can only go to the original payment method or a gift card.";
    case "gift_card_covers_amount":
      return "The gift card doesn't have enough on it.";
    case "return_or_exchange_is_chosen":
      return "An order can have one return or one exchange, not both. The customer has to choose.";
    default:
      return reason;
  }
}

const READS: Record<string, string> = {
  find_user_id_by_email: "Looked up the customer by email",
  find_user_id_by_name_zip: "Looked up the customer by name and zip code",
  get_user_details: "Read the customer's profile",
  get_order_details: "Read an order",
  get_product_details: "Read a product's options",
  get_item_details: "Read an item",
  list_all_product_types: "Listed the shop's products",
  calculate: "Did a calculation",
  transfer_to_human_agents: "Handed the conversation to a person",
};

/** One plain sentence per step, shown while the agent works. */
export function describeStep(s: Step): string | null {
  switch (s.step) {
    case "authenticate":
      return "Confirmed who the customer is";
    case "classify": {
      const intents = ((s.intents as string[]) ?? []).map((i) => i.replaceAll("_", " "));
      return `Read the message as: ${intents.join(", ") || "nothing specific"}`;
    }
    case "guard":
      if (s.kind === "block") return "Shop rules stopped the change";
      return s.kind === "needs_approval"
        ? "Shop rules passed; the refund needs an operator"
        : "Shop rules passed";
    case "confirm":
      return s.confirmed ? "Checked the customer said yes" : "The customer hasn't said yes yet";
    case "approve":
      return s.approved ? "Operator approved" : "Operator denied";
    case "execute": {
      const tool = s.tool as string;
      const text = READS[tool] ?? "Made the change in the shop";
      return s.error ? `${text}, but it failed` : text;
    }
    case "respond":
      return s.rewritten ? "Added the refund total to the reply" : "Replied to the customer";
    default:
      return null;
  }
}
