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
  // airline (client #2)
  "book_reservation",
  "cancel_reservation",
  "send_certificate",
  "update_reservation_baggages",
  "update_reservation_flights",
  "update_reservation_passengers",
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
    case "cancel_reservation":
      return `Cancel reservation ${args.reservation_id ?? ""}`;
    case "book_reservation":
      return `Book a ${String(args.flight_type ?? "").replace("_", " ")} trip, ${args.origin ?? ""} to ${args.destination ?? ""}`;
    case "send_certificate":
      return `Send a ${money(Number(args.amount ?? 0))} travel certificate`;
    case "update_reservation_baggages":
      return `Change the checked bags on ${args.reservation_id ?? ""}`;
    case "update_reservation_flights":
      return `Change the flights on ${args.reservation_id ?? ""} (${String(args.cabin ?? "").replace("_", " ")})`;
    case "update_reservation_passengers":
      return `Change the passengers on ${args.reservation_id ?? ""}`;
    default:
      return tool.replaceAll("_", " ");
  }
}

const method = (id: unknown) => {
  const text = String(id ?? "");
  if (text.startsWith("gift_card")) return "gift card";
  if (text.startsWith("credit_card")) return "credit card";
  if (text.startsWith("paypal")) return "PayPal";
  if (text.startsWith("certificate")) return "travel certificate";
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
  if (args.payment_id) rows.push(["Payment", method(args.payment_id)]);
  if (tool === "cancel_reservation") rows.push(["Paid back to", "the original payment methods"]);
  if (args.total_baggages != null) rows.push(["Checked bags", String(args.total_baggages)]);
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
    // airline (client #2)
    case "customer_is_identified":
      return "The passenger hasn't given a user id the agent has checked yet.";
    case "reservation_was_looked_up":
      return "The agent has to look this reservation up first.";
    case "reservation_belongs_to_customer":
      return "This reservation belongs to someone else.";
    case "reservation_is_active":
      return "This reservation is already cancelled.";
    case "cancellation_is_allowed":
      return reason.includes("flown")
        ? "Part of this trip has been flown, so only a person can help."
        : "The airline's rules don't allow this cancellation: no insurance, not business, booked over 24 hours ago, and no flight cancelled by the airline.";
    case "basic_economy_flights_unchanged":
      return "Basic economy flights can't be changed.";
    case "route_and_trip_type_unchanged":
      return "A flight change has to keep the same origin, destination and trip type.";
    case "cabin_unchanged_after_flying":
      return "The cabin can't change once part of the trip has been flown.";
    case "bags_are_only_added":
      return "Checked bags can be added but not removed.";
    case "passenger_count_unchanged":
      return "The number of passengers can't change.";
    case "payment_is_in_profile":
      return "That payment method isn't on the passenger's profile, or can't pay for changes.";
    case "booking_payment_limits":
      return "A booking can use at most one certificate, one credit card and three gift cards.";
    case "compensation_is_allowed":
      return reason.includes("explicitly")
        ? "The agent may not offer compensation the passenger didn't ask for."
        : "This compensation isn't allowed, or not at this amount.";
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
  get_reservation_details: "Read a reservation",
  get_flight_status: "Checked a flight's status",
  search_direct_flight: "Searched direct flights",
  search_onestop_flight: "Searched one-stop flights",
  list_all_airports: "Listed the airports",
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
      if (s.kind === "block") return "Policy rules stopped the change";
      return s.kind === "needs_approval"
        ? "Policy rules passed; the refund needs an operator"
        : "Policy rules passed";
    case "confirm":
      return s.confirmed ? "Checked the customer said yes" : "The customer hasn't said yes yet";
    case "approve":
      return s.approved ? "Operator approved" : "Operator denied";
    case "execute": {
      const tool = s.tool as string;
      const text = READS[tool] ?? "Made the change";
      return s.error ? `${text}, but it failed` : text;
    }
    case "respond":
      return s.rewritten ? "Added the refund total to the reply" : "Replied to the customer";
    default:
      return null;
  }
}
