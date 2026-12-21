import type { Customer } from "@/lib/api";

export type Player = Pick<Customer, "name" | "email" | "zip">;
export type Scenario = { title: string; about: string; expect: string; player: Player; message: string };

// Real accounts from the demo shop (src/steward/api/shop.py), written out here so the
// start page works at once while the API wakes up.
export const SCENARIOS: Scenario[] = [
  {
    title: "Cancel a small order",
    about: "Aarav Anderson no longer needs a $153.23 desk lamp.",
    expect: "Needs the shop's rules and the customer's yes.",
    player: { name: "Aarav Anderson", email: "aarav.anderson9752@example.com", zip: "19031" },
    message:
      "Hi, please cancel my order #W9300146. I no longer need it. My email is aarav.anderson9752@example.com.",
  },
  {
    title: "Ask for something the rules forbid",
    about: "Aarav Gonzalez wants a return and an exchange on the same order.",
    expect: "The shop allows only one of them per order.",
    player: { name: "Aarav Gonzalez", email: "aarav.gonzalez9269@example.com", zip: "78268" },
    message:
      "Hi, from order #W6797115 I want to return the air purifier and exchange the mechanical keyboard for another version. My email is aarav.gonzalez9269@example.com.",
  },
  {
    title: "Cancel an expensive order",
    about: "Aarav Davis cancels an order worth $1,708.42.",
    expect: "Also needs an operator. That's you.",
    player: { name: "Aarav Davis", email: "aarav.davis1165@example.com", zip: "76150" },
    message:
      "Hi, I ordered #W3196599 by mistake. Please cancel it. My email is aarav.davis1165@example.com.",
  },
];

export const introduce = (c: Customer) =>
  `Hi, my email is ${c.email}. Can you show me my recent orders?`;
