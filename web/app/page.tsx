"use client";

import { useEffect, useState } from "react";
import { Conversation } from "@/components/conversation";
import { Start } from "@/components/start";
import { type Customer, getCustomers } from "@/lib/api";
import type { Player } from "@/lib/scenarios";

export default function Page() {
  const [customers, setCustomers] = useState<Customer[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [session, setSession] = useState<{ player: Player; opening: string } | null>(null);

  // Loading the list also wakes the API, so the first reply comes sooner.
  useEffect(() => {
    getCustomers()
      .then(setCustomers)
      .catch(() => setError("Reload the page to try again; the examples above still work."));
  }, []);

  if (session) {
    return <Conversation {...session} onLeave={() => setSession(null)} />;
  }
  return (
    <Start
      customers={customers}
      error={error}
      onStart={(player, opening) => {
        setSession({ player, opening });
        window.scrollTo(0, 0);
      }}
    />
  );
}
