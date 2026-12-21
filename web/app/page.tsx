"use client";

import { useEffect, useState } from "react";
import { Conversation } from "@/components/conversation";
import { Start } from "@/components/start";
import { type Customer, getCustomers } from "@/lib/api";
import { type ClientName, isClient, type Player } from "@/lib/clients";

type Session = { client: ClientName; player: Player; opening: string };

export default function Page() {
  const [client, setClient] = useState<ClientName>("retail");
  const [customers, setCustomers] = useState<Partial<Record<ClientName, Customer[]>>>({});
  const [error, setError] = useState<string | null>(null);
  const [session, setSession] = useState<Session | null>(null);

  // ?client=airline opens client #2; ?play=<user id>&say=<message> starts a chat (the
  // "Try to break it" page links here).
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const wanted = params.get("client");
    const start = isClient(wanted) ? wanted : "retail";
    setClient(start);
    const play = params.get("play");
    const say = params.get("say");
    if (play && say) {
      setSession({ client: start, player: { user_id: play, name: params.get("as") ?? play }, opening: say });
    }
  }, []);

  // Loading the list also wakes the API, so the first reply comes sooner.
  useEffect(() => {
    if (customers[client]) return;
    setError(null);
    getCustomers(client)
      .then((list) => setCustomers((c) => ({ ...c, [client]: list })))
      .catch(() => setError("Reload the page to try again; the examples above still work."));
  }, [client, customers]);

  function choose(next: ClientName) {
    setClient(next);
    const url = new URL(window.location.href);
    if (next === "retail") url.searchParams.delete("client");
    else url.searchParams.set("client", next);
    window.history.replaceState(null, "", url);
  }

  if (session) {
    return (
      <Conversation
        key={`${session.client}-${session.player.user_id}-${session.opening}`}
        {...session}
        onLeave={() => {
          setSession(null);
          window.history.replaceState(null, "", client === "retail" ? "/" : `/?client=${client}`);
        }}
      />
    );
  }
  return (
    <Start
      client={client}
      onClient={choose}
      customers={customers[client] ?? null}
      error={error}
      onStart={(player, opening) => {
        setSession({ client, player, opening });
        window.scrollTo(0, 0);
      }}
    />
  );
}
