"use client";

import { useId, useState } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";

/** The operator's signature: approve or deny, with an optional note for the agent. */
export function DecisionForm({ busy, onDecide }: { busy: boolean; onDecide: (approved: boolean, note: string) => void }) {
  const [note, setNote] = useState("");
  const id = useId();
  return (
    <div className="grid gap-2">
      <label htmlFor={id} className="text-sm">
        Note to the agent <span className="text-muted-foreground">(optional)</span>
      </label>
      <Textarea
        id={id}
        rows={2}
        maxLength={500}
        value={note}
        disabled={busy}
        onChange={(e) => setNote(e.target.value)}
      />
      <div className="grid grid-cols-2 gap-2">
        <Button size="lg" disabled={busy} onClick={() => onDecide(true, note)}>
          {busy ? "Sending…" : "Approve"}
        </Button>
        <Button size="lg" variant="outline" disabled={busy} onClick={() => onDecide(false, note)}>
          Deny
        </Button>
      </div>
    </div>
  );
}
