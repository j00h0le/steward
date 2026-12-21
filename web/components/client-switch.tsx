"use client";

import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { CLIENTS, type ClientName } from "@/lib/clients";

/** Flip between client #1 and client #2: same agent, different config and rules. */
export function ClientSwitch({ value, onChange }: { value: ClientName; onChange: (c: ClientName) => void }) {
  return (
    <Tabs value={value} onValueChange={(v) => onChange(v as ClientName)}>
      <TabsList aria-label="Which business the agent works for">
        {Object.values(CLIENTS).map((c) => (
          <TabsTrigger key={c.name} value={c.name}>
            {c.label}
          </TabsTrigger>
        ))}
      </TabsList>
    </Tabs>
  );
}
