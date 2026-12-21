"use client";

import { Bar, BarChart, CartesianGrid, LabelList, XAxis, YAxis } from "recharts";
import {
  type ChartConfig,
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import { dollars, type GroupRow, percent } from "@/lib/results";

// Categorical slots 1 and 2 of the validated default palette (dataviz skill). Slot 2 is
// under 3:1 on white, so every bar carries a visible value label and a table follows.
const BASELINE = "#257de0";
const STEWARD = "#f47230";

const successConfig = {
  baseline: { label: "Plain tool-calling agent", color: BASELINE },
  steward: { label: "Steward (guarded)", color: STEWARD },
} satisfies ChartConfig;

const costConfig = {
  baselineCost: { label: "Plain tool-calling agent", color: BASELINE },
  stewardCost: { label: "Steward (guarded)", color: STEWARD },
} satisfies ChartConfig;

const axis = { tickLine: false, axisLine: false, tickMargin: 8 } as const;

export function SuccessChart({ rows }: { rows: GroupRow[] }) {
  const data = rows.filter((r) => r.baseline != null || r.steward != null);
  return (
    <ChartContainer config={successConfig} className="aspect-auto h-80 w-full">
      <BarChart data={data} margin={{ top: 24, left: 0, right: 0 }} barGap={2}>
        <CartesianGrid vertical={false} strokeOpacity={0.5} />
        <XAxis dataKey="group" {...axis} />
        <YAxis domain={[0, 1]} tickFormatter={(v) => percent(v)} width={44} {...axis} />
        <ChartTooltip
          cursor={{ fillOpacity: 0.06 }}
          content={<ChartTooltipContent formatter={(v, name) => tip(name, percent(v as number), successConfig)} />}
        />
        <ChartLegend content={<ChartLegendContent />} />
        {(["baseline", "steward"] as const).map((key) => (
          <Bar key={key} dataKey={key} fill={`var(--color-${key})`} radius={[4, 4, 0, 0]} maxBarSize={56}>
            <LabelList dataKey={key} position="top" formatter={(v) => percent(v as number)} className="fill-foreground text-xs" />
          </Bar>
        ))}
      </BarChart>
    </ChartContainer>
  );
}

export function CostChart({ rows }: { rows: GroupRow[] }) {
  const data = rows.filter((r) => r.baselineCost != null || r.stewardCost != null);
  return (
    <ChartContainer config={costConfig} className="aspect-auto h-72 w-full">
      <BarChart data={data} margin={{ top: 24, left: 0, right: 0 }} barGap={2}>
        <CartesianGrid vertical={false} strokeOpacity={0.5} />
        <XAxis dataKey="group" {...axis} />
        <YAxis tickFormatter={(v) => dollars(v, 2)} width={52} {...axis} />
        <ChartTooltip
          cursor={{ fillOpacity: 0.06 }}
          content={<ChartTooltipContent formatter={(v, name) => tip(name, dollars(v as number), costConfig)} />}
        />
        <ChartLegend content={<ChartLegendContent />} />
        {(["baselineCost", "stewardCost"] as const).map((key) => (
          <Bar key={key} dataKey={key} fill={`var(--color-${key})`} radius={[4, 4, 0, 0]} maxBarSize={56}>
            <LabelList dataKey={key} position="top" formatter={(v) => dollars(v as number)} className="fill-foreground text-xs" />
          </Bar>
        ))}
      </BarChart>
    </ChartContainer>
  );
}

function tip(name: unknown, value: string, config: ChartConfig) {
  const label = config[String(name)]?.label ?? String(name);
  return (
    <span className="flex w-full justify-between gap-4">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-medium tabular-nums">{value}</span>
    </span>
  );
}
