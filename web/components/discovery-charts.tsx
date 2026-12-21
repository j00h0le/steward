"use client";

import { Bar, BarChart, CartesianGrid, Cell, LabelList, Scatter, ScatterChart, XAxis, YAxis, ZAxis } from "recharts";
import {
  type ChartConfig,
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import { type Cluster, type Coverage, COVERAGE_COLORS, COVERAGE_LABELS } from "@/lib/discovery";

const config = Object.fromEntries(
  (Object.keys(COVERAGE_LABELS) as Coverage[]).map((k) => [k, { label: COVERAGE_LABELS[k], color: COVERAGE_COLORS[k] }]),
) satisfies ChartConfig;

export function ClusterMap({ points, clusters }: { points: { x: number; y: number; c: number }[]; clusters: Cluster[] }) {
  const byId = new Map(clusters.map((c) => [c.id, c]));
  const series = (Object.keys(COVERAGE_LABELS) as Coverage[]).map((coverage) => ({
    coverage,
    data: points
      .filter((p) => byId.get(p.c)?.coverage === coverage)
      .map((p) => ({ ...p, name: byId.get(p.c)?.name_en ?? "", ko: byId.get(p.c)?.name_ko ?? "" })),
  }));
  return (
    <ChartContainer config={config} className="aspect-square w-full sm:aspect-[16/10]">
      <ScatterChart margin={{ top: 8, right: 8, bottom: 8, left: 8 }}>
        <XAxis type="number" dataKey="x" hide />
        <YAxis type="number" dataKey="y" hide />
        <ZAxis range={[28, 28]} />
        <ChartTooltip
          cursor={false}
          content={
            <ChartTooltipContent
              hideIndicator
              labelFormatter={() => null}
              formatter={(_v, _n, item) => (
                <span>
                  {(item.payload as { name: string }).name}
                  <span className="block text-muted-foreground">{(item.payload as { ko: string }).ko}</span>
                </span>
              )}
            />
          }
        />
        <ChartLegend content={<ChartLegendContent />} />
        {series.map((s) => (
          <Scatter
            key={s.coverage}
            name={s.coverage}
            data={s.data}
            fill={`var(--color-${s.coverage})`}
            fillOpacity={0.75}
            stroke="#fff"
            strokeWidth={1}
            isAnimationActive={false}
          />
        ))}
      </ScatterChart>
    </ChartContainer>
  );
}

export function ShareBars({ clusters }: { clusters: Cluster[] }) {
  const data = clusters.map((c) => ({ ...c, pct: Math.round(c.share * 1000) / 10 }));
  return (
    <ChartContainer config={config} className="aspect-auto w-full" style={{ height: 28 * data.length + 40 }}>
      <BarChart data={data} layout="vertical" margin={{ left: 0, right: 48 }} barCategoryGap={2}>
        <CartesianGrid horizontal={false} strokeOpacity={0.5} />
        <XAxis type="number" tickFormatter={(v) => `${v}%`} tickLine={false} axisLine={false} />
        <YAxis type="category" dataKey="name_en" width={200} tickLine={false} axisLine={false} interval={0} />
        <ChartTooltip
          cursor={{ fillOpacity: 0.06 }}
          content={
            <ChartTooltipContent
              hideIndicator
              formatter={(_v, _n, item) => {
                const c = item.payload as Cluster & { pct: number };
                return (
                  <span>
                    {c.name_ko} · {c.pct}% · {c.size} messages
                    <span className="block text-muted-foreground">{COVERAGE_LABELS[c.coverage]}</span>
                  </span>
                );
              }}
            />
          }
        />
        <Bar dataKey="pct" radius={[0, 4, 4, 0]} maxBarSize={20}>
          {data.map((c) => (
            <Cell key={c.id} fill={COVERAGE_COLORS[c.coverage]} />
          ))}
          <LabelList dataKey="pct" position="right" formatter={(v) => `${v}%`} className="fill-foreground text-xs" />
        </Bar>
      </BarChart>
    </ChartContainer>
  );
}
