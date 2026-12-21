import { readFileSync } from "node:fs";
import path from "node:path";
import type { Discovery } from "@/lib/discovery";

/** Read at build time; null until `steward-eval discover` and `export-web` have run. */
export function loadDiscovery(): Discovery | null {
  try {
    return JSON.parse(readFileSync(path.join(process.cwd(), "lib/data/discovery.json"), "utf8"));
  } catch {
    return null;
  }
}
