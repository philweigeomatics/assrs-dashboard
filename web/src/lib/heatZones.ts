/**
 * 冷热分区 — every index on the board sorted into the four bands its own
 * chart draws: below its 10th percentile (the blue line), up to its median
 * (the grey line), up to its 90th (the amber line), and above that.
 *
 * The percentile is where today's distance from the 200-day sits in the
 * index's OWN history, so a zone means "cold for itself", not "below the
 * others": +15% is ordinary for semiconductors and extreme for utilities.
 * The same cut-offs as the board's 超跌 / 过热 badges.
 */

import type { EtfRow } from "./types";

export type Zone = "cold" | "cool" | "warm" | "hot";
export type Lookback = "1w" | "1m" | "3m";

export const ZONES: { id: Zone; label: string; range: string; line: string; color: string }[] = [
  { id: "cold", label: "极冷", range: "10 分位以下", line: "蓝线以下", color: "#0062cc" },
  { id: "cool", label: "偏冷", range: "10–50 分位", line: "蓝线到中位线", color: "#5b8fc7" },
  { id: "warm", label: "偏热", range: "50–90 分位", line: "中位线到橙线", color: "#c98a4b" },
  { id: "hot", label: "过热", range: "90 分位以上", line: "橙线以上", color: "#b45309" },
];

export const LOOKBACKS: { id: Lookback; label: string }[] = [
  { id: "1w", label: "1 周前" }, { id: "1m", label: "1 个月前" }, { id: "3m", label: "3 个月前" },
];

const ORDER: Record<Zone, number> = { cold: 0, cool: 1, warm: 2, hot: 3 };

export function zoneOf(rank: number | null | undefined): Zone | null {
  if (rank == null || !Number.isFinite(rank)) return null;
  return rank <= 10 ? "cold" : rank < 50 ? "cool" : rank < 90 ? "warm" : "hot";
}

export type Placed = {
  row: EtfRow; zone: Zone; rank: number;
  /** Where it stood at the lookback, when known. */
  thenRank: number | null; thenZone: Zone | null;
  /** Percentile points moved since; positive is heating up. */
  delta: number | null;
  /** Zones moved since: +1 one zone hotter, −2 two colder. */
  steps: number;
};

export function place(rows: EtfRow[], lookback: Lookback): { placed: Placed[]; unranked: EtfRow[] } {
  const placed: Placed[] = [], unranked: EtfRow[] = [];
  for (const row of rows) {
    const zone = zoneOf(row.stretch_rank);
    if (zone == null) { unranked.push(row); continue; }
    const rank = row.stretch_rank as number;
    const thenRank = row.stretch_then?.[lookback]?.rank ?? null;
    const thenZone = zoneOf(thenRank);
    placed.push({
      row, zone, rank, thenRank, thenZone,
      delta: thenRank == null ? null : rank - thenRank,
      steps: thenZone == null ? 0 : ORDER[zone] - ORDER[thenZone],
    });
  }
  return { placed, unranked };
}

/**
 * The zone's members with the extreme at the top: coldest first on the cold
 * side of the median, hottest first on the hot side — what you are looking
 * for in a column is the far end of it.
 */
export function inZone(placed: Placed[], zone: Zone): Placed[] {
  const coldSide = ORDER[zone] < 2;
  return placed.filter((p) => p.zone === zone)
    .sort((a, b) => (coldSide ? a.rank - b.rank : b.rank - a.rank) || a.row.name.localeCompare(b.row.name));
}

/** The biggest moves since the lookback: heating up, and cooling down. */
export function movers(placed: Placed[], n = 5): { up: Placed[]; down: Placed[] } {
  const known = placed.filter((p) => p.delta != null);
  return {
    up: known.filter((p) => p.delta! > 0).sort((a, b) => b.delta! - a.delta!).slice(0, n),
    down: known.filter((p) => p.delta! < 0).sort((a, b) => a.delta! - b.delta!).slice(0, n),
  };
}

/** How many changed zone since the lookback, each way. */
export function crossings(placed: Placed[]): { hotter: number; colder: number } {
  return { hotter: placed.filter((p) => p.steps > 0).length, colder: placed.filter((p) => p.steps < 0).length };
}
