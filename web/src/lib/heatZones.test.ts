import { describe, expect, it } from "vitest";
import type { EtfRow } from "./types";
import { crossings, inZone, movers, place, zoneOf } from "./heatZones";

const row = (ticker: string, rank: number | null, then1m: number | null = null): EtfRow => ({
  ticker, name: ticker, stretch_rank: rank,
  stretch_then: { "1w": null, "1m": then1m == null ? null : { rank: then1m, d200: 0 }, "3m": null },
} as unknown as EtfRow);

describe("zoneOf", () => {
  it("cuts at the lines the chart draws: 10, 50 and 90", () => {
    expect([0, 10, 11, 49, 50, 89, 90, 100].map(zoneOf))
      .toEqual(["cold", "cold", "cool", "cool", "warm", "warm", "hot", "hot"]);
  });

  it("has no zone without a rank", () => {
    expect(zoneOf(null)).toBeNull();
    expect(zoneOf(undefined)).toBeNull();
  });
});

describe("place", () => {
  const rows = [row("A", 95, 40), row("B", 5, 60), row("C", 30, 30), row("Y", null), row("D", 70)];
  const { placed, unranked } = place(rows, "1m");

  it("keeps an index with too little history apart, not in a zone", () => {
    expect(unranked.map((r) => r.ticker)).toEqual(["Y"]);
    expect(placed).toHaveLength(4);
  });

  it("says how far and how many zones each has moved", () => {
    const by = Object.fromEntries(placed.map((p) => [p.row.ticker, p]));
    expect(by.A).toMatchObject({ zone: "hot", thenZone: "cool", delta: 55, steps: 2 });
    expect(by.B).toMatchObject({ zone: "cold", thenZone: "warm", delta: -55, steps: -2 });
    expect(by.C).toMatchObject({ zone: "cool", delta: 0, steps: 0 });
    // No reading a month ago: placed today, with no move claimed.
    expect(by.D).toMatchObject({ zone: "warm", thenRank: null, delta: null, steps: 0 });
  });

  it("lists a zone with its extreme at the top", () => {
    const more = place([row("A", 60), row("B", 85), row("C", 51), row("X", 8), row("Y", 1), row("Z", 30), row("W", 12)], "1m").placed;
    expect(inZone(more, "warm").map((p) => p.row.ticker)).toEqual(["B", "A", "C"]);   // hottest first
    expect(inZone(more, "cold").map((p) => p.row.ticker)).toEqual(["Y", "X"]);        // coldest first
    expect(inZone(more, "cool").map((p) => p.row.ticker)).toEqual(["W", "Z"]);
  });

  it("ranks the movers by how far they moved, and leaves the unmoved out", () => {
    const m = movers(placed);
    expect(m.up.map((p) => p.row.ticker)).toEqual(["A"]);
    expect(m.down.map((p) => p.row.ticker)).toEqual(["B"]);
    expect(crossings(placed)).toEqual({ hotter: 1, colder: 1 });
  });

  it("uses the lookback asked for", () => {
    expect(place(rows, "3m").placed.every((p) => p.delta == null)).toBe(true);
  });
});
