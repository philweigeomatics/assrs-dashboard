import { describe, expect, it } from "vitest";
import { hoverFraction, hoverIndex } from "./hoverIndex";

const rect = { left: 100, width: 600 };
const N = 1257;                       // five years of daily bars

describe("hoverIndex", () => {
  it("reaches the last point from the last pixel, with more points than pixels", () => {
    expect(hoverIndex(100 + 599, rect, N)).toBe(N - 1);
    // What the plain offset/width mapping gave there: three days short.
    expect(Math.round((599 / 600) * (N - 1))).toBe(N - 3);
  });

  it("reaches the first point from the first pixel", () => {
    expect(hoverIndex(100, rect, N)).toBe(0);
  });

  it("reaches both ends wherever the box sits between pixels", () => {
    // The pointer is on whole pixels; the box is not. Its nearest position to
    // an edge is the first whole pixel inside it, at any sub-pixel offset.
    for (const left of [24, 24.25, 24.5, 24.99]) {
      for (const width of [474.6, 475, 475.4]) {
        const r = { left, width };
        const first = Math.ceil(left), last = Math.ceil(left + width) - 1;
        expect(hoverIndex(first, r, N)).toBe(0);
        expect(hoverIndex(last, r, N)).toBe(N - 1);
      }
    }
  });

  it("stays in range outside the box and with nothing to index", () => {
    expect(hoverIndex(50, rect, 10)).toBe(0);
    expect(hoverIndex(900, rect, 10)).toBe(9);
    expect(hoverIndex(300, rect, 1)).toBe(0);
    expect(hoverIndex(300, { left: 100, width: 0 }, 5)).toBe(4);
  });

  it("maps the middle to the middle", () => {
    expect(hoverIndex(100 + 300, rect, 101)).toBe(50);
  });
});

describe("hoverFraction", () => {
  it("is 0 at the first pixel and 1 at the last", () => {
    expect(hoverFraction(100, rect)).toBe(0);
    expect(hoverFraction(699, rect)).toBe(1);
    expect(hoverFraction(2000, rect)).toBe(1);
  });
});
