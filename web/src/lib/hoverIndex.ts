/**
 * Which of `n` evenly spaced points the pointer is over, on a chart drawn
 * edge to edge.
 *
 * The obvious `round(offset / width × (n − 1))` cannot reach the last point
 * when there are more points than pixels: the pointer sits on whole pixels
 * and has left the box before `offset` reaches `width`, so its furthest
 * position maps a few points short. Five years of daily bars on a 475px
 * chart is nearly three points a pixel, and the newest days — the ones
 * looked at most — were drawn but could not be hovered (the axis said 12-07,
 * the tooltip stopped at 12-04).
 *
 * So the ends get a pixel each: anything within EDGE of the left edge is the
 * first point, within EDGE of the right edge the last, and the points are
 * spread over what is between. A whole pixel, not a fraction, because the
 * box itself rarely starts on one (left: 24.5px) — the pointer's nearest
 * position to an edge can be anywhere up to a pixel from it.
 */
const EDGE = 1;

/** 0 … 1 across the box, reaching exactly 0 and 1 a pixel inside each edge. */
export function hoverFraction(clientX: number, rect: { left: number; width: number }): number {
  const span = Math.max(1, rect.width - 2 * EDGE);
  return Math.max(0, Math.min(1, (clientX - rect.left - EDGE) / span));
}

export function hoverIndex(clientX: number, rect: { left: number; width: number }, n: number): number {
  if (n <= 1) return 0;
  return Math.round(hoverFraction(clientX, rect) * (n - 1));
}
