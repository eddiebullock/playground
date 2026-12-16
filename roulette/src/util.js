// Small checks shared by the games.

/** A refusal to show the player, as opposed to a bug. */
export class GameError extends Error {}

export const MAX_CHIPS = 10_000_000;

export const sum = (values) => values.reduce((a, b) => a + b, 0);

export function cleanText(value, max) {
  return String(value ?? '')
    .replace(/[\u0000-\u001f\u007f<>]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, max);
}

export function toInt(value) {
  const n = Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : NaN;
}

export function intIn(value, lo, hi, what) {
  const n = toInt(value);
  if (!(n >= lo && n <= hi)) throw new GameError(`${what} must be between ${lo} and ${hi}.`);
  return n;
}
