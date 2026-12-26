const BALANCED = 0.05; // Closer to zero than this is not called either way.

export const formatMood = (value) =>
  (value === null || value === undefined ? '—' : `${value > 0 ? '+' : ''}${value.toFixed(2)}`);

/** Average of each day and the days before it, skipping days without news. */
export function trailingAverage(values, days) {
  return values.map((_, i) => {
    const known = values.slice(Math.max(0, i - days + 1), i + 1).filter((v) => v !== null);
    return known.length ? known.reduce((a, b) => a + b, 0) / known.length : null;
  });
}

/** A day's mood in words. */
export function describeMood(value) {
  if (value === null || value === undefined) return { name: 'No headlines' };
  if (value > BALANCED) return { name: 'Bullish', tone: 'up' };
  if (value < -BALANCED) return { name: 'Bearish', tone: 'down' };
  return { name: 'Balanced' };
}

/** One headline's rating in words. */
export function describeRating(value) {
  if (value === null || value === undefined) return { name: 'Not rated' };
  if (value === 0) return { name: 'Neutral' };
  const strong = Math.abs(value) === 1 ? 'Very ' : '';
  return value > 0
    ? { name: strong ? 'Very bullish' : 'Bullish', tone: 'up' }
    : { name: strong ? 'Very bearish' : 'Bearish', tone: 'down' };
}
