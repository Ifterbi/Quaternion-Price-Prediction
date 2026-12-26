export const RANGES = [
  { key: '1M', months: 1, label: 'past month' },
  { key: '3M', months: 3, label: 'past 3 months' },
  { key: '6M', months: 6, label: 'past 6 months' },
  { key: '1Y', months: 12, label: 'past year' },
  { key: 'MAX', months: null, label: 'whole period' },
];

/** First and last chart index covered by a preset range. */
export function rangeBounds(dates, key) {
  const last = dates.length - 1;
  const months = RANGES.find((r) => r.key === key)?.months;
  if (!months || last < 0) return { min: 0, max: Math.max(last, 0) };
  const from = new Date(`${dates[last].slice(0, 10)}T00:00Z`);
  from.setUTCMonth(from.getUTCMonth() - months);
  const start = from.toISOString().slice(0, 10);
  return { min: Math.max(0, dates.findIndex((d) => d.slice(0, 10) >= start)), max: last };
}
