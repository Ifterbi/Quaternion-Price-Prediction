const CURRENCY_SIGNS = { USD: '$', GBP: '£', EUR: '€', JPY: '¥' };

// Yahoo symbols: crypto and FX end in the currency (BTC-USD), US shares have no
// suffix (AAPL), and other exchanges use a dot (VOD.L), whose currency varies.
export function currencySign(symbol = '') {
  const pair = symbol.match(/-([A-Z]{3})$/);
  if (pair) return CURRENCY_SIGNS[pair[1]] ?? '';
  return /[.=^]/.test(symbol) ? '' : '$';
}

export function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  const size = Math.abs(value);
  const digits = size >= 1 || size === 0 ? 2 : size >= 0.01 ? 4 : 8;
  return value.toLocaleString('en-GB', { minimumFractionDigits: 2, maximumFractionDigits: digits });
}

export function formatPrice(value, symbol) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return `${value < 0 ? '-' : ''}${currencySign(symbol)}${formatNumber(Math.abs(value))}`;
}

export const formatPercent = (value, digits = 2) =>
  value === null || value === undefined ? '—' : `${value.toFixed(digits)}%`;

// The API sends "2026-12-24 00:00"; daily candles have no meaningful time.
export function formatDate(text, options = { day: 'numeric', month: 'short', year: 'numeric' }) {
  if (!text) return '—';
  const [day, time] = text.split(' ');
  const label = new Date(`${day}T00:00`).toLocaleDateString('en-GB', options);
  return time && time !== '00:00' ? `${label}, ${time}` : label;
}

export const modelLabel = (filename = '') => filename.replace(/\.keras$/, '');

export const errorText = (err) => {
  const body = err.response?.data;
  const detail = typeof body?.detail === 'string' ? body.detail : null;
  return body?.error || detail || err.message;
};
