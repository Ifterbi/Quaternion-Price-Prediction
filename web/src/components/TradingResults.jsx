import { formatDate, formatPercent, formatPrice } from '../lib/format';

/** What trading an oscillator would have earned, next to buying once and holding. */
export default function TradingResults({ data, verdict, closes }) {
  const { positions, results, dates, actual_prices: prices, ticker } = data;
  const now = positions.at(-1);
  let opened = positions.length - 1;
  while (opened > 0 && positions[opened - 1] === now) opened -= 1;
  const rows = [
    ['Buy and sell short', results.both],
    ['Buy, then go to cash', results.long],
    ['Just holding', results.hold],
  ];

  return (
    <>
      <p className="notice warn">{verdict}</p>
      <p className="trade-now">
        {now === 0 ? 'No trade is open.' : `Open trade: ${now > 0 ? 'bought' : 'sold'} on ${formatDate(dates[opened])} at ${formatPrice(prices[opened], ticker)}.`} {closes}
      </p>
      <table className="results">
        <thead><tr><th>If you had traded it</th><th>A year</th><th>Worst fall</th></tr></thead>
        <tbody>
          {rows.map(([name, r]) => (
            <tr key={name}><td>{name}</td><td>{formatPercent(r.yearly_return, 1)}</td><td>{formatPercent(r.worst_fall, 0)}</td></tr>
          ))}
        </tbody>
      </table>
      <p className="muted">
        Since {formatDate(dates[0])}, on days the networks never saw, with a 0.1% cost per switch.
        {' '}{formatPercent(results.both['winning_%'], 0)} of {results.both.trades} trades made money.
      </p>
    </>
  );
}
