import { useState } from 'react';
import { ArrowDownRight, ArrowUpRight, ChartLine, Table2 } from 'lucide-react';
import { formatDate, formatPercent, formatPrice } from '../lib/format';
import { RANGES, rangeBounds } from '../lib/ranges';

function Change({ from, to, symbol, label }) {
  const up = to >= from;
  const Arrow = up ? ArrowUpRight : ArrowDownRight;
  return (
    <p className={`change ${up ? 'up' : 'down'}`}>
      <Arrow size={16} aria-hidden="true" />
      {up ? '+' : '-'}{formatPrice(Math.abs(to - from), symbol)} ({formatPercent(Math.abs(to / from - 1) * 100)})
      <span>{label}</span>
    </p>
  );
}

/**
 * One asset: price header, chart, and time-range controls.
 *
 * `children` draws the chart from { bounds, onBounds }.  `columns` are extra
 * table columns: { name, valueAt(index) }.
 */
export default function AssetView({ asset, data, loading, error, onRetry, toggles, columns = [], children, loadingText = 'Running the models…' }) {
  const [view, setView] = useState({ range: '3M', bounds: null });
  const [asTable, setAsTable] = useState(false);

  // While another asset loads, the old chart stays up (dimmed) without a price.
  const current = data?.ticker === asset.symbol ? data : null;
  const dates = data?.dates ?? [];
  const bounds = view.bounds && view.bounds.max < dates.length ? view.bounds : rangeBounds(dates, view.range ?? '3M');
  const onBounds = (next) => setView({ range: null, bounds: next });
  // "Past 3 months" would be wrong when the chart stops where the news data does.
  const label = (!data?.news_end && RANGES.find((r) => r.key === view.range)?.label)
    || `${formatDate(dates[bounds.min])} to ${formatDate(dates[bounds.max])}`;
  const latest = current?.actual_prices.at(-1);
  const priceText = formatPrice(latest, asset.symbol);
  const sign = priceText.match(/^[^\d—-]+/)?.[0] ?? '';

  const days = [];
  if (asTable) for (let i = bounds.max; i >= bounds.min; i -= 1) days.push(i);

  return (
    <section className="asset" aria-busy={loading}>
      <header className="asset-head">
        <span className="tile" aria-hidden="true">{asset.symbol[0]}</span>
        <div>
          <h1>{asset.name || asset.symbol}</h1>
          <p className="muted">{asset.symbol} · Daily close{current?.news_end && ` up to ${formatDate(current.news_end)}, where the news data ends`}</p>
        </div>
      </header>

      {current ? (
        <div className="price-block">
          <p className="price"><span>{sign}</span>{priceText.slice(sign.length)}</p>
          <Change
            from={current.actual_prices[bounds.min]}
            to={current.actual_prices[bounds.max]}
            symbol={asset.symbol}
            label={label}
          />
        </div>
      ) : (
        <div className="price-block" aria-hidden="true">
          {!error && <><p className="skeleton skeleton-price" /><p className="skeleton skeleton-change" /></>}
        </div>
      )}

      {error ? (
        <div className="chart-frame notice-frame">
          <p>{error}</p>
          <button type="button" className="btn" onClick={onRetry}>Try again</button>
        </div>
      ) : !data ? (
        <div className="chart-frame notice-frame"><p className="muted">{loadingText}</p></div>
      ) : asTable ? (
        <div className="table-frame">
          <table>
            <thead><tr><th>Date</th><th>Actual close</th>{columns.map((c) => <th key={c.name}>{c.name}</th>)}</tr></thead>
            <tbody>
              {days.map((i) => (
                <tr key={dates[i]}>
                  <td>{formatDate(dates[i])}</td>
                  <td>{formatPrice(data.actual_prices[i], data.ticker)}</td>
                  {columns.map((c) => <td key={c.name}>{c.valueAt(i)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className={loading ? 'dim' : undefined}>{children({ bounds, onBounds })}</div>
      )}

      <div className="chart-controls">
        <div className="pills" role="group" aria-label="Time range">
          {RANGES.map(({ key, label: name }) => (
            <button
              key={key}
              type="button"
              aria-pressed={view.range === key}
              title={`Show the ${name}`}
              onClick={() => setView({ range: key, bounds: null })}
            >
              {key}
            </button>
          ))}
        </div>
        <div className="pills">
          {toggles?.map(({ name, on, set }) => (
            <button key={name} type="button" aria-pressed={on} onClick={() => set(!on)}>{name}</button>
          ))}
          <button type="button" aria-pressed={asTable} onClick={() => setAsTable(!asTable)}>
            {asTable ? <ChartLine size={16} aria-hidden="true" /> : <Table2 size={16} aria-hidden="true" />}
            {asTable ? 'Chart' : 'Table'}
          </button>
        </div>
      </div>
    </section>
  );
}
