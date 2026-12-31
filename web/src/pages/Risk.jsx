import { useMemo } from 'react';
import { useOutletContext } from 'react-router-dom';
import AssetView from '../components/AssetView';
import PriceChart from '../components/PriceChart';
import useApi from '../hooks/useApi';
import { MODEL_COLORS } from '../lib/chart';
import { formatDate, formatPercent, formatPrice } from '../lib/format';

const AVERAGE = '200-day average';

function describeMove(ratio) {
  if (ratio >= 1.15) return `Expect bigger moves than usual the next day: about ${ratio.toFixed(1)} times the normal size.`;
  if (ratio <= 0.85) return `Expect smaller moves than usual the next day: about ${ratio.toFixed(1)} times the normal size.`;
  return 'Expect moves of about the usual size the next day.';
}

export default function Risk() {
  const { asset } = useOutletContext();
  const { data, error, loading, retry } = useApi(`/api/risk?ticker=${encodeURIComponent(asset.symbol)}`);
  const lines = useMemo(() => (data ? [{ name: AVERAGE, color: MODEL_COLORS[0], prices: data.average }] : []), [data]);
  const zones = useMemo(() => data?.positions.map((p) => (p ? 'buy' : 'hold')), [data]);

  const current = data?.ticker === asset.symbol ? data : null;
  const holding = current?.positions.at(-1) === 1;
  const price = (value) => formatPrice(value, data.ticker);

  return (
    <div className="split">
      <AssetView
        asset={asset}
        data={data}
        loading={loading}
        loadingText="Working out the risk…"
        error={error}
        onRetry={retry}
        columns={data ? [
          { name: 'Likely low', valueAt: (i) => price(data.range.low[i]) },
          { name: 'Likely high', valueAt: (i) => price(data.range.high[i]) },
          { name: AVERAGE, valueAt: (i) => price(data.average[i]) },
          { name: 'Trend rule', valueAt: (i) => (data.positions[i] ? 'Hold' : 'Cash') },
        ] : []}
      >
        {(view) => (
          <>
            <div className="chart-frame">
              <PriceChart data={data} lines={lines} zones={zones} bands={data.range} bandName="Likely" {...view} />
            </div>
            <ul className="legend">
              <li><span className="swatch swatch-band" />Likely range, set the day before</li>
              <li><span className="swatch swatch-line" style={{ borderColor: MODEL_COLORS[0] }} />{AVERAGE}</li>
              <li><span className="swatch swatch-buy" />Trend rule holds</li>
            </ul>
          </>
        )}
      </AssetView>

      {current && (
        <aside className="panel">
          <section className="signal-card">
            <h2>Likely range</h2>
            <p className="muted">From the close on {formatDate(current.dates.at(-1))}</p>
            <table className="results">
              <thead><tr><th>Next</th><th>Low</th><th>High</th></tr></thead>
              <tbody>
                {[['Day', current.ahead.day], ['Week', current.ahead.week]].map(([name, r]) => (
                  <tr key={name}><td>{name}</td><td>{price(r.low)}</td><td>{price(r.high)}</td></tr>
                ))}
              </tbody>
            </table>
            <p>{describeMove(current.against_usual)}</p>
            <p className="muted">
              In the past, the price stayed inside {formatPercent(current.ahead.day.inside, 0)} of the time for a day
              and {formatPercent(current.ahead.week.inside, 0)} for a week. When it left, it sometimes went much further.
              The range doesn’t say which way the price will go.
            </p>
          </section>
          <h2>Trend rule</h2>
          <p className={`signal-now ${holding ? 'up' : ''}`}>{holding ? 'Hold' : 'Cash'}</p>
          <p>The close is {holding ? 'above' : 'below'} its {AVERAGE} of {price(current.average.at(-1))}.</p>
          <table className="results">
            <thead><tr><th>Since {formatDate(current.dates[0])}</th><th>A year</th><th>Worst fall</th></tr></thead>
            <tbody>
              {[['Trend rule', current.results.rule], ['Just holding', current.results.hold]].map(([name, r]) => (
                <tr key={name}><td>{name}</td><td>{formatPercent(r.yearly_return, 1)}</td><td>{formatPercent(r.worst_fall, 0)}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="muted">
            After a 0.1% cost per switch, with no interest on cash. The rule limits losses rather than raising returns.
            In testing it did that on stock funds, but not reliably on coins.
          </p>
        </aside>
      )}
    </div>
  );
}
