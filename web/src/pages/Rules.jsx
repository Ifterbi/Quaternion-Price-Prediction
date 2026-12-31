import { useMemo, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import AssetView from '../components/AssetView';
import PriceChart from '../components/PriceChart';
import Stats from '../components/Stats';
import useApi from '../hooks/useApi';
import { MODEL_COLORS } from '../lib/chart';
import { formatDate, formatPercent, formatPrice } from '../lib/format';

const STATES = {
  1: { name: 'Holding', tone: 'up', zone: 'buy' },
  0: { name: 'In cash', tone: undefined, zone: 'hold' },
  '-1': { name: 'Betting on a fall', tone: 'down', zone: 'sell' },
};

export default function Rules() {
  const { asset } = useOutletContext();
  const [picked, setPicked] = useState('trend_10m');
  const { data, error, loading, retry } = useApi(`/api/rules?ticker=${encodeURIComponent(asset.symbol)}`);

  const rule = data?.rules.find((r) => r.key === picked);
  const lines = useMemo(() => (rule?.lines ?? []).map((l, i) => ({ ...l, color: MODEL_COLORS[i] })), [rule]);
  const zones = useMemo(() => rule?.positions.map((p) => STATES[p].zone), [rule]);

  const current = data?.ticker === asset.symbol ? data : null;
  const now = current && STATES[rule.positions.at(-1)];
  const holding = current?.rules.filter((r) => r.positions.at(-1) === 1).length;

  return (
    <div className="split">
      <AssetView
        asset={asset}
        data={data}
        loading={loading}
        loadingText="Working out the rules…"
        error={error}
        onRetry={retry}
        columns={rule ? [
          { name: rule.name, valueAt: (i) => STATES[rule.positions[i]].name },
          ...lines.map((l) => ({ name: l.name, valueAt: (i) => formatPrice(l.prices[i], data.ticker) })),
        ] : []}
      >
        {(view) => (
          <>
            <div className="chart-frame">
              <PriceChart data={data} lines={lines} zones={zones} {...view} />
            </div>
            <ul className="legend">
              <li><span className="swatch swatch-buy" />Holding</li>
              {rule.positions.includes(-1) && <li><span className="swatch swatch-sell" />Betting on a fall</li>}
              {lines.map((l) => <li key={l.name}><span className="swatch swatch-line" style={{ borderColor: l.color }} />{l.name}</li>)}
            </ul>
          </>
        )}
      </AssetView>

      <aside className="panel">
        {current && (
          <section className="signal-card">
            <p className="muted">{rule.name} on {formatDate(current.dates.at(-1))}</p>
            <p className={`signal-now ${now.tone ?? ''}`}>{now.name}</p>
            <p>{rule.reading}</p>
            <p className="muted">{rule.evidence}</p>
            <Stats items={[
              { label: 'Yearly return', value: formatPercent(rule.figures.yearly_return, 1) },
              { label: 'Worst fall', value: formatPercent(rule.figures.worst_fall, 1) },
              { label: 'Time invested', value: formatPercent(rule.figures.invested, 0) },
              { label: 'Just holding', value: formatPercent(current.holding.yearly_return, 1) },
              { label: 'Its worst fall', value: formatPercent(current.holding.worst_fall, 1) },
            ]} />
            <p className="muted">Since {formatDate(current.dates[0])}, with a 0.1% cost per switch.</p>
          </section>
        )}
        <h2>Rules</h2>
        <p className="muted">
          {current && `${holding} of ${current.rules.length} are holding now. `}
          In testing, none reliably beat just holding. The 200-day average made the worst falls
          of stock funds smaller, for a lower return.
        </p>
        <ul className="rows rows-pick">
          {current?.rules.map((r) => {
            const state = STATES[r.positions.at(-1)];
            return (
              <li key={r.key}>
                <button type="button" className="row" aria-pressed={r.key === picked} onClick={() => setPicked(r.key)}>
                  <span className="row-text">
                    <strong>{r.name}</strong>
                    <small className={state.tone}>{state.name}</small>
                  </span>
                  <span className="row-value">
                    <strong>{formatPercent(r.figures.yearly_return, 1)}</strong>
                    <small>a year</small>
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </aside>
    </div>
  );
}
