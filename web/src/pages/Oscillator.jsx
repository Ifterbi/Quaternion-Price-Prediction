import { useMemo, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { Activity } from 'lucide-react';
import AssetView from '../components/AssetView';
import PriceChart from '../components/PriceChart';
import SignalChart from '../components/SignalChart';
import TradingResults from '../components/TradingResults';
import ZoneLegend from '../components/ZoneLegend';
import useApi from '../hooks/useApi';
import useModels, { defaultModel } from '../hooks/useModels';
import usePredictions from '../hooks/usePredictions';
import { formatDate, formatPercent, modelLabel } from '../lib/format';
import { readSignals } from '../lib/signals';

// Built in, so they aren't among the saved model files.
const BUILT_IN = {
  'Momentum and anomalies': {
    path: '/api/anomaly_oscillator',
    covers: '7 coins and 6 US funds',
    verdict: (symbol) => (symbol.endsWith('-USD')
      ? 'In testing, buying and going to cash on seven coins together earned about as much as holding, with less than half the worst fall. Most of the profit came in 2021, so it could still be luck.'
      : 'In testing on six funds, these signals did no better than luck and earned less than just holding.'),
    closes: 'A trade closes five days after its last signal.',
  },
  'Eight-rule biquaternion': {
    path: '/api/rules_oscillator',
    covers: 'Bitcoin and SPY only',
    verdict: () => 'In testing, these signals did no better than luck and earned less than just holding.',
  },
};

const ZONES = {
  buy: { name: 'Buy', tone: 'up' },
  hold: { name: 'Hold', tone: undefined },
  sell: { name: 'Sell', tone: 'down' },
};

export default function Oscillator() {
  const { asset } = useOutletContext();
  const { oscillators, active, loading: loadingModels, error: modelsError } = useModels();
  const [picked, setPicked] = useState(null);
  const selected = picked ?? defaultModel(oscillators, active.oscillator);
  const builtIn = BUILT_IN[selected];
  const trained = usePredictions({
    ticker: asset.symbol, oscillator: selected, enabled: Boolean(selected) && !builtIn,
  });
  const fixed = useApi(builtIn ? `${builtIn.path}?ticker=${encodeURIComponent(asset.symbol)}` : null);
  const { data, error, loading, retry } = builtIn ? fixed : trained;

  const signal = useMemo(() => data && readSignals(data.signals, data.dates.length), [data]);
  const current = data?.ticker === asset.symbol ? data : null;
  const latest = current && signal ? ZONES[signal.zones.at(-1)] : null;
  const count = (zone) => signal.zones.filter((z) => z === zone).length;

  // Its trades stay open between signals, so the price shows those, not the zones.
  const trades = useMemo(() => data?.positions?.map((p) => (p > 0 ? 'buy' : p < 0 ? 'sell' : 'hold')), [data]);

  const noModels = !loadingModels && !builtIn && oscillators.length === 0;
  const problem = (builtIn ? null : modelsError) ?? error ?? (noModels ? 'No oscillators yet. Train one on the Train page.' : null);

  return (
    <div className="split">
      <AssetView
        asset={asset}
        data={data}
        loading={loading}
        error={problem}
        onRetry={retry}
        columns={signal ? [
          { name: 'Signal', valueAt: (i) => signal.values[i]?.toFixed(2) ?? '—' },
          { name: 'Zone', valueAt: (i) => ZONES[signal.zones[i]]?.name ?? '—' },
          ...(data.anomaly ? [{ name: 'Unusual', valueAt: (i) => `${data.anomaly[i].toFixed(0)}%` }] : []),
          ...(data.expected_move ? [{ name: 'Expected move', valueAt: (i) => `±${formatPercent(data.expected_move[i], 1)}` }] : []),
          ...(trades ? [{ name: 'Open trade', valueAt: (i) => ZONES[trades[i]].name }] : []),
        ] : []}
      >
        {(view) => (
          <>
            <div className="chart-frame chart-frame-upper">
              <PriceChart data={data} zones={trades ?? signal?.zones} showDates={!signal} {...view} />
            </div>
            {signal ? (
              <>
                <div className="pane-title">
                  <h2>Oscillator signal</h2>
                  <ZoneLegend />
                </div>
                <div className="chart-frame chart-frame-lower">
                  <SignalChart dates={data.dates} signal={signal} {...view} />
                </div>
              </>
            ) : (
              <p className="notice warn">
                {data.oscillator_error ? `This oscillator could not run: ${data.oscillator_error}` : 'This oscillator returned no signals.'}
              </p>
            )}
          </>
        )}
      </AssetView>

      <aside className="panel">
        {latest && (
          <section className="signal-card">
            <p className="muted">Signal for {formatDate(current.dates.at(-1))}</p>
            <p className={`signal-now ${latest.tone ?? ''}`}>{latest.name}</p>
            <p className="muted">
              {signal.values.at(-1).toFixed(2)} on a scale from -1 to 1
              {signal.average === null ? '. ' : `, compared with this asset’s average of ${signal.average.toFixed(2)}. `}
              It rates the newest day on the chart, not tomorrow.
            </p>
            {current.anomaly && (
              <p className="muted">
                Direction comes from momentum over 1, 3 and 12 months. The size comes from how unusual the day was: more than {current.anomaly.at(-1).toFixed(0)}% of days.
              </p>
            )}
            {current.expected_move && (
              <p className="trade-now">
                Expected move over the next five trading days: about {formatPercent(current.expected_move.at(-1), 1)} up or down, {current.against_usual.at(-1).toFixed(1)} times this asset’s usual.
              </p>
            )}
            <div className="split-bar" aria-hidden="true">
              {['buy', 'hold', 'sell'].map((z) => <span key={z} className={`split-${z}`} style={{ flexGrow: count(z) }} />)}
            </div>
            <ul className="split-key">
              {['buy', 'hold', 'sell'].map((z) => <li key={z}><strong>{count(z)}</strong> {ZONES[z].name.toLowerCase()} days</li>)}
            </ul>
            {current.results && <TradingResults data={current} verdict={builtIn.verdict(current.ticker)} closes={builtIn.closes} />}
          </section>
        )}
        <h2>Oscillators</h2>
        <ul className="rows rows-pick">
          {Object.entries(BUILT_IN).map(([name, { covers }]) => (
            <li key={name}>
              <button type="button" className="row" aria-pressed={name === selected} onClick={() => setPicked(name)}>
                <span className="tile tile-sm" aria-hidden="true"><Activity size={16} /></span>
                <span className="row-text">
                  <strong>{name}</strong>
                  <small>{name === selected ? 'Showing' : covers}</small>
                </span>
              </button>
            </li>
          ))}
          {oscillators.map(({ filename }) => (
            <li key={filename}>
              <button type="button" className="row" aria-pressed={filename === selected} onClick={() => setPicked(filename)}>
                <span className="tile tile-sm" aria-hidden="true"><Activity size={16} /></span>
                <span className="row-text">
                  <strong>{modelLabel(filename)}</strong>
                  <small>{filename === active.oscillator ? 'Active' : filename === selected ? 'Showing' : 'Tap to show'}</small>
                </span>
              </button>
            </li>
          ))}
        </ul>
      </aside>
    </div>
  );
}
