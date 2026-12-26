import { useMemo, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { Activity } from 'lucide-react';
import AssetView from '../components/AssetView';
import PriceChart from '../components/PriceChart';
import SignalChart from '../components/SignalChart';
import ZoneLegend from '../components/ZoneLegend';
import useModels, { defaultModel } from '../hooks/useModels';
import usePredictions from '../hooks/usePredictions';
import { formatDate, modelLabel } from '../lib/format';
import { readSignals } from '../lib/signals';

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
  const { data, error, loading, retry } = usePredictions({
    ticker: asset.symbol, oscillator: selected, enabled: Boolean(selected),
  });

  const signal = useMemo(() => data && readSignals(data.signals, data.dates.length), [data]);
  const current = data?.ticker === asset.symbol ? data : null;
  const latest = current && signal ? ZONES[signal.zones.at(-1)] : null;
  const count = (zone) => signal.zones.filter((z) => z === zone).length;

  const noModels = !loadingModels && oscillators.length === 0;
  const problem = modelsError ?? error ?? (noModels ? 'No oscillators yet. Train one on the Train page.' : null);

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
        ] : []}
      >
        {(view) => (
          <>
            <div className="chart-frame chart-frame-upper">
              <PriceChart data={data} zones={signal?.zones} showDates={!signal} {...view} />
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
            <div className="split-bar" aria-hidden="true">
              {['buy', 'hold', 'sell'].map((z) => <span key={z} className={`split-${z}`} style={{ flexGrow: count(z) }} />)}
            </div>
            <ul className="split-key">
              {['buy', 'hold', 'sell'].map((z) => <li key={z}><strong>{count(z)}</strong> {ZONES[z].name.toLowerCase()} days</li>)}
            </ul>
          </section>
        )}
        <h2>Oscillators</h2>
        <ul className="rows">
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
