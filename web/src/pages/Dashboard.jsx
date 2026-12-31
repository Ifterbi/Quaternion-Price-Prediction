import { useMemo, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import { Check, Plus } from 'lucide-react';
import AssetView from '../components/AssetView';
import BandLegend from '../components/BandLegend';
import PriceChart from '../components/PriceChart';
import Stats from '../components/Stats';
import ZoneLegend from '../components/ZoneLegend';
import useModels, { defaultModel } from '../hooks/useModels';
import usePredictions from '../hooks/usePredictions';
import { MODEL_COLORS } from '../lib/chart';
import { formatDate, formatPercent, formatPrice, modelLabel } from '../lib/format';
import { readSignals } from '../lib/signals';

const versusBaseline = (skill) => ({
  text: skill === 0 ? 'Same as baseline' : `${Math.abs(skill * 100).toFixed(1)}% ${skill > 0 ? 'better' : 'worse'}`,
  tone: skill > 0 ? 'up' : skill < 0 ? 'down' : undefined,
});

export default function Dashboard() {
  const { asset } = useOutletContext();
  const { predictors, active, loading: loadingModels, error: modelsError } = useModels();
  // One entry per colour, so a model keeps its colour when others come and go.
  const [picked, setPicked] = useState(null);
  const [showBaseline, setShowBaseline] = useState(false);
  const [showZones, setShowZones] = useState(false);
  const [showBands, setShowBands] = useState(true);
  const [showMarkers, setShowMarkers] = useState(true);

  const first = defaultModel(predictors, active.primary);
  const slots = picked ?? MODEL_COLORS.map((_, i) => (i === 0 ? first ?? null : null));
  const selected = slots.filter(Boolean);
  const { data, error, loading, retry } = usePredictions({
    ticker: asset.symbol, models: selected, enabled: selected.length > 0,
  });

  const toggle = (name) => {
    const at = slots.indexOf(name);
    const slot = at >= 0 ? at : slots.indexOf(null);
    if (slot < 0 || (at >= 0 && selected.length === 1)) return; // Full, or the last one.
    setPicked(slots.map((m, i) => (i === slot ? (at >= 0 ? null : name) : m)));
  };

  const slotKey = slots.join('|');
  const lines = useMemo(() => (data?.model_predictions ?? [])
    .map((m) => ({ ...m, slot: slotKey.split('|').indexOf(m.name) }))
    .filter((m) => m.slot >= 0)
    .map((m) => ({ name: modelLabel(m.name), color: MODEL_COLORS[m.slot], prices: m.predicted_prices })),
  [data, slotKey]);
  const signal = useMemo(() => data && readSignals(data.signals, data.dates.length), [data]);

  // Missing when the asset has under about two years of prices.
  const bands = data?.bands ?? null;
  const markers = showMarkers ? bands : null;
  const current = data?.ticker === asset.symbol ? data : null;
  const results = Object.fromEntries((current?.model_predictions ?? []).map((m) => [m.name, m]));
  const main = results[selected[0]];

  const noModels = !loadingModels && predictors.length === 0;
  const problem = modelsError ?? error ?? (noModels ? 'No trained models yet. Train one on the Train page.' : null);

  return (
    <div className="split">
      <div>
        <AssetView
          asset={asset}
          data={data}
          loading={loading}
          error={problem}
          onRetry={retry}
          toggles={[
            { name: 'Baseline', on: showBaseline, set: setShowBaseline },
            ...(bands ? [
              { name: 'Bands', on: showBands, set: setShowBands },
              { name: 'Markers', on: showMarkers, set: setShowMarkers },
            ] : []),
            ...(signal ? [{ name: 'Signals', on: showZones, set: setShowZones }] : []),
          ]}
          columns={[
            ...lines.map((l) => ({ name: l.name, valueAt: (i) => formatPrice(l.prices[i], data.ticker) })),
            { name: 'Baseline', valueAt: (i) => formatPrice(data.baseline.predicted_prices[i], data.ticker) },
            ...(bands ? [
              { name: 'Expected high', valueAt: (i) => formatPrice(bands.high[i], data.ticker) },
              { name: 'Expected low', valueAt: (i) => formatPrice(bands.low[i], data.ticker) },
              { name: 'Marker', valueAt: (i) => (bands.above.includes(i) ? '▲' : bands.below.includes(i) ? '▼' : '') },
            ] : []),
          ]}
        >
          {(view) => (
            <>
              <div className="chart-frame">
                <PriceChart data={data} lines={lines} showBaseline={showBaseline} zones={showZones ? signal?.zones : null} bands={showBands ? bands : null} markers={markers} {...view} />
              </div>
              {bands && (showBands || showMarkers) && <BandLegend bands={showBands} markers={showMarkers} />}
              {showZones && signal && <ZoneLegend />}
            </>
          )}
        </AssetView>

        {current && main && (
          <section className="block">
            <h2>{modelLabel(main.name)} results</h2>
            <Stats items={[
              { label: 'Average error', value: formatPercent(main.metrics.MAPE) },
              { label: 'Average miss', value: formatPrice(main.metrics.MAE, asset.symbol) },
              { label: 'Against baseline', value: versusBaseline(main.skill_vs_baseline).text, tone: versusBaseline(main.skill_vs_baseline).tone },
              { label: 'Tested from', value: formatDate(current.dates[0]) },
              { label: 'Days tested', value: current.test_points.toLocaleString('en-GB') },
            ]} />
          </section>
        )}
      </div>

      <aside className="panel">
        <h2>Models</h2>
        <p className="muted">Pick up to {MODEL_COLORS.length} to compare. Each predicts the next day’s close.</p>
        <ul className="rows">
          {predictors.map(({ filename }) => {
            const slot = slots.indexOf(filename);
            const on = slot >= 0;
            const result = results[filename];
            const versus = result && versusBaseline(result.skill_vs_baseline);
            const skipped = on && current?.skipped_models?.find((m) => m.name === filename);
            return (
              <li key={filename}>
                <button
                  type="button"
                  className="row"
                  aria-pressed={on}
                  disabled={on ? selected.length === 1 : selected.length === MODEL_COLORS.length}
                  onClick={() => toggle(filename)}
                >
                  <span className="mark" style={on ? { background: MODEL_COLORS[slot] } : undefined}>
                    {on ? <Check size={14} aria-hidden="true" /> : <Plus size={14} aria-hidden="true" />}
                  </span>
                  <span className="row-text">
                    <strong>{modelLabel(filename)}</strong>
                    <small>{skipped ? skipped.reason : filename === active.primary ? 'Active' : on ? 'Comparing' : 'Tap to compare'}</small>
                  </span>
                  {result && (
                    <span className="row-value">
                      <strong>{formatPercent(result.metrics.MAPE)}</strong>
                      <small className={versus.tone}>{versus.text}</small>
                    </span>
                  )}
                </button>
              </li>
            );
          })}
          {current && (
            <li className="row row-baseline">
              <span className="mark mark-dashed" />
              <span className="row-text"><strong>{current.baseline.name}</strong><small>Baseline to beat</small></span>
              <span className="row-value"><strong>{formatPercent(current.baseline.metrics.MAPE)}</strong><small>Average error</small></span>
            </li>
          )}
        </ul>
      </aside>
    </div>
  );
}
