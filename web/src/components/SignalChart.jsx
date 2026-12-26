import { useMemo } from 'react';
import { Line } from 'react-chartjs-2';
import { crosshair, lineStyle, signalZones, timeChartOptions } from '../lib/chart';

const PLUGINS = [signalZones, crosshair];
const SIGNAL_COLOR = '#9887ef';
const flat = (value, length, label, color) => ({
  label, data: new Array(length).fill(value), ...lineStyle(color, { borderWidth: 1, borderDash: [3, 3], pointHoverRadius: 0 }),
});

/** Oscillator values in their own pane, sharing the price chart's time axis. */
export default function SignalChart({ dates, signal, bounds, onBounds }) {
  const chartData = useMemo(() => ({
    labels: dates,
    datasets: [
      { label: 'Signal', data: signal.values, ...lineStyle(SIGNAL_COLOR) },
      ...(signal.buyThreshold === null ? [] : [
        flat(signal.buyThreshold, dates.length, 'Buy threshold', '#2fcf6f'),
        flat(signal.sellThreshold, dates.length, 'Sell threshold', '#ff5c5c'),
      ]),
    ],
  }), [dates, signal]);

  const options = useMemo(() => {
    const shared = timeChartOptions({
      dates, bounds, onBounds,
      formatValue: (v) => v.toFixed(2),
      formatTick: (v) => v.toFixed(1),
      y: { min: -1.1, max: 1.1, afterBuildTicks: (axis) => { axis.ticks = [-1, 0, 1].map((value) => ({ value })); } },
    });
    return { ...shared, plugins: { ...shared.plugins, signalZones: { zones: signal.zones } } };
  }, [dates, signal, bounds, onBounds]);

  return <Line data={chartData} options={options} plugins={PLUGINS} role="img" aria-label="Oscillator signal from -1 to 1" />;
}
