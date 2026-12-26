import { useMemo } from 'react';
import { Line } from 'react-chartjs-2';
import { crosshair, lineStyle, pickOnClick, pickedDay, timeChartOptions } from '../lib/chart';
import { formatMood, trailingAverage } from '../lib/mood';
import ZoneLegend from './ZoneLegend';

const PLUGINS = [crosshair, pickedDay];
const LINE = '#c4ccd8';
const FILL = { target: 'origin', above: 'rgba(47, 207, 111, 0.45)', below: 'rgba(255, 107, 107, 0.45)' };

const LONG_RANGE = 200; // Days.  Beyond this, daily values are unreadable noise.

/** News mood around zero, sharing the price chart's time axis. */
export default function MoodChart({ dates, mood, bounds, onBounds, picked, onPick }) {
  const averaged = bounds.max - bounds.min > LONG_RANGE;
  const title = averaged ? 'News mood, 30-day average' : 'News mood';
  const chartData = useMemo(() => ({
    labels: dates,
    datasets: [{ label: title, data: averaged ? trailingAverage(mood, 30) : mood, ...lineStyle(LINE, { borderWidth: 1.25, fill: FILL }) }],
  }), [dates, mood, averaged, title]);

  const options = useMemo(() => {
    const limit = Math.max(0.3, ...mood.map((m) => Math.abs(m ?? 0))) * 1.1;
    const shared = timeChartOptions({
      dates, bounds, onBounds,
      formatValue: formatMood,
      formatTick: (v) => (v === 0 ? '0' : formatMood(v)),
      y: { min: -limit, max: limit, afterBuildTicks: (axis) => { axis.ticks = [-0.2, 0, 0.2].map((value) => ({ value })); } },
    });
    return { ...shared, onClick: pickOnClick(onPick), plugins: { ...shared.plugins, pickedDay: { index: picked } } };
  }, [dates, mood, bounds, onBounds, picked, onPick]);

  return (
    <>
      <div className="pane-title">
        <h2>{title}</h2>
        <ZoneLegend buy="Bullish" sell="Bearish" />
      </div>
      <div className="chart-frame chart-frame-lower">
        <Line data={chartData} options={options} plugins={PLUGINS} role="img" aria-label={`${title}, above zero is bullish`} />
      </div>
    </>
  );
}
