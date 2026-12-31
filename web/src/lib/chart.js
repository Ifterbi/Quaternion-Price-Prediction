import {
  CategoryScale, Chart, Filler, LinearScale, LineController, LineElement, PointElement, Tooltip,
} from 'chart.js';
import zoomPlugin from 'chartjs-plugin-zoom';
import { formatDate } from './format';

Chart.register(
  CategoryScale, Filler, LinearScale, LineController, LineElement, PointElement, Tooltip, zoomPlugin
);

// Checked together for colour-blind separation and contrast on the app background.
export const PRICE_COLOR = '#338ced';
export const MODEL_COLORS = ['#e76624', '#00a888', '#d28e05'];
export const BASELINE_COLOR = '#8b95a5';
export const INK = '#f2f5f9';
const MUTED = '#8b95a5';
// What the triangles on the price chart mean.
export const PATTERNS = {
  above: 'Second close in a row above the band',
  below: 'Close below a narrow band',
};
const AXIS_WIDTH = 68; // Same on every chart, so stacked charts line up.
const ZONE_FILL = { buy: 'rgba(47, 207, 111, 0.13)', sell: 'rgba(255, 107, 107, 0.13)' };
const ZONE_STRIP = { buy: '#2fcf6f', sell: '#ff6b6b' };
const STRIP_HEIGHT = 6;

/** Vertical hairline at the hovered day. */
export const crosshair = {
  id: 'crosshair',
  afterDatasetsDraw(chart) {
    const x = chart.tooltip?.opacity ? chart.tooltip.dataPoints?.[0]?.element.x : undefined;
    if (x === undefined) return;
    const { ctx, chartArea } = chart;
    ctx.save();
    ctx.strokeStyle = 'rgba(242, 245, 249, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, chartArea.top);
    ctx.lineTo(x, chartArea.bottom);
    ctx.stroke();
    ctx.restore();
  },
};

/**
 * Marks runs of buy and sell days: shading behind the lines, or with `strip`
 * a thin band along the bottom.  Hold days stay clear.
 */
export const signalZones = {
  id: 'signalZones',
  beforeDatasetsDraw(chart, _args, { zones, strip }) {
    if (!zones?.length) return;
    const { ctx, chartArea, scales: { x } } = chart;
    const fill = strip ? ZONE_STRIP : ZONE_FILL;
    const height = strip ? STRIP_HEIGHT : chartArea.height;
    const half = (x.getPixelForValue(1) - x.getPixelForValue(0)) / 2;
    ctx.save();
    ctx.beginPath();
    ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
    ctx.clip();
    for (let i = Math.max(0, Math.floor(x.min)); i <= x.max; ) {
      let end = i;
      while (end < x.max && zones[end + 1] === zones[i]) end += 1;
      if (fill[zones[i]]) {
        const left = x.getPixelForValue(i) - half;
        ctx.fillStyle = fill[zones[i]];
        ctx.fillRect(left, chartArea.bottom - height, x.getPixelForValue(end) + half - left, height);
      }
      i = end + 1;
    }
    ctx.restore();
  },
};

/** Triangles under (`above`) or over (`below`) the price on the listed days. */
export const patternMarkers = {
  id: 'patternMarkers',
  afterDatasetsDraw(chart, _args, { above = [], below = [], prices }) {
    if (!prices) return;
    const { ctx, chartArea, scales: { x, y } } = chart;
    ctx.save();
    ctx.beginPath();
    ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
    ctx.clip();
    ctx.fillStyle = INK;
    ctx.strokeStyle = '#0b0e14';
    ctx.lineWidth = 2;
    const draw = (days, up) => days.forEach((i) => {
      if (i < x.min || i > x.max) return;
      const at = x.getPixelForValue(i);
      const tip = y.getPixelForValue(prices[i]) + (up ? 9 : -9);
      const base = tip + (up ? 9 : -9);
      ctx.beginPath();
      ctx.moveTo(at, tip);
      ctx.lineTo(at + 5.5, base);
      ctx.lineTo(at - 5.5, base);
      ctx.closePath();
      ctx.stroke();
      ctx.fill();
    });
    draw(above, true);
    draw(below, false);
    ctx.restore();
  },
};

/** Dashed line at the day the reader picked. */
export const pickedDay = {
  id: 'pickedDay',
  afterDatasetsDraw(chart, _args, { index }) {
    const { ctx, chartArea, scales: { x } } = chart;
    if (typeof index !== 'number' || index < x.min || index > x.max) return;
    const at = x.getPixelForValue(index);
    ctx.save();
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(at, chartArea.top);
    ctx.lineTo(at, chartArea.bottom);
    ctx.stroke();
    ctx.restore();
  },
};

/** Chart.js click handler that reports the index of the clicked day. */
export const pickOnClick = (onPick) => onPick && ((event, _items, chart) => {
  const { min, max } = chart.scales.x;
  const index = Math.round(chart.scales.x.getValueForPixel(event.x));
  onPick(Math.min(max, Math.max(min, index)));
});

/** Latest price as a tag on the axis. */
export const priceTag = {
  id: 'priceTag',
  afterDraw(chart, _args, { value, text }) {
    if (!text) return;
    const { ctx, chartArea, scales: { y } } = chart;
    const at = y.getPixelForValue(value);
    if (at < chartArea.top || at > chartArea.bottom) return;
    ctx.save();
    ctx.fillStyle = '#1b64be';
    ctx.beginPath();
    ctx.roundRect(chartArea.right + 4, at - 11, AXIS_WIDTH - 6, 22, 6);
    ctx.fill();
    ctx.fillStyle = '#fff';
    ctx.font = "600 11px 'Outfit', system-ui, sans-serif";
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, chartArea.right + 1 + AXIS_WIDTH / 2, at + 1);
    ctx.restore();
  },
};

const font = { family: "'Outfit', system-ui, sans-serif", size: 12 };

/** Options shared by every time chart: right-hand axis, hover, zoom and pan. */
export function timeChartOptions({ dates, bounds, onBounds, formatValue, formatTick, showDates = true, tagAt = null, y = {} }) {
  const report = ({ chart }) => {
    const { min, max } = chart.scales.x;
    onBounds({ min, max });
  };
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    layout: { padding: { top: 8 } },
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: 'rgba(24, 29, 38, 0.96)',
        borderColor: 'rgba(255, 255, 255, 0.12)',
        borderWidth: 1,
        cornerRadius: 10,
        padding: 12,
        caretSize: 0,
        caretPadding: 14,
        titleColor: MUTED,
        titleFont: { ...font, weight: 500 },
        bodyColor: INK,
        bodyFont: { ...font, size: 13, weight: 500 },
        bodySpacing: 6,
        usePointStyle: true,
        callbacks: {
          title: (items) => formatDate(dates[items[0]?.dataIndex]),
          label: (item) => ` ${formatValue(item.parsed.y)}   ${item.dataset.label}`,
          labelPointStyle: () => ({ pointStyle: 'line', rotation: 0 }),
        },
      },
      zoom: {
        limits: { x: { min: 0, max: dates.length - 1, minRange: 7 } },
        pan: { enabled: true, mode: 'x', threshold: 8, onPanComplete: report },
        zoom: { wheel: { enabled: true }, pinch: { enabled: true }, mode: 'x', onZoomComplete: report },
      },
    },
    scales: {
      x: {
        min: bounds.min,
        max: bounds.max,
        grid: { display: false },
        border: { color: 'rgba(255, 255, 255, 0.10)' },
        ticks: {
          display: showDates,
          color: MUTED,
          font,
          align: 'inner', // Keeps stacked charts flush: no room is added for edge labels.
          maxRotation: 0,
          autoSkipPadding: 36,
          callback: (index) => tickDate(dates[index], bounds),
        },
      },
      y: {
        position: 'right',
        grid: { color: 'rgba(255, 255, 255, 0.05)' },
        border: { display: false },
        afterFit: (scale) => { scale.width = AXIS_WIDTH; },
        ticks: {
          // Hide a label that the price tag would cover.
          color: ({ chart, tick }) => {
            const axis = chart.scales.y;
            const covered = tagAt !== null && axis && tick
              && Math.abs(axis.getPixelForValue(tick.value) - axis.getPixelForValue(tagAt)) < 18;
            return covered ? 'transparent' : MUTED;
          },
          font,
          maxTicksLimit: 6,
          callback: (v) => formatTick(v),
        },
        ...y,
      },
    },
  };
}

function tickDate(date, bounds) {
  const long = bounds.max - bounds.min > 200;
  return formatDate(date, long ? { month: 'short', year: '2-digit' } : { day: 'numeric', month: 'short' });
}

export const lineStyle = (color, extra = {}) => ({
  borderColor: color,
  backgroundColor: color,
  borderWidth: 2,
  pointRadius: 0,
  pointHoverRadius: 4,
  pointHoverBorderWidth: 2,
  pointHoverBorderColor: '#0b0e14',
  tension: 0.1,
  ...extra,
});
