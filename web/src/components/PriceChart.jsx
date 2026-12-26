import { useMemo } from 'react';
import { Line } from 'react-chartjs-2';
import {
  BASELINE_COLOR, PRICE_COLOR, crosshair, lineStyle, pickOnClick, pickedDay, priceTag, signalZones, timeChartOptions,
} from '../lib/chart';
import { formatDate, formatNumber, formatPrice } from '../lib/format';

const PLUGINS = [signalZones, crosshair, pickedDay, priceTag];

function priceFill({ chart }) {
  const { ctx, chartArea } = chart;
  if (!chartArea) return 'transparent';
  const fill = ctx.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
  fill.addColorStop(0, 'rgba(51, 140, 237, 0.38)');
  fill.addColorStop(1, 'rgba(51, 140, 237, 0)');
  return fill;
}

// 58000 -> "58,000", 0.0734 -> "0.0734"
const formatTick = (v) => (Math.abs(v) >= 1000 ? v.toLocaleString('en-GB', { maximumFractionDigits: 0 }) : formatNumber(v));

/**
 * Closing prices with predictions on top.
 * `lines` is a list of { name, color, prices }.
 * With `onPick`, clicking a day reports its index; `picked` marks one.
 */
export default function PriceChart({ data, lines = [], showBaseline = false, zones = null, bounds, onBounds, showDates = true, picked, onPick }) {
  const { dates, actual_prices: prices, ticker, baseline } = data;

  const chartData = useMemo(() => ({
    labels: dates,
    datasets: [
      ...lines.map(({ name, color, prices: predicted }) => ({ label: name, data: predicted, ...lineStyle(color) })),
      ...(showBaseline && baseline
        ? [{
            label: baseline.name,
            data: baseline.predicted_prices,
            ...lineStyle(BASELINE_COLOR, { borderWidth: 1.5, borderDash: [4, 4] }),
          }]
        : []),
      { label: 'Actual close', data: prices, ...lineStyle(PRICE_COLOR, { fill: 'start', backgroundColor: priceFill, pointHoverBackgroundColor: PRICE_COLOR }) },
    ],
  }), [dates, prices, lines, showBaseline, baseline]);

  const options = useMemo(() => {
    const last = prices.at(-1);
    const shared = timeChartOptions({
      dates, bounds, onBounds, showDates, formatTick, tagAt: last, formatValue: (v) => formatPrice(v, ticker),
    });
    return {
      ...shared,
      onClick: pickOnClick(onPick),
      plugins: {
        ...shared.plugins,
        signalZones: { zones, strip: true },
        pickedDay: { index: picked },
        priceTag: { value: last, text: formatTick(last) },
      },
    };
  }, [dates, prices, ticker, bounds, onBounds, zones, showDates, picked, onPick]);

  return (
    <Line
      data={chartData}
      options={options}
      plugins={PLUGINS}
      role="img"
      aria-label={`${ticker} closing price, ${formatDate(dates[bounds.min])} to ${formatDate(dates[bounds.max])}`}
    />
  );
}
