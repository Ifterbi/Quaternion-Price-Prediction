const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const isNumber = (x) => x !== null && x !== undefined;

// Line signals up with the price series: both end on the newest day.
function align(values, length) {
  const kept = values.slice(Math.max(0, values.length - length));
  return new Array(length - kept.length).fill(null).concat(kept);
}

/**
 * Turn the API's signals into one value and one zone ("buy", "sell" or "hold")
 * per charted day.  Returns null when there is no signal to show.
 */
export function readSignals(raw, length) {
  const { type = 'residual', values: rawValues } = Array.isArray(raw) ? { values: raw } : raw ?? {};
  if (!rawValues?.length) return null;

  const values = align(rawValues, length);
  let zoneAt;
  let average = null; // Set when zones are judged against the asset's own average.

  if (type === 'classification') {
    const buy = align(raw.p_buy ?? [], length);
    const sell = align(raw.p_sell ?? [], length);
    zoneAt = (_, i) => {
      if (buy[i] > sell[i] && buy[i] > 0.4) return 'buy';
      if (sell[i] > buy[i] && sell[i] > 0.4) return 'sell';
      return 'hold';
    };
  } else if (type === 'threshold') {
    // Same sigmoids as the training loss, so inverted thresholds still work.
    const sigmoid = (x) => 1 / (1 + Math.exp(-x * 10));
    zoneAt = (s) => {
      const trade = sigmoid(s - raw.buy_threshold) - sigmoid(raw.sell_threshold - s);
      return trade > 0.5 ? 'buy' : trade < -0.5 ? 'sell' : 'hold';
    };
  } else {
    const known = values.filter(isNumber);
    average = mean(known);
    const spread = Math.sqrt(mean(known.map((s) => (s - average) ** 2)));
    zoneAt = (s) => {
      if (s > average + spread * 0.5) return 'buy';
      if (s < average - spread * 0.5) return 'sell';
      return 'hold';
    };
  }

  return {
    values,
    average,
    zones: values.map((s, i) => (isNumber(s) ? zoneAt(s, i) : null)),
    buyThreshold: type === 'threshold' ? raw.buy_threshold : null,
    sellThreshold: type === 'threshold' ? raw.sell_threshold : null,
  };
}
