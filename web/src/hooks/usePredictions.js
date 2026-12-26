import { useEffect, useState } from 'react';
import axios from 'axios';
import { errorText } from '../lib/format';

/**
 * Prices, predictions and signals for one ticker.  The last result stays
 * available while a new one loads; a newer request cancels an older one.
 */
export default function usePredictions({ ticker, models = [], oscillator = null, enabled = true }) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const [attempt, setAttempt] = useState(0);
  const modelKey = models.join('|');

  useEffect(() => {
    if (!enabled) return undefined;
    const controller = new AbortController();
    const params = new URLSearchParams({ ticker });
    modelKey.split('|').filter(Boolean).forEach((m) => params.append('models', m));
    if (oscillator) params.append('oscillator', oscillator);

    setState((s) => ({ ...s, loading: true, error: null }));
    axios.get(`/api/data?${params}`, { signal: controller.signal })
      .then(({ data }) => setState({ data, error: null, loading: false }))
      .catch((err) => {
        if (!axios.isCancel(err)) setState((s) => ({ ...s, error: errorText(err), loading: false }));
      });
    return () => controller.abort();
  }, [ticker, modelKey, oscillator, enabled, attempt]);

  return { ...state, retry: () => setAttempt((n) => n + 1) };
}
