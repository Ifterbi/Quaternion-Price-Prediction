import { useCallback, useEffect, useState } from 'react';
import axios from 'axios';
import { errorText } from '../lib/format';

const looksLikeOscillator = (name) => /oscillator|^osc_/i.test(name);

/** Saved models, split by what they do. */
export default function useModels() {
  const [state, setState] = useState({ models: [], active: {}, loading: true, error: null });

  const reload = useCallback(async () => {
    try {
      const { data } = await axios.get('/api/models');
      setState({ models: data.models, active: data.active ?? {}, loading: false, error: null });
    } catch (err) {
      setState((s) => ({ ...s, loading: false, error: errorText(err) }));
    }
  }, []);

  useEffect(() => { reload(); }, [reload]);

  const isOscillator = (m) => m.is_active_oscillator || looksLikeOscillator(m.filename);
  return {
    ...state,
    reload,
    predictors: state.models.filter((m) => !isOscillator(m)),
    oscillators: state.models.filter(isOscillator),
  };
}

/** The active model if it is in the list, otherwise the first one. */
export const defaultModel = (list, activeName) =>
  (list.find((m) => m.filename === activeName) ?? list[0])?.filename;
