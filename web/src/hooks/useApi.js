import { useEffect, useState } from 'react';
import axios from 'axios';
import { errorText } from '../lib/format';

/** GET `url`, keeping the last result while a new one loads.  A null url waits. */
export default function useApi(url) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!url) return undefined;
    const controller = new AbortController();
    setState((s) => ({ ...s, loading: true, error: null }));
    axios.get(url, { signal: controller.signal })
      .then(({ data }) => setState({ data, error: null, loading: false }))
      .catch((err) => {
        if (!axios.isCancel(err)) setState((s) => ({ ...s, error: errorText(err), loading: false }));
      });
    return () => controller.abort();
  }, [url, attempt]);

  return { ...state, retry: () => setAttempt((n) => n + 1) };
}
