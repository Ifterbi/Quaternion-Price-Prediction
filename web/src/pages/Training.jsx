import { useEffect, useRef, useState } from 'react';
import { useOutletContext } from 'react-router-dom';
import axios from 'axios';
import useModels, { defaultModel } from '../hooks/useModels';
import Stats from '../components/Stats';
import { errorText, modelLabel } from '../lib/format';

const OSCILLATORS = [
  ['residual', 'Residual (standard)'],
  ['classification', 'Classification (probabilities)'],
  ['self_learning', 'Self-learning (max profit)'],
  ['threshold', 'Threshold (dynamic cutoffs)'],
];
const PHASES = { primary: 'Training the prediction model', oscillator: 'Training the oscillator' };

const newName = (type) => `${type}_${new Date().toISOString().slice(0, 19).replace('T', '_').replaceAll(':', '')}`;
const toEpochs = (text) => Math.max(0, parseInt(text, 10) || 0);

function Field({ label, hint, children }) {
  return <label className="field"><span>{label}</span>{children}{hint && <small>{hint}</small>}</label>;
}

function OscillatorSelect(props) {
  return <select {...props}>{OSCILLATORS.map(([value, name]) => <option key={value} value={value}>{name}</option>)}</select>;
}

function Progress({ status }) {
  const logRef = useRef(null);
  const lines = status?.logs?.length ?? 0;
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [lines]);

  if (!lines) {
    return <p className="empty">Nothing is training. Progress and logs will show here.</p>;
  }
  const { is_training: running, phase, epoch, total_epochs: total, history = {}, error } = status;
  const latest = (key) => history[key]?.at(-1)?.toFixed(4) ?? '—';
  const share = total ? Math.min(100, (epoch / total) * 100) : 0;
  return (
    <>
      <p className={`run-state ${error ? 'down' : ''}`}>
        {error ? 'Training failed' : running ? PHASES[phase] ?? 'Starting' : 'Finished'}
      </p>
      {error && <p className="notice bad">{error}</p>}
      <div className="progress" role="progressbar" aria-label="Epochs" aria-valuemin={0} aria-valuemax={total} aria-valuenow={epoch}>
        <span style={{ width: `${share}%` }} />
      </div>
      <Stats items={[
        { label: 'Epoch', value: `${epoch} of ${total}` },
        { label: 'Loss', value: latest('loss') },
        { label: 'Validation loss', value: latest('val_loss') },
      ]} />
      <pre className="log" ref={logRef} tabIndex={0} aria-label="Training log">{status.logs.join('\n')}</pre>
    </>
  );
}

export default function Training() {
  const { asset } = useOutletContext();
  const { predictors, active, reload } = useModels();
  const [form, setForm] = useState(null);
  const [tune, setTune] = useState({ base: null, type: 'classification', epochs: 10 });
  const [status, setStatus] = useState(null);
  const [problem, setProblem] = useState(null);
  const [polling, setPolling] = useState(true); // Picks up a run that is already going.
  const running = Boolean(status?.is_training);

  useEffect(() => {
    axios.get('/api/config').then(({ data }) => {
      const type = data.model_architecture.model_type;
      setForm({
        ticker: asset.symbol,
        type,
        epochs: data.training.epochs,
        oscillator: 'residual',
        oscillatorEpochs: data.oscillator.oscillator_epochs,
        name: newName(type),
      });
    }).catch((err) => setProblem(errorText(err)));
  }, [asset.symbol]);

  useEffect(() => {
    if (!polling) return undefined;
    let stopped = false;
    let timer;
    const poll = async () => {
      try {
        const { data } = await axios.get('/api/training_status');
        if (stopped) return;
        setStatus(data);
        if (!data.is_training) { setPolling(false); reload(); return; }
      } catch (err) {
        if (stopped) return;
        setProblem(errorText(err));
      }
      timer = setTimeout(poll, 1000);
    };
    poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [polling, reload]);

  const start = async (path, params) => {
    setProblem(null);
    try {
      await axios.post(path, null, { params });
      // The server flags the run a moment after replying, so show it as started.
      setStatus({ is_training: true, epoch: 0, total_epochs: params.epochs, logs: ['Starting…'] });
      setTimeout(() => setPolling(true), 800);
    } catch (err) {
      setProblem(errorText(err));
    }
  };

  const set = (key) => (e) => setForm({ ...form, [key]: e.target.value });
  const base = tune.base ?? defaultModel(predictors, active.primary) ?? '';

  return (
    <div className="split split-even">
      <div>
        <h1 className="page-title">Train</h1>
        {problem && <p className="notice bad" role="alert">{problem}</p>}

        <form
          className="block"
          onSubmit={(e) => {
            e.preventDefault();
            start('/api/train', {
              ticker: form.ticker.trim().toUpperCase(),
              model_type: form.type,
              epochs: form.epochs,
              oscillator_type: form.oscillator,
              oscillator_epochs: form.oscillatorEpochs,
              model_name: form.name.trim(),
            });
          }}
        >
          <h2>New model</h2>
          <p className="muted">Trains a prediction model, then an oscillator on top of it.</p>
          {form && (
            <>
              <div className="fields">
                <Field label="Ticker"><input required value={form.ticker} onChange={set('ticker')} /></Field>
                <Field label="Name"><input required pattern="[\w \-]+" title="Letters, numbers, spaces, - and _" value={form.name} onChange={set('name')} /></Field>
                <Field label="Model">
                  <select value={form.type} onChange={(e) => setForm({ ...form, type: e.target.value, name: newName(e.target.value) })}>
                    <option value="lstm">LSTM</option>
                    <option value="mtl">Multi-task (MTL)</option>
                    <option value="extended_mtl">Extended MTL (momentum and rotation)</option>
                  </select>
                </Field>
                <Field label="Epochs"><input type="number" min="1" required value={form.epochs || ''} onChange={(e) => setForm({ ...form, epochs: toEpochs(e.target.value) })} /></Field>
                <Field label="Oscillator"><OscillatorSelect value={form.oscillator} onChange={set('oscillator')} /></Field>
                <Field label="Oscillator epochs"><input type="number" min="1" required value={form.oscillatorEpochs || ''} onChange={(e) => setForm({ ...form, oscillatorEpochs: toEpochs(e.target.value) })} /></Field>
              </div>
              <button className="btn btn-main" disabled={running}>{running ? 'Training…' : 'Start training'}</button>
            </>
          )}
        </form>

        <form
          className="block"
          onSubmit={(e) => {
            e.preventDefault();
            start('/api/train_oscillator', {
              ticker: form.ticker.trim().toUpperCase(),
              primary_model_name: base,
              oscillator_type: tune.type,
              epochs: tune.epochs,
            });
          }}
        >
          <h2>Oscillator only</h2>
          <p className="muted">Trains a new oscillator on an existing model, using the ticker above.</p>
          <div className="fields">
            <Field label="Prediction model">
              <select value={base} onChange={(e) => setTune({ ...tune, base: e.target.value })}>
                {predictors.map((m) => <option key={m.filename} value={m.filename}>{modelLabel(m.filename)}</option>)}
              </select>
            </Field>
            <Field label="Oscillator"><OscillatorSelect value={tune.type} onChange={(e) => setTune({ ...tune, type: e.target.value })} /></Field>
            <Field label="Epochs"><input type="number" min="1" required value={tune.epochs || ''} onChange={(e) => setTune({ ...tune, epochs: toEpochs(e.target.value) })} /></Field>
          </div>
          <button className="btn" disabled={running || !base || !form}>Train oscillator</button>
        </form>
      </div>

      <aside className="panel">
        <h2>Progress</h2>
        <Progress status={status} />
      </aside>
    </div>
  );
}
