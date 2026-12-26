import { useState } from 'react';
import axios from 'axios';
import { Activity, ChartLine, Upload } from 'lucide-react';
import useModels from '../hooks/useModels';
import { errorText, modelLabel } from '../lib/format';

const KINDS = {
  primary: { title: 'Prediction models', hint: 'Predict the next day’s close.', Icon: ChartLine },
  oscillator: { title: 'Oscillators', hint: 'Turn predictions into buy, hold and sell zones.', Icon: Activity },
};

function ModelGroup({ kind, models, loading, busy, onActivate, onUpload }) {
  const { title, hint, Icon } = KINDS[kind];
  return (
    <section className="block">
      <div className="block-head">
        <div><h2>{title}</h2><p className="muted">{hint}</p></div>
        <label className={`btn ${busy ? 'is-disabled' : ''}`}>
          <Upload size={16} aria-hidden="true" /> Upload
          <input
            type="file"
            accept=".keras"
            className="visually-hidden"
            disabled={busy}
            onChange={(e) => { onUpload(e.target.files[0], kind); e.target.value = ''; }}
          />
        </label>
      </div>
      {models.length === 0 ? (
        <p className="empty">{loading ? 'Loading models…' : 'None yet. Train one on the Train page, or upload a .keras file.'}</p>
      ) : (
        <ul className="rows">
          {models.map((m) => {
            const isActive = kind === 'primary' ? m.is_active_primary : m.is_active_oscillator;
            return (
              <li key={m.filename} className="row">
                <span className="tile tile-sm" aria-hidden="true"><Icon size={16} /></span>
                <span className="row-text">
                  <strong>{modelLabel(m.filename)}</strong>
                  <small>
                    {m.size_human} · {new Date(m.modified).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' })}
                  </small>
                </span>
                {isActive
                  ? <span className="badge">Active</span>
                  : <button type="button" className="btn btn-quiet" onClick={() => onActivate(m.filename, kind)}>Make active</button>}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

export default function Models() {
  const { predictors, oscillators, loading, error, reload } = useModels();
  const [message, setMessage] = useState(null);
  const [busy, setBusy] = useState(false);

  const run = async (request, done) => {
    setBusy(true);
    try {
      await request();
      setMessage({ tone: 'good', text: done });
      await reload();
    } catch (err) {
      setMessage({ tone: 'bad', text: errorText(err) });
    } finally {
      setBusy(false);
    }
  };

  const activate = (filename, kind) => run(
    () => axios.post('/api/activate_model', null, { params: { filename, model_type: kind } }),
    `${modelLabel(filename)} is now active.`
  );

  const upload = (file, kind) => {
    if (!file) return;
    const form = new FormData();
    form.append('file', file);
    run(
      () => axios.post('/api/upload_model', form, { params: { model_type: kind } }),
      `${modelLabel(file.name)} uploaded and made active.`
    );
  };

  const note = error ? { tone: 'bad', text: error } : message;
  const shared = { loading, busy, onActivate: activate, onUpload: upload };
  return (
    <div className="narrow">
      <h1 className="page-title">Models</h1>
      {note && <p className={`notice ${note.tone}`} role="status">{note.text}</p>}
      <ModelGroup kind="primary" models={predictors} {...shared} />
      <ModelGroup kind="oscillator" models={oscillators} {...shared} />
    </div>
  );
}
