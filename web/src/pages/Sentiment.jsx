import { useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import AssetView from '../components/AssetView';
import MoodChart from '../components/MoodChart';
import PriceChart from '../components/PriceChart';
import useApi from '../hooks/useApi';
import { formatDate } from '../lib/format';
import { describeMood, describeRating, formatMood } from '../lib/mood';

const BITCOIN = { symbol: 'BTC-USD', name: 'Bitcoin USD' }; // The only asset with headlines.

function Headlines({ day }) {
  const { data, error, loading, retry } = useApi(`/api/headlines?day=${day}`);
  if (error) {
    return <><p className="notice bad" role="alert">{error}</p><button type="button" className="btn" onClick={retry}>Try again</button></>;
  }
  if (!data) return <p className="empty">Loading headlines…</p>;

  const { headlines } = data;
  const count = (test) => headlines.filter((h) => h.sentiment !== null && test(h.sentiment)).length;
  const groups = [
    ['buy', 'bullish', count((s) => s > 0)],
    ['hold', 'neutral', count((s) => s === 0)],
    ['sell', 'bearish', count((s) => s < 0)],
  ];
  return (
    <div className={loading ? 'dim' : undefined}>
      <div className="split-bar" aria-hidden="true">
        {groups.map(([key, , n]) => <span key={key} className={`split-${key}`} style={{ flexGrow: n }} />)}
      </div>
      <ul className="split-key">
        {groups.map(([key, name, n]) => <li key={key}><strong>{n}</strong> {name}</li>)}
      </ul>
      {headlines.length === 0 && <p className="empty">No Bitcoin headlines were collected for this day.</p>}
      <ul className="headlines" tabIndex={0} aria-label="Headlines">
        {headlines.map((h) => {
          const rating = describeRating(h.sentiment);
          const [date, time] = h.published_at.split(' ');
          return (
            <li key={h.title}>
              {h.url ? <a href={h.url} target="_blank" rel="noopener noreferrer">{h.title}</a> : h.title}
              <small>
                <span className={rating.tone}>{rating.name}</span>
                <span>{h.source}</span>
                <span>{date === data.day ? '' : `${formatDate(date, { day: 'numeric', month: 'short' })}, `}{time} UTC</span>
              </small>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export default function Sentiment() {
  const { data, error, loading, retry } = useApi('/api/sentiment');
  const [picked, setPicked] = useState(null);

  const dates = data?.dates ?? [];
  const index = picked ?? dates.length - 1;
  const mood = data ? describeMood(data.mood[index]) : null;
  const pickDate = (e) => {
    const at = dates.indexOf(e.target.value);
    if (at >= 0) setPicked(at); // Ignores a half-typed or uncovered date.
  };

  return (
    <div className="split">
      <AssetView
        asset={BITCOIN}
        loadingText="Loading the news mood…"
        data={data}
        loading={loading}
        error={error}
        onRetry={retry}
        columns={data ? [
          { name: 'News mood', valueAt: (i) => formatMood(data.mood[i]) },
          { name: 'Disagreement', valueAt: (i) => data.disagreement[i]?.toFixed(2) ?? '—' },
        ] : []}
      >
        {(view) => (
          <>
            <div className="chart-frame chart-frame-upper">
              <PriceChart data={data} showDates={false} picked={index} onPick={setPicked} {...view} />
            </div>
            <MoodChart dates={dates} mood={data.mood} picked={index} onPick={setPicked} {...view} />
          </>
        )}
      </AssetView>

      <aside className="panel">
        <p className="notice">
          For context only. In testing, news mood didn’t improve the forecasts, so the main models don’t use it.
        </p>
        {data && (
          <>
            <div className="day-picker">
              <button type="button" aria-label="Previous day" disabled={index <= 0} onClick={() => setPicked(index - 1)}><ChevronLeft size={18} aria-hidden="true" /></button>
              <input type="date" aria-label="Day" value={dates[index]} min={dates[0]} max={dates.at(-1)} onChange={pickDate} />
              <button type="button" aria-label="Next day" disabled={index >= dates.length - 1} onClick={() => setPicked(index + 1)}><ChevronRight size={18} aria-hidden="true" /></button>
            </div>
            <p className="muted">News mood for {formatDate(dates[index])}</p>
            <p className={`signal-now ${mood.tone ?? ''}`}>{mood.name}</p>
            <p className="muted">{data.mood[index] === null ? 'Nothing to rate.' : `${formatMood(data.mood[index])} on a scale from -1 to 1. Days with few headlines are pulled towards 0.`}</p>
            <Headlines day={dates[index]} />
            <p className="muted">Rated by a local AI model, which can be wrong. Headlines after 19:00 UTC count towards the next day.</p>
          </>
        )}
      </aside>
    </div>
  );
}
