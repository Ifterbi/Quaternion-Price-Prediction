import { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import { Search } from 'lucide-react';

export default function TickerSearch({ onSelect }) {
  const [text, setText] = useState('');
  const [found, setFound] = useState({ query: '', results: [] });
  const [open, setOpen] = useState(false);
  const [highlight, setHighlight] = useState(0);
  const inputRef = useRef(null);
  const query = text.trim();

  useEffect(() => {
    if (!query) return undefined;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      axios.get('/api/search', { params: { q: query }, signal: controller.signal })
        .then(({ data }) => { setFound({ query, results: data.results }); setHighlight(0); })
        .catch(() => {}); // Suggestions are optional: Enter still opens the typed symbol.
    }, 250);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [query]);

  // Never offer results that belong to an earlier query.
  const results = found.query === query ? found.results : [];

  const choose = (item) => {
    onSelect(item);
    setText('');
    setOpen(false);
    inputRef.current?.blur();
  };

  const onKeyDown = (e) => {
    if (e.key === 'Escape') setOpen(false);
    if (e.key === 'Enter' && query) {
      const pick = results[highlight];
      choose(pick ? { symbol: pick.symbol, name: pick.shortname } : { symbol: query.toUpperCase() });
    }
    if (results.length && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
      e.preventDefault();
      setHighlight((h) => (h + (e.key === 'ArrowDown' ? 1 : results.length - 1)) % results.length);
    }
  };

  const showList = open && results.length > 0;
  return (
    <div className="search">
      <Search size={18} aria-hidden="true" />
      <input
        ref={inputRef}
        type="search"
        placeholder="Search for a coin or share"
        aria-label="Search for a coin or share"
        role="combobox"
        aria-expanded={showList}
        aria-controls="search-results"
        aria-activedescendant={showList ? `search-result-${highlight}` : undefined}
        autoComplete="off"
        value={text}
        onChange={(e) => { setText(e.target.value); setOpen(true); }}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={onKeyDown}
      />
      {showList && (
        <ul className="search-results" id="search-results" role="listbox">
          {results.map((r, i) => (
            <li
              key={r.symbol}
              id={`search-result-${i}`}
              role="option"
              aria-selected={i === highlight}
              onMouseEnter={() => setHighlight(i)}
              onMouseDown={(e) => { e.preventDefault(); choose({ symbol: r.symbol, name: r.shortname }); }}
            >
              <span className="tile tile-sm" aria-hidden="true">{r.symbol[0]}</span>
              <span className="row-text"><strong>{r.shortname || r.symbol}</strong><small>{r.symbol} · {r.exchange}</small></span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
