import { NavLink } from 'react-router-dom';
import { Activity, Boxes, ChartLine, ListChecks, Newspaper, ShieldCheck, SlidersHorizontal } from 'lucide-react';

const PAGES = [
  { to: '/dashboard', label: 'Predict', Icon: ChartLine },
  { to: '/oscillator', label: 'Signals', Icon: Activity },
  { to: '/rules', label: 'Rules', Icon: ListChecks },
  { to: '/risk', label: 'Risk', Icon: ShieldCheck },
  { to: '/sentiment', label: 'Sentiment', Icon: Newspaper },
  { to: '/models', label: 'Models', Icon: Boxes },
  { to: '/training', label: 'Train', Icon: SlidersHorizontal },
];

export default function Sidebar() {
  return (
    <nav className="rail" aria-label="Main">
      <div className="logo" aria-hidden="true">Q</div>
      {PAGES.map(({ to, label, Icon }) => (
        <NavLink key={to} to={to} className="rail-link">
          <Icon size={22} strokeWidth={1.8} aria-hidden="true" />
          <span>{label}</span>
        </NavLink>
      ))}
    </nav>
  );
}
