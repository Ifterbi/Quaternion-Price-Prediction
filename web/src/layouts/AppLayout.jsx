import { useState } from 'react';
import { Outlet, useLocation, useNavigate } from 'react-router-dom';
import Sidebar from '../components/Sidebar';
import TickerSearch from '../components/TickerSearch';

export default function AppLayout() {
  const [asset, setAsset] = useState({ symbol: 'BTC-USD', name: 'Bitcoin USD' });
  const { pathname } = useLocation();
  const navigate = useNavigate();

  const openAsset = (next) => {
    setAsset(next);
    // Only the chart pages show an asset, so go to one if needed.
    if (!['/dashboard', '/oscillator', '/rules', '/risk'].includes(pathname)) navigate('/dashboard');
  };

  return (
    <div className="app">
      <Sidebar />
      <div className="page">
        <header className="topbar"><TickerSearch onSelect={openAsset} /></header>
        <main><Outlet context={{ asset }} /></main>
        <footer className="disclaimer">Model output for research. Not financial advice.</footer>
      </div>
    </div>
  );
}
