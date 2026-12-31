import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import AppLayout from './layouts/AppLayout';
import Dashboard from './pages/Dashboard';
import Models from './pages/Models';
import Oscillator from './pages/Oscillator';
import Risk from './pages/Risk';
import Rules from './pages/Rules';
import Sentiment from './pages/Sentiment';
import Training from './pages/Training';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<AppLayout />}>
          <Route index element={<Navigate to="/dashboard" replace />} />
          <Route path="dashboard" element={<Dashboard />} />
          <Route path="oscillator" element={<Oscillator />} />
          <Route path="risk" element={<Risk />} />
          <Route path="rules" element={<Rules />} />
          <Route path="sentiment" element={<Sentiment />} />
          <Route path="models" element={<Models />} />
          <Route path="training" element={<Training />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
