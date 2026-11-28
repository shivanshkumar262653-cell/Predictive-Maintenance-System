import { BrowserRouter, Routes, Route, NavLink, Link } from 'react-router-dom';
import {
  LayoutDashboard, Activity, Cpu, BarChart3, FlaskConical,
  Wrench, AlertTriangle, Github
} from 'lucide-react';
import Overview from './pages/Overview';
import Predict from './pages/Predict';
import Simulate from './pages/Simulate';
import Analytics from './pages/Analytics';
import ModelInfo from './pages/ModelInfo';

const NAV = [
  { to: '/',         icon: LayoutDashboard, label: 'Overview' },
  { to: '/predict',  icon: Activity,         label: 'Predict' },
  { to: '/simulate', icon: FlaskConical,      label: 'Simulate' },
  { to: '/analytics',icon: BarChart3,         label: 'Analytics' },
  { to: '/model',    icon: Cpu,              label: 'Model Info' },
];

function Sidebar() {
  return (
    <aside className="fixed inset-y-0 left-0 z-40 flex w-56 flex-col bg-slate-900 border-r border-slate-700/60">
      {/* Logo */}
      <div className="flex h-14 items-center gap-2.5 px-4 border-b border-slate-700/60">
        <Wrench className="h-5 w-5 text-blue-400" />
        <span className="text-sm font-semibold text-slate-100 leading-tight">
          PMIS
        </span>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto px-2 py-4 space-y-0.5">
        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) =>
              `nav-link ${isActive ? 'active' : ''}`
            }
          >
            <Icon className="h-4 w-4" />
            {label}
          </NavLink>
        ))}
      </nav>

      {/* Footer */}
      <div className="px-3 py-3 border-t border-slate-700/60 space-y-2">
        <div className="flex items-center gap-1.5 text-xs text-slate-500">
          <AlertTriangle className="h-3 w-3 text-amber-500" />
          <span>Data: <span className="text-amber-400 font-medium">Synthetic</span></span>
        </div>
        <a
          href="https://github.com/your-username/predictive-maintenance"
          target="_blank"
          rel="noreferrer"
          className="flex items-center gap-1.5 text-xs text-slate-500 hover:text-slate-300 transition-colors"
        >
          <Github className="h-3.5 w-3.5" />
          View on GitHub
        </a>
        <p className="text-xs text-slate-600">SC08 · v1.0.0</p>
      </div>
    </aside>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="flex min-h-screen bg-slate-950">
        <Sidebar />
        <main className="ml-56 flex-1 overflow-auto">
          <Routes>
            <Route path="/"         element={<Overview />} />
            <Route path="/predict"  element={<Predict />} />
            <Route path="/simulate" element={<Simulate />} />
            <Route path="/analytics"element={<Analytics />} />
            <Route path="/model"    element={<ModelInfo />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}
