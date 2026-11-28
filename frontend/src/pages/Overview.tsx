import { useEffect, useState } from 'react';
import { Activity, AlertTriangle, CheckCircle, XCircle, Clock } from 'lucide-react';
import { getStats, getHealth, getHistory, type Stats, type HistoryRecord } from '../api';
import RiskBadge from '../components/RiskBadge';

export default function Overview() {
  const [stats, setStats]   = useState<Stats | null>(null);
  const [ready, setReady]   = useState<boolean | null>(null);
  const [history, setHistory] = useState<HistoryRecord[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      getHealth().then(h => setReady(h.model_ready)).catch(() => setReady(false)),
      getStats().then(setStats).catch(() => {}),
      getHistory(10).then(h => setHistory(h.records)).catch(() => {}),
    ]).finally(() => setLoading(false));
  }, []);

  const statCards = [
    { label: 'Total Predictions', value: stats?.total ?? 0,     icon: Activity,      color: 'text-blue-400' },
    { label: 'Healthy',           value: stats?.healthy ?? 0,   icon: CheckCircle,   color: 'text-green-400' },
    { label: 'Warning / Moderate',value: (stats?.low_risk ?? 0) + (stats?.moderate ?? 0), icon: AlertTriangle, color: 'text-amber-400' },
    { label: 'High / Critical',   value: (stats?.high_risk ?? 0) + (stats?.critical ?? 0), icon: XCircle, color: 'text-red-400' },
  ];

  return (
    <div className="p-6 space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Predictive Maintenance Overview</h1>
        <p className="text-sm text-slate-400 mt-0.5">
          Hybrid ANN + Fuzzy Logic system —{' '}
          <span className="text-amber-400 font-medium">Synthetic data only</span>
        </p>
      </div>

      {/* Model status banner */}
      {ready === false && (
        <div className="flex items-center gap-3 bg-amber-500/10 border border-amber-500/30 rounded-lg px-4 py-3">
          <AlertTriangle className="h-4 w-4 text-amber-400 flex-shrink-0" />
          <p className="text-sm text-amber-200">
            Model not trained yet. Run{' '}
            <code className="bg-slate-800 px-1.5 py-0.5 rounded text-xs">python scripts/train.py</code>{' '}
            to train the ANN and enable predictions.
          </p>
        </div>
      )}
      {ready === true && (
        <div className="flex items-center gap-3 bg-green-500/10 border border-green-500/30 rounded-lg px-4 py-3">
          <CheckCircle className="h-4 w-4 text-green-400 flex-shrink-0" />
          <p className="text-sm text-green-200">ANN model loaded and ready for predictions.</p>
        </div>
      )}

      {/* Stats */}
      <div className="grid grid-cols-2 xl:grid-cols-4 gap-4">
        {statCards.map(({ label, value, icon: Icon, color }) => (
          <div key={label} className="card flex items-start gap-3">
            <div className={`mt-0.5 ${color}`}>
              <Icon className="h-5 w-5" />
            </div>
            <div>
              <p className="text-2xl font-bold text-slate-100">{loading ? '—' : value}</p>
              <p className="text-xs text-slate-400 mt-0.5">{label}</p>
            </div>
          </div>
        ))}
      </div>

      {/* Architecture explainer */}
      <div className="card">
        <h2 className="text-sm font-semibold text-slate-200 mb-3">How It Works</h2>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {[
            'Sensor Input',
            'Validation',
            'Preprocessing\n(Impute + Scale)',
            'ANN\n(3-layer Neural Net)',
            'Failure Probability',
            'Fuzzy Logic\n(17 IF-THEN Rules)',
            'Risk Score + Recommendation',
          ].map((step, i, arr) => (
            <span key={i} className="flex items-center gap-2">
              <span className="bg-slate-700 text-slate-200 px-2.5 py-1.5 rounded text-center whitespace-pre-line leading-tight">
                {step}
              </span>
              {i < arr.length - 1 && (
                <span className="text-slate-500">→</span>
              )}
            </span>
          ))}
        </div>
        <p className="text-xs text-slate-500 mt-3">
          The ANN learns failure patterns from data; the Fuzzy Logic engine converts ANN output + raw sensor
          readings into an interpretable risk score using 17 human-readable IF-THEN rules.
        </p>
      </div>

      {/* Recent predictions */}
      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-sm font-semibold text-slate-200">Recent Predictions</h2>
          <span className="flex items-center gap-1.5 text-xs text-slate-500">
            <Clock className="h-3.5 w-3.5" />
            Last 10
          </span>
        </div>
        {history.length === 0 ? (
          <p className="text-sm text-slate-500 text-center py-6">
            No predictions yet. Use the <strong className="text-slate-400">Predict</strong> page to get started.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-slate-500 border-b border-slate-700">
                  {['Time', 'Machine', 'Temp', 'Vib', 'ANN Prob', 'Risk Score', 'Level'].map(h => (
                    <th key={h} className="text-left pb-2 pr-4 font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-700/50">
                {history.map(row => (
                  <tr key={row.id} className="hover:bg-slate-700/20 transition-colors">
                    <td className="py-2 pr-4 text-slate-400">
                      {new Date(row.timestamp).toLocaleTimeString()}
                    </td>
                    <td className="py-2 pr-4 font-mono text-slate-300">
                      {row.machine_id}
                      {row.is_simulated && (
                        <span className="ml-1 text-amber-500 text-[10px]">[sim]</span>
                      )}
                    </td>
                    <td className="py-2 pr-4">{row.temperature?.toFixed(1)}°C</td>
                    <td className="py-2 pr-4">{row.vibration?.toFixed(1)}</td>
                    <td className="py-2 pr-4">
                      {((row.failure_probability ?? 0) * 100).toFixed(0)}%
                    </td>
                    <td className="py-2 pr-4">
                      {row.risk_score?.toFixed(1)}
                    </td>
                    <td className="py-2">
                      <RiskBadge level={row.risk_level ?? ''} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
