import { useEffect, useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  LineChart, Line, Cell
} from 'recharts';
import { getHistory, getMetrics, type HistoryRecord, type Metrics } from '../api';
import RiskBadge from '../components/RiskBadge';

export default function Analytics() {
  const [history, setHistory]   = useState<HistoryRecord[]>([]);
  const [metrics, setMetrics]   = useState<Metrics | null>(null);
  const [loading, setLoading]   = useState(true);

  useEffect(() => {
    Promise.all([
      getHistory(50).then(h => setHistory(h.records)),
      getMetrics().then(setMetrics),
    ]).finally(() => setLoading(false));
  }, []);

  // --- Derived data ---
  const riskCounts = ['HEALTHY','LOW','MODERATE','HIGH','CRITICAL'].map(level => ({
    level,
    count: history.filter(h => h.risk_level === level).length,
  }));

  const riskColors: Record<string, string> = {
    HEALTHY:'#22c55e', LOW:'#84cc16', MODERATE:'#f59e0b', HIGH:'#f97316', CRITICAL:'#ef4444'
  };

  const trendData = [...history]
    .reverse()
    .slice(-30)
    .map((h, i) => ({
      i,
      prob: Math.round((h.failure_probability ?? 0) * 100),
      score: Math.round(h.risk_score ?? 0),
    }));

  const importanceData = metrics?.feature_importance
    ? Object.entries(metrics.feature_importance)
        .sort((a,b) => b[1] - a[1])
        .map(([k, v]) => ({ feature: k.replace('_',' '), importance: parseFloat((v*100).toFixed(2)) }))
    : [];

  const metricsCards = metrics ? [
    { label: 'Accuracy',   value: metrics.accuracy,   fmt: (v: number) => `${(v*100).toFixed(1)}%` },
    { label: 'Precision',  value: metrics.precision,  fmt: (v: number) => `${(v*100).toFixed(1)}%` },
    { label: 'Recall',     value: metrics.recall,     fmt: (v: number) => `${(v*100).toFixed(1)}%` },
    { label: 'F1-Score',   value: metrics.f1_score,   fmt: (v: number) => `${(v*100).toFixed(1)}%` },
    { label: 'ROC-AUC',    value: metrics.roc_auc,    fmt: (v: number) => v.toFixed(3) },
  ] : [];

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Analytics</h1>
        <p className="text-sm text-slate-400 mt-0.5">Model evaluation metrics and prediction history analysis.</p>
      </div>

      {/* ANN metrics */}
      {metrics && !loading && (
        <div className="space-y-3">
          <h2 className="text-sm font-semibold text-slate-300">ANN Evaluation Metrics
            <span className="ml-2 text-xs font-normal text-slate-500">(on synthetic test set)</span>
          </h2>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            {metricsCards.map(({ label, value, fmt }) => (
              <div key={label} className="card text-center">
                <p className="text-2xl font-bold text-slate-100">
                  {value != null ? fmt(value) : '—'}
                </p>
                <p className="text-xs text-slate-400 mt-1">{label}</p>
              </div>
            ))}
          </div>
          {metrics.message && (
            <p className="text-xs text-amber-400">⚠️ {metrics.message}</p>
          )}
        </div>
      )}

      {!metrics?.accuracy && !loading && (
        <div className="card text-center py-8">
          <p className="text-sm text-slate-500">No metrics available. Run <code className="bg-slate-700 px-1 rounded">python scripts/train.py</code> first.</p>
        </div>
      )}

      {/* Confusion matrix */}
      {metrics?.confusion_matrix && (
        <div className="card">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Confusion Matrix (Test Set)</h2>
          <div className="flex justify-center">
            <div className="space-y-1">
              <div className="flex items-center gap-1 text-xs text-slate-400 pl-16">
                <span className="w-20 text-center">Pred: Healthy</span>
                <span className="w-20 text-center">Pred: Failure</span>
              </div>
              {(['Healthy','Failure'] as const).map((row, i) => (
                <div key={row} className="flex items-center gap-1">
                  <span className="text-xs text-slate-400 w-16 text-right pr-1">True: {row}</span>
                  {metrics.confusion_matrix![i].map((val, j) => {
                    const isDiag = i === j;
                    return (
                      <div
                        key={j}
                        className={`w-20 h-16 flex items-center justify-center rounded text-lg font-bold ${
                          isDiag ? 'bg-blue-600/40 text-blue-200' : 'bg-red-600/25 text-red-300'
                        }`}
                      >
                        {val}
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </div>
          <p className="text-xs text-slate-500 mt-4 text-center">
            Diagonal = correct predictions. Off-diagonal = errors. In maintenance, minimise false negatives (missed failures).
          </p>
        </div>
      )}

      {/* Feature importance */}
      {importanceData.length > 0 && (
        <div className="card">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Feature Importance (Permutation Method)</h2>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={importanceData} layout="vertical" margin={{ left: 80, right: 20, top: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" horizontal={false} />
              <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }}
                     label={{ value: 'Accuracy drop when shuffled (%)', position: 'insideBottom', fill: '#64748b', fontSize: 10 }} />
              <YAxis type="category" dataKey="feature" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip
                contentStyle={{ background: '#1e293b', border: '1px solid #334155' }}
                labelStyle={{ color: '#e2e8f0' }}
                formatter={(v: number) => [`${v}%`, 'Importance']}
              />
              <Bar dataKey="importance" fill="#3b82f6" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <p className="text-xs text-slate-500 mt-2">Higher = the model relies more on this feature. Computed by shuffling feature values and measuring accuracy drop.</p>
        </div>
      )}

      {/* Prediction trends */}
      {trendData.length > 1 && (
        <div className="card">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Prediction History (last {trendData.length})</h2>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={trendData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="i" tick={{ fill: '#94a3b8', fontSize: 10 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} />
              <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155' }} labelStyle={{ color: '#e2e8f0' }} />
              <Line type="monotone" dataKey="prob" stroke="#60a5fa" name="ANN Probability (%)" dot={false} strokeWidth={2} />
              <Line type="monotone" dataKey="score" stroke="#f97316" name="Risk Score" dot={false} strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Risk distribution */}
      {history.length > 0 && (
        <div className="card">
          <h2 className="text-sm font-semibold text-slate-200 mb-4">Risk Level Distribution</h2>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={riskCounts}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="level" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155' }} />
              <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                {riskCounts.map(({ level }) => (
                  <Cell key={level} fill={riskColors[level] ?? '#64748b'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
