import { useEffect, useState } from 'react';
import { Cpu, BookOpen, ChevronDown, ChevronUp } from 'lucide-react';
import { getModelInfo, getMetrics, getFuzzyRules, type ModelInfo, type Metrics } from '../api';

export default function ModelInfoPage() {
  const [info, setInfo]     = useState<ModelInfo | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [rules, setRules]   = useState<Array<{condition:string;consequence:string;reasoning:string}>>([]);
  const [loading, setLoading] = useState(true);
  const [openRule, setOpenRule] = useState<number | null>(null);

  useEffect(() => {
    Promise.all([
      getModelInfo().then(setInfo).catch(() => {}),
      getMetrics().then(setMetrics).catch(() => {}),
      getFuzzyRules().then(r => setRules(r.rules)).catch(() => {}),
    ]).finally(() => setLoading(false));
  }, []);

  const archLayers = info ? [
    { name: 'Input Layer',  units: info.n_features, note: 'Sensor readings (scaled)' },
    ...info.hidden_layers.map((u, i) => ({
      name: `Hidden Layer ${i+1}`, units: u, note: `ReLU + BatchNorm + Dropout(${info.dropout_rate})`
    })),
    { name: 'Output Layer', units: 1, note: 'Sigmoid → failure probability' },
  ] : [];

  return (
    <div className="p-6 space-y-6 max-w-4xl">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Model Information</h1>
        <p className="text-sm text-slate-400 mt-0.5">ANN architecture, training details, and fuzzy rule base.</p>
      </div>

      {/* Model status */}
      {!loading && !info?.is_ready && (
        <div className="card bg-amber-500/10 border-amber-500/30">
          <p className="text-sm text-amber-200">
            Model not trained yet. Run <code className="bg-slate-800 px-1 rounded text-xs">python scripts/train.py</code> from the project root.
          </p>
        </div>
      )}

      {/* ANN Architecture */}
      {info && (
        <div className="card space-y-4">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-blue-400" />
            <h2 className="text-sm font-semibold text-slate-200">ANN Architecture: {info.model_name}</h2>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            {[
              ['Parameters', info.n_parameters.toLocaleString()],
              ['Features',   info.n_features],
              ['Optimizer',  info.optimizer],
              ['Loss',       'Binary Cross-Entropy'],
            ].map(([k, v]) => (
              <div key={k as string} className="bg-slate-900/60 rounded-lg p-2.5">
                <p className="text-slate-500 mb-0.5">{k}</p>
                <p className="text-slate-200 font-semibold">{v}</p>
              </div>
            ))}
          </div>

          {/* Layer diagram */}
          <div>
            <p className="text-xs text-slate-500 mb-3">Network layers (left → right):</p>
            <div className="flex flex-wrap gap-2 items-center">
              {archLayers.map((l, i) => (
                <span key={i} className="flex items-center gap-2">
                  <div className="bg-slate-700 rounded-lg px-3 py-2 text-center min-w-[90px]">
                    <p className="text-xs text-slate-400">{l.name}</p>
                    <p className="text-lg font-bold text-blue-400">{l.units}</p>
                    <p className="text-[9px] text-slate-500 leading-tight">{l.note}</p>
                  </div>
                  {i < archLayers.length - 1 && <span className="text-slate-600">→</span>}
                </span>
              ))}
            </div>
          </div>

          {/* Design rationale */}
          <div className="border border-slate-700 rounded-lg p-3 space-y-1">
            <p className="text-xs font-semibold text-slate-300">Why this architecture?</p>
            <ul className="text-xs text-slate-400 space-y-0.5 list-disc list-inside">
              <li>3 hidden layers: enough depth for non-linear sensor interactions without overfitting on ~5000 samples</li>
              <li>BatchNormalisation: stabilises training, allows higher learning rates</li>
              <li>Dropout: prevents co-adaptation of neurons (primary regulariser)</li>
              <li>Sigmoid output: calibrated probability, directly usable by Fuzzy Logic</li>
            </ul>
          </div>
        </div>
      )}

      {/* Metrics explainer */}
      <div className="card space-y-3">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-green-400" />
          <h2 className="text-sm font-semibold text-slate-200">Why These Metrics?</h2>
        </div>
        <div className="space-y-2 text-xs">
          {[
            ['Accuracy',  '% of all predictions correct. Can be misleading with imbalanced data (75/25 split).'],
            ['Precision', 'When we predict failure, how often are we right? Minimising false alarms.'],
            ['Recall',    'Of all real failures, how many did we detect? MOST IMPORTANT for safety.'],
            ['F1-Score',  'Harmonic mean of Precision and Recall. Balances both concerns.'],
            ['ROC-AUC',   'Area under ROC curve. Threshold-independent discrimination ability (1.0 = perfect).'],
          ].map(([name, desc]) => (
            <div key={name} className="flex gap-3">
              <span className="w-20 text-blue-400 font-semibold flex-shrink-0">{name}</span>
              <span className="text-slate-400">{desc}</span>
            </div>
          ))}
        </div>
        <div className="bg-amber-500/10 border border-amber-500/30 rounded p-2.5">
          <p className="text-xs text-amber-300">
            <strong>Maintenance Priority: Recall &gt; Precision.</strong> Missing a real failure (False Negative)
            risks catastrophic damage and safety incidents. A false alarm only wastes inspection time.
          </p>
        </div>
        {metrics?.accuracy != null && (
          <div className="grid grid-cols-3 sm:grid-cols-5 gap-2">
            {[
              ['Accuracy',  metrics.accuracy],
              ['Precision', metrics.precision],
              ['Recall',    metrics.recall],
              ['F1',        metrics.f1_score],
              ['ROC-AUC',   metrics.roc_auc],
            ].filter(([,v]) => v != null).map(([k, v]) => (
              <div key={k as string} className="card text-center py-2">
                <p className="text-lg font-bold text-slate-100">{((v as number)*100).toFixed(1)}%</p>
                <p className="text-[10px] text-slate-500">{k}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Fuzzy rules */}
      {rules.length > 0 && (
        <div className="card space-y-3">
          <h2 className="text-sm font-semibold text-slate-200">
            Fuzzy IF-THEN Rule Base ({rules.length} rules)
          </h2>
          <p className="text-xs text-slate-500">
            These rules are evaluated using Mamdani inference. Each rule fires with a strength equal to
            the minimum membership degree of its antecedents (AND = min). Click to expand.
          </p>
          <div className="space-y-1">
            {rules.map((rule, i) => (
              <div key={i} className="border border-slate-700 rounded-lg overflow-hidden">
                <button
                  className="w-full flex items-center justify-between px-3 py-2 text-left hover:bg-slate-700/30 transition-colors"
                  onClick={() => setOpenRule(openRule === i ? null : i)}
                >
                  <span className="text-xs text-slate-300">
                    <span className="text-blue-400">Rule {i+1}:</span> IF {rule.condition}
                  </span>
                  {openRule === i
                    ? <ChevronUp className="h-3.5 w-3.5 text-slate-400 flex-shrink-0" />
                    : <ChevronDown className="h-3.5 w-3.5 text-slate-400 flex-shrink-0" />}
                </button>
                {openRule === i && (
                  <div className="px-3 pb-3 pt-1 bg-slate-800/40 space-y-1">
                    <p className="text-xs text-green-400">↳ THEN {rule.consequence}</p>
                    <p className="text-xs text-slate-500 italic">{rule.reasoning}</p>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Preprocessing */}
      <div className="card space-y-2">
        <h2 className="text-sm font-semibold text-slate-200">Preprocessing Pipeline</h2>
        <div className="space-y-2">
          {[
            ['SimpleImputer (median)', 'Fills missing sensor values with the column median. Median is robust to outliers — sensor spikes won\'t distort the imputation.'],
            ['StandardScaler', 'Normalises features to zero mean and unit variance. Neural networks converge much faster on normalised inputs.'],
            ['Stratified Split', '70% train / 10% val / 20% test. Stratified = equal class ratio in each split. Fitted on train only to prevent data leakage.'],
          ].map(([name, desc]) => (
            <div key={name as string} className="flex gap-3 text-xs">
              <span className="bg-slate-700 text-slate-200 px-2 py-0.5 rounded self-start flex-shrink-0">{name}</span>
              <span className="text-slate-400">{desc}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
