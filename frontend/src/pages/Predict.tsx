import { useState } from 'react';
import { Activity, ChevronDown, ChevronUp, Info } from 'lucide-react';
import { predict, type SensorInput, type PredictionResult } from '../api';
import RiskBadge from '../components/RiskBadge';
import GaugeBar from '../components/GaugeBar';

const FIELDS: Array<{
  key: keyof SensorInput;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  default: number;
  description: string;
}> = [
  { key: 'temperature',      label: 'Temperature',       unit: '°C',   min: 20,  max: 120,  step: 0.5, default: 65,   description: 'Machine surface or coolant temperature' },
  { key: 'vibration',        label: 'Vibration',         unit: 'mm/s', min: 0,   max: 15,   step: 0.1, default: 3.5,  description: 'Mechanical vibration amplitude' },
  { key: 'rotational_speed', label: 'Rotational Speed',  unit: 'RPM',  min: 500, max: 3500, step: 10,  default: 2000, description: 'Shaft or motor rotational speed' },
  { key: 'current',          label: 'Current / Load',    unit: 'A',    min: 1,   max: 50,   step: 0.5, default: 18,   description: 'Electrical current draw' },
  { key: 'pressure',         label: 'Pressure',          unit: 'bar',  min: 0.5, max: 10,   step: 0.1, default: 4.5,  description: 'Hydraulic / pneumatic system pressure' },
  { key: 'operating_hours',  label: 'Operating Hours',   unit: 'h',    min: 0,   max: 8760, step: 10,  default: 1500, description: 'Hours since last maintenance overhaul' },
];

type FormValues = Record<string, number>;

function defaultValues(): FormValues {
  return Object.fromEntries(FIELDS.map(f => [f.key, f.default]));
}

export default function Predict() {
  const [values, setValues]     = useState<FormValues>(defaultValues());
  const [result, setResult]     = useState<PredictionResult | null>(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState<string | null>(null);
  const [showRules, setShowRules] = useState(false);

  const handleChange = (key: string, val: string) => {
    setValues(v => ({ ...v, [key]: parseFloat(val) || 0 }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true); setError(null); setResult(null);
    try {
      const res = await predict({ ...(values as unknown as SensorInput), machine_id: 'M-001' });
      setResult(res);
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? 'Prediction failed. Is the backend running?');
    } finally {
      setLoading(false);
    }
  };

  const riskColors: Record<string, string> = {
    HEALTHY: 'border-green-500/40 bg-green-500/5',
    LOW:     'border-lime-500/40 bg-lime-500/5',
    MODERATE:'border-amber-500/40 bg-amber-500/5',
    HIGH:    'border-orange-500/40 bg-orange-500/5',
    CRITICAL:'border-red-500/40 bg-red-500/5',
  };

  return (
    <div className="p-6 space-y-6 max-w-5xl">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Machine Health Prediction</h1>
        <p className="text-sm text-slate-400 mt-0.5">Enter sensor readings to get an ANN + Fuzzy Logic risk assessment.</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input form */}
        <form onSubmit={handleSubmit} className="card space-y-4">
          <h2 className="text-sm font-semibold text-slate-200">Sensor Readings</h2>
          {FIELDS.map(f => (
            <div key={f.key} className="space-y-1">
              <div className="flex items-center justify-between">
                <label className="label">{f.label}</label>
                <span className="text-xs text-slate-400 font-mono">
                  {values[f.key]} {f.unit}
                </span>
              </div>
              <input
                type="range"
                min={f.min} max={f.max} step={f.step}
                value={values[f.key]}
                onChange={e => handleChange(f.key as string, e.target.value)}
                className="w-full accent-blue-500"
              />
              <div className="flex justify-between text-[10px] text-slate-600">
                <span>{f.min} {f.unit}</span>
                <span className="text-slate-500">{f.description}</span>
                <span>{f.max} {f.unit}</span>
              </div>
            </div>
          ))}
          <div className="flex gap-3 pt-2">
            <button type="submit" className="btn-primary flex-1" disabled={loading}>
              {loading ? 'Running prediction…' : 'Run Prediction'}
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => { setValues(defaultValues()); setResult(null); }}
            >
              Reset
            </button>
          </div>
          {error && (
            <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 text-sm text-red-300">
              {error}
            </div>
          )}
        </form>

        {/* Result panel */}
        <div className="space-y-4">
          {result ? (
            <>
              {/* Risk level card */}
              <div className={`card border-2 ${riskColors[result.risk_level] ?? ''}`}>
                <div className="flex items-start justify-between">
                  <div>
                    <p className="label mb-1">Risk Assessment</p>
                    <RiskBadge level={result.risk_level} size="lg" />
                  </div>
                  <div className="text-right">
                    <p className="text-3xl font-bold text-slate-100">{result.risk_score.toFixed(1)}</p>
                    <p className="text-xs text-slate-500">/ 100 risk score</p>
                  </div>
                </div>
                <div className="mt-4">
                  <GaugeBar value={result.risk_score} label="Fuzzy Risk Score" />
                </div>
                <div className="mt-3">
                  <GaugeBar
                    value={result.failure_probability * 100}
                    label={`ANN Failure Probability: ${(result.failure_probability * 100).toFixed(1)}%`}
                  />
                </div>
              </div>

              {/* Recommendation */}
              <div className="card">
                <p className="label mb-2">Maintenance Recommendation</p>
                <p className="text-sm text-slate-200 leading-relaxed">{result.recommendation}</p>
              </div>

              {/* Key factors */}
              <div className="card">
                <p className="label mb-3">Key Contributing Factors</p>
                <div className="space-y-2">
                  {result.key_factors.map((kf, i) => (
                    <div key={i} className="flex items-center justify-between text-sm">
                      <span className="text-slate-300">{kf.feature}</span>
                      <div className="flex items-center gap-3">
                        <span className="text-slate-400 font-mono text-xs">{kf.value}</span>
                        <div className="w-20 h-1.5 bg-slate-700 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-blue-500 rounded-full"
                            style={{ width: `${Math.min(100, kf.importance * 300)}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Fired fuzzy rules */}
              {result.rule_activations.length > 0 && (
                <div className="card">
                  <button
                    className="flex items-center justify-between w-full text-left"
                    onClick={() => setShowRules(r => !r)}
                  >
                    <p className="label">Fired Fuzzy Rules ({result.rule_activations.length})</p>
                    {showRules ? <ChevronUp className="h-4 w-4 text-slate-400" /> : <ChevronDown className="h-4 w-4 text-slate-400" />}
                  </button>
                  {showRules && (
                    <div className="mt-3 space-y-3">
                      {result.rule_activations.map((r, i) => (
                        <div key={i} className="border border-slate-700 rounded-lg p-3 space-y-1">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-mono text-blue-400">Rule #{r.rule_id}</span>
                            <div className="flex items-center gap-2">
                              <span className="text-xs text-slate-500">strength</span>
                              <span className="text-xs font-semibold text-slate-200">{(r.strength * 100).toFixed(0)}%</span>
                            </div>
                          </div>
                          <p className="text-xs text-slate-300">
                            <span className="text-slate-500">IF</span> {r.condition}
                          </p>
                          <p className="text-xs text-slate-300">
                            <span className="text-slate-500">THEN</span> {r.consequence}
                          </p>
                          <p className="text-xs text-slate-500 italic">{r.reasoning}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </>
          ) : (
            <div className="card flex flex-col items-center justify-center py-16 text-center">
              <Activity className="h-10 w-10 text-slate-600 mb-4" />
              <p className="text-sm text-slate-500">Adjust the sensor sliders and click<br /><strong className="text-slate-400">Run Prediction</strong> to see the result.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
