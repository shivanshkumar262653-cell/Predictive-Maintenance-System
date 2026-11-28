import { useState } from 'react';
import { FlaskConical, Play, RefreshCw } from 'lucide-react';
import { simulate, type SimulateResult } from '../api';
import RiskBadge from '../components/RiskBadge';
import GaugeBar from '../components/GaugeBar';

const STATES = [
  { id: 'healthy',   label: '✅ Healthy Machine',   desc: 'Normal operating conditions. All sensors within spec.' },
  { id: 'degrading', label: '⚠️ Degrading Machine',  desc: 'Gradual wear detected. Sensors trending upward over time.' },
  { id: 'high_risk', label: '🔴 High-Risk Machine',  desc: 'Multiple sensors in danger zone. Maintenance required.' },
] as const;

type MachineState = typeof STATES[number]['id'];

const SENSOR_LABELS: Record<string, string> = {
  temperature:      'Temperature (°C)',
  vibration:        'Vibration (mm/s)',
  rotational_speed: 'Rotational Speed (RPM)',
  current:          'Current (A)',
  pressure:         'Pressure (bar)',
  operating_hours:  'Operating Hours',
};

export default function Simulate() {
  const [state, setState]     = useState<MachineState>('healthy');
  const [step, setStep]       = useState(0);
  const [result, setResult]   = useState<SimulateResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState<string | null>(null);
  const [history, setHistory] = useState<SimulateResult[]>([]);

  const run = async (autoStep = false) => {
    setLoading(true); setError(null);
    const currentStep = autoStep ? step + 1 : step;
    try {
      const res = await simulate({ state, step: currentStep, predict: true });
      setResult(res);
      setHistory(h => [res, ...h].slice(0, 20));
      if (autoStep) setStep(s => s + 1);
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? 'Simulation failed. Is the backend running?');
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setStep(0); setResult(null); setHistory([]); setError(null);
  };

  return (
    <div className="p-6 space-y-6 max-w-5xl">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Machine Simulator</h1>
        <p className="text-sm text-slate-400 mt-0.5">
          Generate realistic sensor readings for different machine states.
          <span className="ml-2 text-amber-400">⚠️ All data is simulated.</span>
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Controls */}
        <div className="space-y-4">
          <div className="card space-y-4">
            <h2 className="text-sm font-semibold text-slate-200">Machine State</h2>
            <div className="space-y-2">
              {STATES.map(s => (
                <button
                  key={s.id}
                  onClick={() => { setState(s.id); reset(); }}
                  className={`w-full text-left p-3 rounded-lg border transition-colors ${
                    state === s.id
                      ? 'border-blue-500/60 bg-blue-500/10'
                      : 'border-slate-700 hover:border-slate-600'
                  }`}
                >
                  <p className="text-sm font-medium text-slate-200">{s.label}</p>
                  <p className="text-xs text-slate-500 mt-0.5">{s.desc}</p>
                </button>
              ))}
            </div>

            {state === 'degrading' && (
              <div className="space-y-1">
                <label className="label">Degradation Step: {step}</label>
                <input
                  type="range" min={0} max={500} value={step}
                  onChange={e => setStep(Number(e.target.value))}
                  className="w-full accent-amber-500"
                />
                <div className="flex justify-between text-[10px] text-slate-600">
                  <span>Fresh (0)</span>
                  <span>Severely degraded (500)</span>
                </div>
              </div>
            )}

            <div className="flex gap-3">
              <button
                className="btn-primary flex-1 flex items-center justify-center gap-2"
                onClick={() => run(state === 'degrading')}
                disabled={loading}
              >
                <Play className="h-4 w-4" />
                {loading ? 'Simulating…' : state === 'degrading' ? 'Next Step' : 'Simulate'}
              </button>
              <button className="btn-secondary" onClick={reset}>
                <RefreshCw className="h-4 w-4" />
              </button>
            </div>

            {error && (
              <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 text-sm text-red-300">{error}</div>
            )}
          </div>

          {/* Degradation history chart hint */}
          {history.length > 1 && (
            <div className="card">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">Risk Score History (last {history.length} steps)</h3>
              <div className="flex items-end gap-1 h-20">
                {[...history].reverse().map((h, i) => {
                  const score = h.prediction?.risk_score ?? 0;
                  const pct   = (score / 100) * 100;
                  const hue   = pct < 30 ? 142 : pct < 55 ? 80 : pct < 70 ? 45 : pct < 82 ? 25 : 0;
                  return (
                    <div
                      key={i}
                      className="flex-1 rounded-t"
                      style={{ height: `${Math.max(4, pct)}%`, backgroundColor: `hsl(${hue},72%,55%)` }}
                      title={`Step ${h.step}: ${score.toFixed(1)}`}
                    />
                  );
                })}
              </div>
              <div className="flex justify-between text-[10px] text-slate-600 mt-1">
                <span>Earlier</span><span>Latest</span>
              </div>
            </div>
          )}
        </div>

        {/* Result */}
        {result ? (
          <div className="space-y-4">
            {/* Sensor values */}
            <div className="card">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-slate-200">Simulated Sensor Readings</h3>
                <span className="text-xs bg-amber-500/15 text-amber-400 px-2 py-0.5 rounded-full">SIMULATED</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                {Object.entries(result.sensor_values).map(([k, v]) => (
                  <div key={k} className="bg-slate-900/60 rounded-lg px-3 py-2">
                    <p className="text-[10px] text-slate-500">{SENSOR_LABELS[k] ?? k}</p>
                    <p className="text-sm font-semibold text-slate-100 font-mono">{v}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Prediction result */}
            {result.prediction && (
              <div className="card space-y-3">
                <div className="flex items-center justify-between">
                  <RiskBadge level={result.prediction.risk_level} size="md" />
                  <span className="text-2xl font-bold text-slate-100">
                    {result.prediction.risk_score.toFixed(1)}
                    <span className="text-sm text-slate-500 ml-1">/100</span>
                  </span>
                </div>
                <GaugeBar value={result.prediction.risk_score} label="Risk Score" />
                <GaugeBar
                  value={result.prediction.failure_probability * 100}
                  label={`ANN Probability: ${(result.prediction.failure_probability*100).toFixed(1)}%`}
                />
                <p className="text-xs text-slate-400 leading-relaxed">{result.prediction.recommendation}</p>
              </div>
            )}
          </div>
        ) : (
          <div className="card flex flex-col items-center justify-center py-16 text-center">
            <FlaskConical className="h-10 w-10 text-slate-600 mb-4" />
            <p className="text-sm text-slate-500">Select a machine state and click<br /><strong className="text-slate-400">Simulate</strong> to generate data.</p>
          </div>
        )}
      </div>
    </div>
  );
}
