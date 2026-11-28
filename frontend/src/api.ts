import axios from 'axios';

const BASE = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';

export const api = axios.create({ baseURL: BASE, timeout: 30_000 });

// ---------- Types ----------

export interface SensorInput {
  temperature: number;
  vibration: number;
  rotational_speed: number;
  current: number;
  pressure: number;
  operating_hours: number;
  machine_id?: string;
}

export interface KeyFactor {
  feature: string;
  value: number;
  importance: number;
}

export interface RuleActivation {
  rule_id: number;
  strength: number;
  consequent: string;
  condition: string;
  consequence: string;
  reasoning: string;
}

export interface PredictionResult {
  machine_id: string;
  failure_probability: number;
  risk_score: number;
  risk_level: string;
  risk_color: string;
  recommendation: string;
  key_factors: KeyFactor[];
  rule_activations: RuleActivation[];
  model_used: string;
  sensor_values: Record<string, number>;
}

export interface SimulateRequest {
  state: 'healthy' | 'degrading' | 'high_risk';
  step?: number;
  predict?: boolean;
}

export interface SimulateResult {
  state: string;
  step: number;
  sensor_values: Record<string, number>;
  is_simulated: boolean;
  prediction?: PredictionResult;
}

export interface Metrics {
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1_score?: number;
  roc_auc?: number;
  threshold?: number;
  confusion_matrix?: number[][];
  feature_importance?: Record<string, number>;
  message?: string;
}

export interface ModelInfo {
  model_name: string;
  n_parameters: number;
  n_features: number;
  hidden_layers: number[];
  activation: string;
  dropout_rate: number;
  optimizer: string;
  loss_function: string;
  is_ready: boolean;
}

export interface HistoryRecord {
  id: number;
  timestamp: string;
  machine_id: string;
  temperature?: number;
  vibration?: number;
  rotational_speed?: number;
  current?: number;
  pressure?: number;
  operating_hours?: number;
  failure_probability?: number;
  risk_score?: number;
  risk_level?: string;
  recommendation?: string;
  is_simulated?: boolean;
}

export interface Stats {
  total: number;
  healthy: number;
  low_risk: number;
  moderate: number;
  high_risk: number;
  critical: number;
  avg_failure_probability?: number;
  avg_risk_score?: number;
}

// ---------- API calls ----------

export const predict   = (body: SensorInput) =>
  api.post<PredictionResult>('/predict', body).then(r => r.data);

export const simulate  = (body: SimulateRequest) =>
  api.post<SimulateResult>('/simulate', body).then(r => r.data);

export const getMetrics = () =>
  api.get<Metrics>('/metrics').then(r => r.data);

export const getModelInfo = () =>
  api.get<ModelInfo>('/model-info').then(r => r.data);

export const getHistory = (limit = 50) =>
  api.get<{ records: HistoryRecord[]; total: number }>(`/history?limit=${limit}`).then(r => r.data);

export const getStats = () =>
  api.get<Stats>('/stats').then(r => r.data);

export const getHealth = () =>
  api.get<{ status: string; model_ready: boolean }>('/health').then(r => r.data);

export const getFuzzyRules = () =>
  api.get<{ rules: Array<{ condition: string; consequence: string; reasoning: string }>; total: number }>('/fuzzy-rules').then(r => r.data);
