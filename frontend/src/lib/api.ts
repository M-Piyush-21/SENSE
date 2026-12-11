const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options?.headers ?? {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail ?? JSON.stringify(body);
    } catch {}
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export type ModelKey = 'logistic_regression' | 'knn_unscaled' | 'knn_scaled' | 'decision_tree';

export interface SensorReadingPayload {
  Temperature: number;
  Humidity: number;
  Light: number;
  CO2: number;
  HumidityRatio?: number | null;
  model_name?: ModelKey;
}

export interface PredictionResult {
  prediction: number;
  occupancy_status: string;
  probability: number | null;
  selected_model: string;
  humidity_ratio_used: number;
  humidity_ratio_derived: boolean;
  validation_status: string;
  warnings: string[];
  uncertain: boolean;
  appliance_recommendation: {
    lighting: string;
    hvac: string;
    controller_mode: string;
    reason: string;
    safety_note: string;
  };
  explanation: string;
}

export interface SimulationSample {
  id: string;
  source: string;
  date: string;
  Temperature: number;
  Humidity: number;
  Light: number;
  CO2: number;
  HumidityRatio: number;
  actual_occupancy: number;
}

export const api = {
  health: () => request<any>('/api/health'),
  datasetSummary: () => request<any>('/api/dataset/summary'),
  analyticsOverview: () => request<any>('/api/analytics/overview'),
  analyticsTimeseries: (split: 'train' | 'test1' | 'test2') =>
    request<{ split: string; series: any[] }>(`/api/analytics/timeseries?split=${split}`),
  analyticsCorrelation: () => request<any>('/api/analytics/correlation'),
  models: () => request<any>('/api/models'),
  modelsMetrics: () => request<any>('/api/models/metrics'),
  modelsComparison: () => request<any>('/api/models/comparison'),
  featureImportance: () => request<any>('/api/models/feature-importance'),
  samples: () => request<{ samples: SimulationSample[] }>('/api/simulation/samples'),
  predict: (payload: SensorReadingPayload) =>
    request<PredictionResult>('/api/predict', { method: 'POST', body: JSON.stringify(payload) }),
  compareAgents: (payload: SensorReadingPayload) =>
    request<any>('/api/agents/compare', { method: 'POST', body: JSON.stringify(payload) }),
  simulateController: (payload: any) =>
    request<any>('/api/controller/simulate', { method: 'POST', body: JSON.stringify(payload) }),
  calculateEnergy: (payload: any) =>
    request<any>('/api/energy/calculate', { method: 'POST', body: JSON.stringify(payload) }),
  submitFeedback: (payload: any) =>
    request<any>('/api/feedback', { method: 'POST', body: JSON.stringify(payload) }),
  listFeedback: () => request<any>('/api/feedback'),
};

