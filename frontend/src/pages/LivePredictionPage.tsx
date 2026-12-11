import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Play, RotateCcw, Square } from 'lucide-react';
import { api, ModelKey, PredictionResult, SimulationSample } from '../lib/api';
import { Badge, Button, Card, SectionHeader } from '../components/ui';

const DEFAULT_FORM = {
  Temperature: '21.75',
  Humidity: '26.50',
  Light: '454.0',
  CO2: '944.0',
  HumidityRatio: '',
};

export function LivePredictionPage() {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [modelName, setModelName] = useState<ModelKey>('logistic_regression');
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [samples, setSamples] = useState<SimulationSample[]>([]);
  const [selectedSample, setSelectedSample] = useState<SimulationSample | null>(null);
  const [replaying, setReplaying] = useState(false);
  const [replayIndex, setReplayIndex] = useState(0);
  const replayTimerRef = useRef<number | null>(null);

  useEffect(() => {
    api.samples().then((res) => setSamples(res.samples)).catch(() => {});
    return () => {
      if (replayTimerRef.current) window.clearInterval(replayTimerRef.current);
    };
  }, []);

  const runPrediction = async (override?: Partial<typeof form>, sampleMeta?: SimulationSample | null) => {
    const target = { ...form, ...override };
    setLoading(true);
    setError(null);
    if (sampleMeta !== undefined) setSelectedSample(sampleMeta);
    try {
      const payload = {
        Temperature: Number(target.Temperature),
        Humidity: Number(target.Humidity),
        Light: Number(target.Light),
        CO2: Number(target.CO2),
        HumidityRatio: target.HumidityRatio.trim() === '' ? null : Number(target.HumidityRatio),
        model_name: modelName,
      };
      const res = await api.predict(payload);
      setResult(res);
    } catch (err: any) {
      setError(err.message ?? 'Prediction failed');
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const applySample = (s: SimulationSample) => {
    const next = {
      Temperature: String(s.Temperature),
      Humidity: String(s.Humidity),
      Light: String(s.Light),
      CO2: String(s.CO2),
      HumidityRatio: String(s.HumidityRatio),
    };
    setForm(next);
    runPrediction(next, s);
  };

  const applyOccupiedPreset = () => {
    const s = samples.find((x) => x.actual_occupancy === 1);
    if (s) applySample(s);
  };

  const applyUnoccupiedPreset = () => {
    const s = samples.find((x) => x.actual_occupancy === 0);
    if (s) applySample(s);
  };

  const toggleReplay = () => {
    if (replaying) {
      if (replayTimerRef.current) window.clearInterval(replayTimerRef.current);
      replayTimerRef.current = null;
      setReplaying(false);
      return;
    }
    if (samples.length === 0) return;
    setReplaying(true);
    let idx = replayIndex;
    applySample(samples[idx]);
    replayTimerRef.current = window.setInterval(() => {
      idx = (idx + 1) % samples.length;
      setReplayIndex(idx);
      applySample(samples[idx]);
    }, 2200);
  };

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Live Occupancy Prediction"
        description="Enter environmental sensor readings or replay chronological UCI dataset samples to inspect real-time ML inference and appliance recommendations."
        actions={
          <Button variant="secondary" onClick={toggleReplay}>
            {replaying ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {replaying ? 'Stop Dataset Replay' : 'Start Dataset Replay'}
          </Button>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Input Form */}
        <Card className="lg:col-span-5 space-y-4">
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={applyOccupiedPreset} className="text-xs px-2.5 py-1.5">
              Occupied Preset
            </Button>
            <Button variant="secondary" onClick={applyUnoccupiedPreset} className="text-xs px-2.5 py-1.5">
              Unoccupied Preset
            </Button>
            <Button
              variant="ghost"
              onClick={() => {
                setForm(DEFAULT_FORM);
                setSelectedSample(null);
                setResult(null);
                setError(null);
              }}
              className="text-xs px-2.5 py-1.5"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset
            </Button>
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
              Dataset Sample Selector (Actual UCI Rows)
            </label>
            <select
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-sm"
              value={selectedSample?.id ?? ''}
              onChange={(e) => {
                const found = samples.find((s) => s.id === e.target.value);
                if (found) applySample(found);
              }}
            >
              <option value="">-- Choose a dataset observation --</option>
              {samples.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.date.slice(0, 16).replace('T', ' ')} — Actual:{' '}
                  {s.actual_occupancy === 1 ? 'Occupied' : 'Unoccupied'} (Light={s.Light} lx, CO2={s.CO2} ppm)
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3">
            {[
              { key: 'Temperature', label: 'Temperature (°C)' },
              { key: 'Humidity', label: 'Humidity (%)' },
              { key: 'Light', label: 'Light Intensity (lux)' },
              { key: 'CO2', label: 'CO2 (ppm)' },
            ].map((field) => (
              <div key={field.key}>
                <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
                  {field.label}
                </label>
                <input
                  type="number"
                  step="any"
                  value={(form as any)[field.key]}
                  onChange={(e) => {
                    setSelectedSample(null);
                    setForm({ ...form, [field.key]: e.target.value });
                  }}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-sm"
                />
              </div>
            ))}
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
              HumidityRatio (kg/kg, optional — computed via ASHRAE psychrometrics if blank)
            </label>
            <input
              type="number"
              step="any"
              placeholder="Auto-computed from Temp & Humidity"
              value={form.HumidityRatio}
              onChange={(e) => {
                setSelectedSample(null);
                setForm({ ...form, HumidityRatio: e.target.value });
              }}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
              Classifier Pipeline
            </label>
            <select
              value={modelName}
              onChange={(e) => setModelName(e.target.value as ModelKey)}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-sm"
            >
              <option value="logistic_regression">Logistic Regression (Selected Deployment Model)</option>
              <option value="knn_scaled">KNN (StandardScaler)</option>
              <option value="knn_unscaled">KNN (Unscaled Baseline)</option>
              <option value="decision_tree">Decision Tree</option>
            </select>
          </div>

          <Button onClick={() => runPrediction()} disabled={loading} className="w-full">
            {loading ? 'Running Inference...' : 'Predict Occupancy'}
          </Button>
        </Card>

        {/* Prediction Output */}
        <Card className="lg:col-span-7 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Inference & Appliance Control Output</h2>
            {selectedSample && (
              <Badge variant={selectedSample.actual_occupancy === 1 ? 'sage' : 'neutral'}>
                Dataset Ground Truth: {selectedSample.actual_occupancy === 1 ? 'Occupied (1)' : 'Unoccupied (0)'}
              </Badge>
            )}
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3.5 text-sm text-rose-700 dark:text-rose-300 flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div>
                <strong>Input Validation Error:</strong> {error}
              </div>
            </div>
          )}

          {!result && !error && (
            <div className="sense-subtle rounded-lg p-8 text-center text-sm text-[var(--text-secondary)]">
              Select a preset or click <strong>Predict Occupancy</strong> to run the trained ML pipeline.
            </div>
          )}

          {result && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="sense-subtle rounded-lg p-4">
                  <div className="text-xs text-[var(--text-secondary)]">Predicted State</div>
                  <div className="text-xl font-semibold mt-1">{result.occupancy_status}</div>
                </div>
                <div className="sense-subtle rounded-lg p-4">
                  <div className="text-xs text-[var(--text-secondary)]">Estimated Probability</div>
                  <div className="text-xl font-semibold mt-1">
                    {result.probability !== null ? `${(result.probability * 100).toFixed(2)}%` : 'N/A (Deterministic)'}
                  </div>
                </div>
                <div className="sense-subtle rounded-lg p-4">
                  <div className="text-xs text-[var(--text-secondary)]">HumidityRatio Used</div>
                  <div className="text-xl font-semibold mt-1">{result.humidity_ratio_used.toFixed(6)}</div>
                  <div className="text-[11px] text-[var(--text-secondary)]">
                    {result.humidity_ratio_derived ? 'Derived psychrometrically' : 'Provided explicitly'}
                  </div>
                </div>
              </div>

              {result.warnings.length > 0 && (
                <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-200 space-y-1">
                  <strong>Out-of-Distribution / Sensor Warnings:</strong>
                  {result.warnings.map((w, i) => (
                    <div key={i}>• {w}</div>
                  ))}
                </div>
              )}

              <div className="rounded-lg border border-[var(--border-subtle)] p-4 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                    Simulated Appliance Recommendation
                  </span>
                  <Badge variant={result.uncertain ? 'amber' : result.prediction === 1 ? 'sage' : 'neutral'}>
                    {result.appliance_recommendation.controller_mode}
                  </Badge>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm pt-1">
                  <div>
                    <span className="text-xs text-[var(--text-secondary)]">Lighting:</span>{' '}
                    <strong>{result.appliance_recommendation.lighting}</strong>
                  </div>
                  <div>
                    <span className="text-xs text-[var(--text-secondary)]">HVAC:</span>{' '}
                    <strong>{result.appliance_recommendation.hvac}</strong>
                  </div>
                </div>
                <p className="text-xs text-[var(--text-secondary)] pt-1">
                  {result.appliance_recommendation.reason}
                </p>
                <p className="text-[11px] text-[var(--text-secondary)] italic">
                  {result.appliance_recommendation.safety_note}
                </p>
              </div>

              <div className="text-xs text-[var(--text-secondary)]">
                <strong>Model Explanation:</strong> {result.explanation}
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

