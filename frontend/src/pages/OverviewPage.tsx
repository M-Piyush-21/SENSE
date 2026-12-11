import { useEffect, useState } from 'react';
import {
  Activity,
  Cpu,
  Droplets,
  Fan,
  Lightbulb,
  ShieldCheck,
  Sun,
  Thermometer,
  Wind,
  Zap,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, PredictionResult, SimulationSample } from '../lib/api';
import { Badge, Card, SectionHeader, StatCard } from '../components/ui';

export function OverviewPage({ onNavigate }: { onNavigate: (page: string) => void }) {
  const [health, setHealth] = useState<any>(null);
  const [metrics, setMetrics] = useState<any>(null);
  const [energy, setEnergy] = useState<any>(null);
  const [samples, setSamples] = useState<SimulationSample[]>([]);
  const [activeSampleIdx, setActiveSampleIdx] = useState(0);
  const [livePred, setLivePred] = useState<PredictionResult | null>(null);
  const [series, setSeries] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      api.health(),
      api.modelsMetrics(),
      api.calculateEnergy({}),
      api.samples(),
      api.analyticsTimeseries('test1'),
    ])
      .then(([h, m, e, s, ts]) => {
        setHealth(h);
        setMetrics(m);
        setEnergy(e);
        setSamples(s.samples);
        setSeries(ts.series.slice(0, 120));
        if (s.samples.length > 0) {
          const first = s.samples[0];
          api
            .predict({
              Temperature: first.Temperature,
              Humidity: first.Humidity,
              Light: first.Light,
              CO2: first.CO2,
              HumidityRatio: first.HumidityRatio,
              model_name: 'logistic_regression',
            })
            .then(setLivePred)
            .catch(() => {});
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  const currentSample = samples[activeSampleIdx];

  const handleCycleSample = async () => {
    if (samples.length === 0) return;
    const nextIdx = (activeSampleIdx + 1) % samples.length;
    setActiveSampleIdx(nextIdx);
    const s = samples[nextIdx];
    try {
      const res = await api.predict({
        Temperature: s.Temperature,
        Humidity: s.Humidity,
        Light: s.Light,
        CO2: s.CO2,
        HumidityRatio: s.HumidityRatio,
        model_name: 'logistic_regression',
      });
      setLivePred(res);
    } catch {}
  };

  const deployedModelKey = metrics?.selected_deployment_model ?? 'logistic_regression';
  const deployedTest1 = metrics?.test1?.[deployedModelKey];
  const deployedTest2 = metrics?.test2?.[deployedModelKey];

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Classroom Occupancy Overview"
        description="Privacy-first environmental intelligence for classroom lighting and HVAC optimization. Simulated readings replayed from the UCI dataset."
        actions={
          <>
            <Badge variant="sage">
              <ShieldCheck className="w-3.5 h-3.5" />
              100% Camera-Free
            </Badge>
            <button
              onClick={handleCycleSample}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium hover:bg-[var(--bg-subtle)] cursor-pointer"
            >
              Simulate Next Classroom Reading
            </button>
          </>
        }
      />

      {error && (
        <Card className="border-rose-500/40 bg-rose-500/5 text-sm text-rose-700 dark:text-rose-300">
          Backend connection error: {error}. Start FastAPI on port 8000 to view live telemetry.
        </Card>
      )}

      {/* Primary KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          title="Simulated Classroom State"
          value={livePred?.occupancy_status ?? 'Loading...'}
          subtitle={
            livePred?.probability !== null && livePred?.probability !== undefined
              ? `P(Occupied) = ${(livePred.probability * 100).toFixed(1)}% · Actual: ${
                  currentSample?.actual_occupancy === 1 ? 'Occupied' : 'Unoccupied'
                }`
              : 'Awaiting reading'
          }
          icon={<Activity className="w-4 h-4 text-[var(--accent-sage)]" />}
          badge={
            livePred ? (
              <Badge variant={livePred.prediction === 1 ? 'sage' : 'neutral'}>
                {livePred.prediction === 1 ? 'Occupied' : 'Vacant'}
              </Badge>
            ) : null
          }
        />
        <StatCard
          title="Simulated Lighting & HVAC"
          value={livePred?.prediction === 1 ? 'Active (ON)' : 'Eligible OFF'}
          subtitle={livePred?.appliance_recommendation.controller_mode ?? 'Software simulation only'}
          icon={<Lightbulb className="w-4 h-4 text-amber-500" />}
          badge={
            <div className="flex gap-1">
              <Badge variant={livePred?.prediction === 1 ? 'sage' : 'neutral'}>
                <Lightbulb className="w-3 h-3" /> {livePred?.prediction === 1 ? 'ON' : 'OFF'}
              </Badge>
              <Badge variant={livePred?.prediction === 1 ? 'sage' : 'neutral'}>
                <Fan className="w-3 h-3" /> {livePred?.prediction === 1 ? 'ON' : 'OFF'}
              </Badge>
            </div>
          }
        />
        <StatCard
          title="Selected ML Model"
          value="Logistic Regression"
          subtitle={
            deployedTest1 && deployedTest2
              ? `Test 1 F1: ${(deployedTest1.f1_score * 100).toFixed(1)}% · Test 2 F1: ${(
                  deployedTest2.f1_score * 100
                ).toFixed(1)}%`
              : 'StandardScaler + LR'
          }
          icon={<Cpu className="w-4 h-4 text-[var(--accent-sage)]" />}
        />
        <StatCard
          title="Est. Monthly Energy Savings"
          value={
            energy
              ? `${energy.mode1_assumption_based.energy_saved_kwh.monthly.toLocaleString()} kWh`
              : '—'
          }
          subtitle={
            energy
              ? `₹${energy.mode1_assumption_based.cost_saved_inr.monthly.toLocaleString()} / month (10 rooms, theoretical)`
              : 'Calculating...'
          }
          icon={<Zap className="w-4 h-4 text-emerald-600" />}
        />
      </div>

      {/* Simulated Environmental Sensor Strip */}
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="text-sm font-semibold">Simulated Classroom Sensor Telemetry</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Source: {currentSample?.source ?? 'datatraining.txt'} ({currentSample?.date ?? '—'}) · Labeled simulation, not live IoT hardware
            </p>
          </div>
          <Badge variant={health?.status === 'healthy' ? 'sage' : 'amber'}>
            API: {health?.status ?? 'checking'}
          </Badge>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div className="sense-subtle rounded-lg p-3.5">
            <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
              <Thermometer className="w-3.5 h-3.5" /> Temperature
            </div>
            <div className="text-lg font-semibold mt-1">
              {currentSample ? `${currentSample.Temperature.toFixed(2)} °C` : '—'}
            </div>
          </div>
          <div className="sense-subtle rounded-lg p-3.5">
            <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
              <Droplets className="w-3.5 h-3.5" /> Relative Humidity
            </div>
            <div className="text-lg font-semibold mt-1">
              {currentSample ? `${currentSample.Humidity.toFixed(2)} %` : '—'}
            </div>
          </div>
          <div className="sense-subtle rounded-lg p-3.5">
            <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
              <Sun className="w-3.5 h-3.5" /> Light Intensity
            </div>
            <div className="text-lg font-semibold mt-1">
              {currentSample ? `${currentSample.Light.toFixed(1)} lux` : '—'}
            </div>
          </div>
          <div className="sense-subtle rounded-lg p-3.5">
            <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
              <Wind className="w-3.5 h-3.5" /> CO2 Concentration
            </div>
            <div className="text-lg font-semibold mt-1">
              {currentSample ? `${currentSample.CO2.toFixed(1)} ppm` : '—'}
            </div>
          </div>
        </div>
      </Card>

      {/* Trend Chart + System Explanation */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Card className="lg:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold">Environmental Sensor Trend (Test 1 Replay)</h2>
              <p className="text-xs text-[var(--text-secondary)]">
                CO2 (ppm) and Light (lux) dynamics across chronological observations
              </p>
            </div>
            <button
              onClick={() => onNavigate('analytics')}
              className="text-xs font-medium text-[var(--accent-sage)] hover:underline cursor-pointer"
            >
              Open Full Analytics →
            </button>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={series}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis
                  dataKey="date"
                  tickFormatter={(v) => String(v).slice(11, 16)}
                  minTickGap={25}
                  fontSize={11}
                />
                <YAxis fontSize={11} />
                <Tooltip />
                <Area
                  type="monotone"
                  dataKey="CO2"
                  stroke="#3b6650"
                  fill="#3b6650"
                  fillOpacity={0.15}
                  name="CO2 (ppm)"
                />
                <Area
                  type="monotone"
                  dataKey="Light"
                  stroke="#d97706"
                  fill="#d97706"
                  fillOpacity={0.12}
                  name="Light (lux)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="flex flex-col justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold mb-2">How SENSE Works</h2>
            <ol className="space-y-2.5 text-xs text-[var(--text-secondary)] list-decimal list-inside">
              <li>
                <strong className="text-[var(--text-primary)]">Environmental Sensing:</strong> Reads
                Temperature, Humidity, Light, CO2, and HumidityRatio — zero cameras or microphones.
              </li>
              <li>
                <strong className="text-[var(--text-primary)]">ML Classification:</strong> Standardizes
                features using training statistics and predicts occupancy probability.
              </li>
              <li>
                <strong className="text-[var(--text-primary)]">Appliance Controller:</strong> Applies a
                5-minute vacancy delay, AC restart lock, and sensor-fault failsafe.
              </li>
              <li>
                <strong className="text-[var(--text-primary)]">Energy Intelligence:</strong> Estimates
                avoided kWh and cost savings with transparent assumptions.
              </li>
            </ol>
          </div>
          <div className="flex flex-wrap gap-2 pt-2 border-t border-[var(--border-subtle)]">
            <button
              onClick={() => onNavigate('predict')}
              className="text-xs font-medium text-[var(--accent-sage)] hover:underline cursor-pointer"
            >
              Try Live Prediction →
            </button>
            <button
              onClick={() => onNavigate('agents')}
              className="text-xs font-medium text-[var(--accent-sage)] hover:underline cursor-pointer"
            >
              Compare AI Agents →
            </button>
          </div>
        </Card>
      </div>
    </div>
  );
}

