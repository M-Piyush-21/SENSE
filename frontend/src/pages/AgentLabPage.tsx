import { useEffect, useState } from 'react';
import { Bot, BrainCircuit, CheckCircle2, Sliders } from 'lucide-react';
import { api } from '../lib/api';
import { Badge, Button, Card, SectionHeader } from '../components/ui';

export function AgentLabPage() {
  const [reading, setReading] = useState({
    Temperature: '21.8',
    Humidity: '27.0',
    Light: '420.0',
    CO2: '460.0',
  });
  const [comparison, setComparison] = useState<any>(null);
  const [metrics, setMetrics] = useState<any>(null);
  const [feedbackLabel, setFeedbackLabel] = useState<0 | 1>(0);
  const [feedbackStatus, setFeedbackStatus] = useState<string | null>(null);
  const [controllerInput, setControllerInput] = useState({
    mode: 'auto' as 'auto' | 'manual',
    manual_lights_on: true,
    manual_hvac_on: true,
    continuous_vacant_seconds: 180,
    vacancy_delay_seconds: 300,
    seconds_since_ac_off: 600,
    ac_min_restart_seconds: 300,
    sensor_valid: true,
  });
  const [controllerResult, setControllerResult] = useState<any>(null);

  const runComparison = async (custom?: typeof reading) => {
    const r = custom ?? reading;
    try {
      const res = await api.compareAgents({
        Temperature: Number(r.Temperature),
        Humidity: Number(r.Humidity),
        Light: Number(r.Light),
        CO2: Number(r.CO2),
      });
      setComparison(res);
      const ctrl = await api.simulateController({
        ...controllerInput,
        predicted_occupancy: res.learning_agent.prediction,
        probability: res.learning_agent.probability,
      });
      setControllerResult(ctrl);
    } catch {}
  };

  useEffect(() => {
    api.modelsMetrics().then(setMetrics).catch(() => {});
    runComparison();
  }, []);

  const handleFeedback = async (retrain: boolean) => {
    setFeedbackStatus(null);
    try {
      const res = await api.submitFeedback({
        Temperature: Number(reading.Temperature),
        Humidity: Number(reading.Humidity),
        Light: Number(reading.Light),
        CO2: Number(reading.CO2),
        verified_occupancy: feedbackLabel,
        retrain,
      });
      setFeedbackStatus(
        `Recorded anonymized feedback (total: ${res.total_feedback_count}).` +
          (res.retrain_result?.retrained ? ` Controlled retrain completed (${res.retrain_result.total_training_rows} rows).` : '')
      );
    } catch (err: any) {
      setFeedbackStatus(`Error: ${err.message}`);
    }
  };

  const reflexTest2 = metrics?.test2?.simple_reflex_agent;
  const lrTest2 = metrics?.test2?.logistic_regression;

  return (
    <div className="space-y-6">
      <SectionHeader
        title="AI Agent Lab (FDS-CO1)"
        description="Side-by-side comparison of the Simple Reflex Agent vs Learning Agent on identical sensor inputs, plus PEAS framework, verified feedback, and vacancy-delay simulation."
      />

      {/* Shared Sensor Input Bar */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold">Shared Sensor Input (Both Agents Receive Identical Readings)</h2>
          <div className="flex flex-wrap gap-2">
            <Button
              variant="secondary"
              className="text-xs px-2.5 py-1"
              onClick={() => {
                const next = { Temperature: '21.8', Humidity: '27.0', Light: '420.0', CO2: '450.0' };
                setReading(next);
                runComparison(next);
              }}
            >
              Daylight Empty Room Trap
            </Button>
            <Button
              variant="secondary"
              className="text-xs px-2.5 py-1"
              onClick={() => {
                const next = { Temperature: '20.4', Humidity: '28.5', Light: '0.0', CO2: '820.0' };
                setReading(next);
                runComparison(next);
              }}
            >
              Residual CO2 Trap
            </Button>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 items-end">
          {(['Temperature', 'Humidity', 'Light', 'CO2'] as const).map((k) => (
            <div key={k}>
              <label className="block text-xs text-[var(--text-secondary)] mb-1">{k}</label>
              <input
                type="number"
                step="any"
                value={reading[k]}
                onChange={(e) => setReading({ ...reading, [k]: e.target.value })}
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-sm"
              />
            </div>
          ))}
          <Button onClick={() => runComparison()}>Compare Agents</Button>
        </div>
      </Card>

      {/* Side-by-Side Comparison */}
      {comparison && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Card className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <Bot className="w-4 h-4 text-amber-500" /> Simple Reflex Agent
              </div>
              <Badge variant={comparison.reflex_agent.prediction === 1 ? 'amber' : 'neutral'}>
                {comparison.reflex_agent.status}
              </Badge>
            </div>
            <p className="text-xs text-[var(--text-secondary)]">{comparison.reflex_agent.explanation}</p>
            <div className="sense-subtle rounded-lg p-3 text-xs space-y-1">
              <div>
                <strong>Frozen Rules:</strong> Light &gt; 350 lux OR CO2 &gt; 750 ppm
              </div>
              <div>
                <strong>Held-Out Test 2:</strong>{' '}
                {reflexTest2
                  ? `Acc ${(reflexTest2.accuracy * 100).toFixed(1)}% · Prec ${(reflexTest2.precision * 100).toFixed(
                      1
                    )}% · Rec ${(reflexTest2.recall * 100).toFixed(1)}%`
                  : '—'}
              </div>
            </div>
          </Card>

          <Card className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <BrainCircuit className="w-4 h-4 text-[var(--accent-sage)]" /> Learning Agent (ML)
              </div>
              <Badge variant={comparison.learning_agent.prediction === 1 ? 'sage' : 'neutral'}>
                {comparison.learning_agent.status} (
                {comparison.learning_agent.probability !== null
                  ? `${(comparison.learning_agent.probability * 100).toFixed(1)}%`
                  : '—'}
                )
              </Badge>
            </div>
            <p className="text-xs text-[var(--text-secondary)]">{comparison.learning_agent.explanation}</p>
            <div className="sense-subtle rounded-lg p-3 text-xs space-y-1">
              <div>
                <strong>4 Components:</strong> Performance (LR), Critic, Problem Generator, Learning Element
              </div>
              <div>
                <strong>Held-Out Test 2:</strong>{' '}
                {lrTest2
                  ? `Acc ${(lrTest2.accuracy * 100).toFixed(1)}% · Prec ${(lrTest2.precision * 100).toFixed(
                      1
                    )}% · Rec ${(lrTest2.recall * 100).toFixed(1)}%`
                  : '—'}
              </div>
            </div>
          </Card>
        </div>
      )}

      {comparison && (
        <Card className="text-xs text-[var(--text-secondary)]">
          <strong className="text-[var(--text-primary)]">Why they agree or differ:</strong>{' '}
          {comparison.difference_explanation}
        </Card>
      )}

      {/* Controller Vacancy Delay & Verified Feedback */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card className="space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Sliders className="w-4 h-4 text-[var(--accent-sage)]" /> Vacancy Delay & Controller Simulation
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block text-[var(--text-secondary)] mb-1">Mode</label>
              <select
                value={controllerInput.mode}
                onChange={(e) => setControllerInput({ ...controllerInput, mode: e.target.value as any })}
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5"
              >
                <option value="auto">Automatic</option>
                <option value="manual">Manual Override</option>
              </select>
            </div>
            <div>
              <label className="block text-[var(--text-secondary)] mb-1">Continuous Vacant (sec)</label>
              <input
                type="number"
                value={controllerInput.continuous_vacant_seconds}
                onChange={(e) =>
                  setControllerInput({ ...controllerInput, continuous_vacant_seconds: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5"
              />
            </div>
          </div>
          <Button variant="secondary" onClick={() => runComparison()} className="text-xs">
            Simulate Controller State
          </Button>
          {controllerResult && (
            <div className="sense-subtle rounded-lg p-3 text-xs space-y-1">
              <div>
                <strong>State:</strong> {controllerResult.controller_state} |{' '}
                <strong>Lights:</strong> {controllerResult.lights_on ? 'ON' : 'OFF'} |{' '}
                <strong>HVAC:</strong> {controllerResult.hvac_on ? 'ON' : 'OFF'}
              </div>
              <div className="text-[var(--text-secondary)]">{controllerResult.reason}</div>
            </div>
          )}
        </Card>

        <Card className="space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <CheckCircle2 className="w-4 h-4 text-[var(--accent-sage)]" /> Learning Agent Verified Feedback (Privacy-Safe)
          </div>
          <p className="text-xs text-[var(--text-secondary)]">
            Submit a verified binary label (no personal data) stored separately from the UCI dataset. The deployed model
            only updates when controlled retraining is explicitly triggered.
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={feedbackLabel}
              onChange={(e) => setFeedbackLabel(Number(e.target.value) as 0 | 1)}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs"
            >
              <option value={1}>Verified: Occupied (1)</option>
              <option value={0}>Verified: Unoccupied (0)</option>
            </select>
            <Button variant="secondary" onClick={() => handleFeedback(false)} className="text-xs">
              Save Verified Feedback
            </Button>
            <Button onClick={() => handleFeedback(true)} className="text-xs">
              Save & Controlled Retrain
            </Button>
          </div>
          {feedbackStatus && <div className="text-xs text-[var(--accent-sage)]">{feedbackStatus}</div>}
        </Card>
      </div>

      {/* PEAS Framework */}
      <Card>
        <h2 className="text-sm font-semibold mb-3">PEAS Framework & Environment Classification</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="sense-subtle rounded-lg p-3">
            <strong className="block mb-1">Performance Measure</strong>
            Accuracy, Occupied-class Recall, Energy savings (kWh), Occupant comfort, Privacy preservation.
          </div>
          <div className="sense-subtle rounded-lg p-3">
            <strong className="block mb-1">Environment</strong>
            College classrooms, ambient weather, occupants, lighting, HVAC. Partially observable, dynamic, sequential,
            stochastic, continuous.
          </div>
          <div className="sense-subtle rounded-lg p-3">
            <strong className="block mb-1">Actuators</strong>
            Simulated lighting relay, simulated HVAC controller, and manual override switch.
          </div>
          <div className="sense-subtle rounded-lg p-3">
            <strong className="block mb-1">Sensors</strong>
            Temperature (°C), Relative Humidity (%), Light (lux), CO2 (ppm), HumidityRatio.
          </div>
        </div>
      </Card>
    </div>
  );
}

