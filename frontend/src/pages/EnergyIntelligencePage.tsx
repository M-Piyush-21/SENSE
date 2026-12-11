import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../lib/api';
import { Badge, Button, Card, SectionHeader, StatCard } from '../components/ui';

export function EnergyIntelligencePage() {
  const [params, setParams] = useState({
    classrooms: 10,
    lights_per_room: 10,
    watts_per_light: 20,
    acs_per_room: 2,
    watts_per_ac: 1500,
    avoidable_hours_per_day: 3,
    operating_days_per_month: 26,
    tariff_inr_per_kwh: 10,
    ac_duty_cycle: 1.0,
    dataset_split: 'test2' as 'train' | 'test1' | 'test2',
    vacancy_delay_seconds: 300,
  });
  const [result, setResult] = useState<any>(null);

  const calculate = async (nextParams = params) => {
    try {
      const res = await api.calculateEnergy(nextParams);
      setResult(res);
    } catch {}
  };

  useEffect(() => {
    calculate();
  }, []);

  const m1 = result?.mode1_assumption_based;
  const m2 = result?.mode2_dataset_replay;

  const chartData = m1
    ? [
        {
          name: 'Daily kWh',
          Baseline: m1.baseline_vs_sense_daily.always_on_8h_kwh,
          WithSENSE: m1.baseline_vs_sense_daily.with_sense_kwh,
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Energy Intelligence & Savings Estimator"
        description="Interactive Mode 1 (theoretical assumption-based) and Mode 2 (dataset-replay simulated) energy and cost savings calculator."
        actions={<Badge variant="amber">Estimates Only — Not Measured Utility Bills</Badge>}
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Controls */}
        <Card className="lg:col-span-5 space-y-3">
          <h2 className="text-sm font-semibold">Campus & Classroom Assumptions</h2>
          <div className="grid grid-cols-2 gap-3 text-xs">
            {[
              { key: 'classrooms', label: 'Classrooms' },
              { key: 'lights_per_room', label: 'LED Lights / Room' },
              { key: 'watts_per_light', label: 'Watts / LED Light' },
              { key: 'acs_per_room', label: 'AC Units / Room' },
              { key: 'watts_per_ac', label: 'Watts / AC Unit' },
              { key: 'avoidable_hours_per_day', label: 'Empty Hours / Day' },
              { key: 'operating_days_per_month', label: 'Operating Days / Mo' },
              { key: 'tariff_inr_per_kwh', label: 'Tariff (₹ / kWh)' },
              { key: 'ac_duty_cycle', label: 'AC Duty Cycle (0.1–1.0)' },
              { key: 'vacancy_delay_seconds', label: 'Vacancy Delay (sec)' },
            ].map((f) => (
              <div key={f.key}>
                <label className="block text-[var(--text-secondary)] mb-1">{f.label}</label>
                <input
                  type="number"
                  step="any"
                  value={(params as any)[f.key]}
                  onChange={(e) => setParams({ ...params, [f.key]: Number(e.target.value) })}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-sm"
                />
              </div>
            ))}
          </div>
          <div>
            <label className="block text-xs text-[var(--text-secondary)] mb-1">Mode 2 Replay Dataset</label>
            <select
              value={params.dataset_split}
              onChange={(e) => setParams({ ...params, dataset_split: e.target.value as any })}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-sm"
            >
              <option value="test2">Held-Out Test 2 (9,752 rows)</option>
              <option value="test1">Test 1 (2,665 rows)</option>
              <option value="train">Training Set (8,143 rows)</option>
            </select>
          </div>
          <Button onClick={() => calculate()} className="w-full">
            Recalculate Savings
          </Button>
        </Card>

        {/* Results */}
        <div className="lg:col-span-7 space-y-6">
          {m1 && (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <StatCard
                title="Daily Theoretical Savings"
                value={`${m1.energy_saved_kwh.daily} kWh`}
                subtitle={`₹${m1.cost_saved_inr.daily.toLocaleString()} / day`}
              />
              <StatCard
                title="Monthly Theoretical Savings"
                value={`${m1.energy_saved_kwh.monthly.toLocaleString()} kWh`}
                subtitle={`₹${m1.cost_saved_inr.monthly.toLocaleString()} / month`}
              />
              <StatCard
                title="Annual Theoretical Savings"
                value={`${m1.energy_saved_kwh.annual.toLocaleString()} kWh`}
                subtitle={`₹${m1.cost_saved_inr.annual.toLocaleString()} / year`}
              />
            </div>
          )}

          {m1 && (
            <Card>
              <h2 className="text-sm font-semibold mb-1">Always-On 8h Baseline vs SENSE (Daily kWh)</h2>
              <p className="text-xs text-[var(--text-secondary)] mb-4">
                Load per room: {m1.power_breakdown.total_kw_per_room} kW ({m1.power_breakdown.lighting_kw_per_room} kW
                lights + {m1.power_breakdown.ac_kw_per_room_effective} kW AC)
              </p>
              <div className="h-48 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                    <XAxis type="number" unit=" kWh" fontSize={11} />
                    <YAxis type="category" dataKey="name" fontSize={11} />
                    <Tooltip />
                    <Bar dataKey="Baseline" fill="#64748b" radius={[0, 4, 4, 0]} name="Always-On (8h)" />
                    <Bar dataKey="WithSENSE" fill="#3b6650" radius={[0, 4, 4, 0]} name="With SENSE" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          )}

          {m2 && (
            <Card className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold">{m2.label}</h2>
                <Badge variant="sage">Dataset Replay</Badge>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                <div className="sense-subtle rounded-lg p-3">
                  <div className="text-[var(--text-secondary)]">Actual Vacant</div>
                  <div className="font-semibold text-sm mt-0.5">{m2.durations_hours.actual_vacant} hrs</div>
                </div>
                <div className="sense-subtle rounded-lg p-3">
                  <div className="text-[var(--text-secondary)]">Correctly Avoided</div>
                  <div className="font-semibold text-sm mt-0.5">{m2.durations_hours.correctly_avoided_runtime} hrs</div>
                </div>
                <div className="sense-subtle rounded-lg p-3">
                  <div className="text-[var(--text-secondary)]">Incorrect Shutoff</div>
                  <div className="font-semibold text-sm mt-0.5">
                    {m2.durations_hours.incorrect_shutdown_duration} hrs
                  </div>
                </div>
                <div className="sense-subtle rounded-lg p-3">
                  <div className="text-[var(--text-secondary)]">Missed Savings</div>
                  <div className="font-semibold text-sm mt-0.5">
                    {m2.durations_hours.missed_saving_opportunities} hrs
                  </div>
                </div>
                <div className="sense-subtle rounded-lg p-3">
                  <div className="text-[var(--text-secondary)]">Simulated Savings ({params.classrooms} rooms)</div>
                  <div className="font-semibold text-sm mt-0.5">{m2.simulated_savings.scaled_rooms_kwh} kWh</div>
                </div>
                <div className="sense-subtle rounded-lg p-3">
                  <div className="text-[var(--text-secondary)]">Simulated Cost Saved</div>
                  <div className="font-semibold text-sm mt-0.5">
                    ₹{m2.simulated_savings.scaled_rooms_cost_inr.toLocaleString()}
                  </div>
                </div>
              </div>
              <p className="text-[11px] text-[var(--text-secondary)]">{result?.disclaimer}</p>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

