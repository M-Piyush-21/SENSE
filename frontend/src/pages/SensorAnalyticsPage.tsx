import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../lib/api';
import { Badge, Card, SectionHeader } from '../components/ui';

const SENSORS = ['Light', 'CO2', 'Temperature', 'Humidity', 'HumidityRatio'] as const;

export function SensorAnalyticsPage() {
  const [split, setSplit] = useState<'train' | 'test1' | 'test2'>('train');
  const [sensor, setSensor] = useState<(typeof SENSORS)[number]>('CO2');
  const [overview, setOverview] = useState<any>(null);
  const [corr, setCorr] = useState<any>(null);
  const [series, setSeries] = useState<any[]>([]);
  const [maxPoints, setMaxPoints] = useState<number>(300);

  useEffect(() => {
    api.analyticsOverview().then(setOverview).catch(() => {});
    api.analyticsCorrelation().then(setCorr).catch(() => {});
  }, []);

  useEffect(() => {
    api.analyticsTimeseries(split).then((res) => setSeries(res.series)).catch(() => {});
  }, [split]);

  const filteredSeries = useMemo(() => series.slice(0, maxPoints), [series, maxPoints]);
  const quality = overview?.quality_reports?.[split];
  const hourly = overview?.hourly_profiles?.[split] ?? [];
  const classComp = overview?.class_comparison_train ?? {};
  const corrSplit = corr?.[split];

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Sensor Analytics & Exploratory Data Analysis"
        description="Interactive exploration of the UCI Occupancy Detection dataset (FDS-CO3): time-series dynamics, correlations, class distributions, and computed findings."
        actions={
          <div className="flex flex-wrap gap-2">
            <select
              value={split}
              onChange={(e) => setSplit(e.target.value as any)}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium"
            >
              <option value="train">Training Set (8,143 rows)</option>
              <option value="test1">Test 1 Set (2,665 rows)</option>
              <option value="test2">Test 2 Held-Out (9,752 rows)</option>
            </select>
            <select
              value={sensor}
              onChange={(e) => setSensor(e.target.value as any)}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium"
            >
              {SENSORS.map((s) => (
                <option key={s} value={s}>
                  Sensor: {s}
                </option>
              ))}
            </select>
          </div>
        }
      />

      {/* Data Quality Summary */}
      {quality && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <Card>
            <div className="text-xs text-[var(--text-secondary)]">Observations</div>
            <div className="text-xl font-semibold mt-1">{quality.rows.toLocaleString()}</div>
            <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">
              Chronological: {quality.is_chronological ? 'Verified' : 'No'}
            </div>
          </Card>
          <Card>
            <div className="text-xs text-[var(--text-secondary)]">Occupied Rate</div>
            <div className="text-xl font-semibold mt-1">{quality.occupancy_rate_pct}%</div>
            <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">
              {quality.occupancy_counts['1'].toLocaleString()} occupied / {quality.occupancy_counts['0'].toLocaleString()} empty
            </div>
          </Card>
          <Card>
            <div className="text-xs text-[var(--text-secondary)]">Missing / Invalid</div>
            <div className="text-xl font-semibold mt-1">0 / 0</div>
            <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">All 5 sensors valid</div>
          </Card>
          <Card>
            <div className="text-xs text-[var(--text-secondary)]">Repeated Sensor Rows</div>
            <div className="text-xl font-semibold mt-1">{quality.duplicate_sensor_rows}</div>
            <div className="text-[11px] text-[var(--text-secondary)] mt-0.5">Retained as valid time-series</div>
          </Card>
        </div>
      )}

      {/* Time-Series Chart with Occupancy Overlay */}
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="text-sm font-semibold">
              {sensor} Time-Series with Ground-Truth Occupancy Overlay ({split.toUpperCase()})
            </h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Showing first {filteredSeries.length} downsampled points · Adjust window slider
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span>Window:</span>
            <input
              type="range"
              min={60}
              max={Math.max(120, series.length)}
              step={30}
              value={maxPoints}
              onChange={(e) => setMaxPoints(Number(e.target.value))}
            />
          </div>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={filteredSeries}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
              <XAxis dataKey="date" tickFormatter={(v) => String(v).slice(5, 16)} minTickGap={30} fontSize={11} />
              <YAxis yAxisId="left" fontSize={11} />
              <YAxis yAxisId="right" orientation="right" domain={[0, 1]} ticks={[0, 1]} fontSize={11} />
              <Tooltip />
              <Line yAxisId="left" type="monotone" dataKey={sensor} stroke="#3b6650" dot={false} strokeWidth={1.8} />
              <Line
                yAxisId="right"
                type="stepAfter"
                dataKey="Occupancy"
                stroke="#d97706"
                dot={false}
                strokeWidth={1.3}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>

      {/* Hourly Profile + Correlation Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <h2 className="text-sm font-semibold mb-1">Hourly Occupancy Distribution ({split.toUpperCase()})</h2>
          <p className="text-xs text-[var(--text-secondary)] mb-4">Percentage of observations occupied by hour of day</p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={hourly}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="hour" fontSize={11} />
                <YAxis unit="%" fontSize={11} />
                <Tooltip />
                <Bar dataKey="occupancy_rate_pct" fill="#4d7c64" radius={[4, 4, 0, 0]} name="Occupancy %" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <h2 className="text-sm font-semibold mb-1">Pearson Correlation Matrix ({split.toUpperCase()})</h2>
          <p className="text-xs text-[var(--text-secondary)] mb-4">Linear correlation between sensors and Occupancy target</p>
          {corrSplit && (
            <div className="sense-table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Feature</th>
                    {corrSplit.columns.map((c: string) => (
                      <th key={c}>{c === 'HumidityRatio' ? 'HumRatio' : c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {corrSplit.columns.map((rowCol: string, rIdx: number) => (
                    <tr key={rowCol}>
                      <td className="font-medium">{rowCol}</td>
                      {corrSplit.matrix[rIdx].map((val: number, cIdx: number) => (
                        <td
                          key={cIdx}
                          className={
                            Math.abs(val) > 0.6 && rIdx !== cIdx
                              ? 'font-semibold text-[var(--accent-sage)]'
                              : ''
                          }
                        >
                          {val.toFixed(2)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>

      {/* Occupied vs Unoccupied Comparison + Findings */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <h2 className="text-sm font-semibold mb-3">Occupied vs Unoccupied Sensor Summary (Training)</h2>
          <div className="sense-table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Sensor</th>
                  <th>Empty Mean</th>
                  <th>Occupied Mean</th>
                  <th>Empty Median</th>
                  <th>Occupied Median</th>
                </tr>
              </thead>
              <tbody>
                {SENSORS.map((s) => {
                  const row = classComp[s];
                  if (!row) return null;
                  return (
                    <tr key={s}>
                      <td className="font-medium">{s}</td>
                      <td>{row.unoccupied.mean.toFixed(3)}</td>
                      <td>{row.occupied.mean.toFixed(3)}</td>
                      <td>{row.unoccupied.median.toFixed(3)}</td>
                      <td>{row.occupied.median.toFixed(3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Computed EDA Findings</h2>
            <Badge variant="sage">Actual Dataset Stats</Badge>
          </div>
          <ul className="space-y-2 text-xs text-[var(--text-secondary)]">
            {(overview?.findings ?? []).map((f: string, idx: number) => (
              <li key={idx} className="leading-relaxed">
                • {f}
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  );
}

