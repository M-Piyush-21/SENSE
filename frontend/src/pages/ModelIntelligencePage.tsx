import { useEffect, useState } from 'react';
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

export function ModelIntelligencePage() {
  const [comp, setComp] = useState<any>(null);
  const [fi, setFi] = useState<any>(null);
  const [split, setSplit] = useState<'test1' | 'test2'>('test1');

  useEffect(() => {
    api.modelsComparison().then(setComp).catch(() => {});
    api.featureImportance().then(setFi).catch(() => {});
  }, []);

  if (!comp) {
    return <div className="text-sm text-[var(--text-secondary)]">Loading model evaluation artifacts...</div>;
  }

  const activeResults = comp[split];
  const modelKeys = Object.keys(activeResults);
  const chartData = modelKeys.map((k) => ({
    name: activeResults[k].display_name,
    Accuracy: Number((activeResults[k].accuracy * 100).toFixed(2)),
    Precision: Number((activeResults[k].precision * 100).toFixed(2)),
    Recall: Number((activeResults[k].recall * 100).toFixed(2)),
    F1: Number((activeResults[k].f1_score * 100).toFixed(2)),
  }));

  const scaling = comp.scaling_experiment;
  const distEx = scaling.distance_example;

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Model Intelligence & Generalisation"
        description="Complete evaluation of Logistic Regression, KNN (Unscaled & Scaled), Decision Tree, and Simple Reflex Agent across Test 1 and frozen held-out Test 2."
        actions={
          <div className="flex gap-2">
            <button
              onClick={() => setSplit('test1')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border cursor-pointer ${
                split === 'test1'
                  ? 'bg-[var(--accent-sage)] text-white border-transparent'
                  : 'bg-[var(--bg-surface)] border-[var(--border-subtle)]'
              }`}
            >
              Test 1 (Validation · 2,665 rows)
            </button>
            <button
              onClick={() => setSplit('test2')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border cursor-pointer ${
                split === 'test2'
                  ? 'bg-[var(--accent-sage)] text-white border-transparent'
                  : 'bg-[var(--bg-surface)] border-[var(--border-subtle)]'
              }`}
            >
              Test 2 (Held-Out · 9,752 rows)
            </button>
          </div>
        }
      />

      {/* Metrics Table */}
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h2 className="text-sm font-semibold">Classifier Evaluation Table ({split.toUpperCase()})</h2>
          <Badge variant="sage">Deployment Model: Logistic Regression</Badge>
        </div>
        <div className="sense-table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall (Occ.)</th>
                <th>F1 Score</th>
                <th>ROC-AUC</th>
                <th>CM (TN / FP / FN / TP)</th>
                <th>Test 2 Δ F1</th>
              </tr>
            </thead>
            <tbody>
              {modelKeys.map((k) => {
                const m = activeResults[k];
                const cm = m.confusion_matrix;
                const delta = comp.generalisation_deltas_pp[k]?.f1_diff_pp ?? 0;
                return (
                  <tr key={k}>
                    <td className="font-medium">{m.display_name}</td>
                    <td>{(m.accuracy * 100).toFixed(2)}%</td>
                    <td>{(m.precision * 100).toFixed(2)}%</td>
                    <td className="font-semibold text-[var(--accent-sage)]">{(m.recall * 100).toFixed(2)}%</td>
                    <td className="font-semibold">{(m.f1_score * 100).toFixed(2)}%</td>
                    <td>{m.roc_auc !== null ? m.roc_auc.toFixed(4) : '—'}</td>
                    <td className="text-xs font-mono">
                      {cm.tn} / {cm.fp} / {cm.fn} / {cm.tp}
                    </td>
                    <td>
                      <Badge variant={delta >= 0 ? 'sage' : 'amber'}>
                        {delta >= 0 ? `+${delta} pp` : `${delta} pp`}
                      </Badge>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Bar Chart + Feature Importance */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <h2 className="text-sm font-semibold mb-1">Performance Comparison ({split.toUpperCase()})</h2>
          <p className="text-xs text-[var(--text-secondary)] mb-4">
            Occupied-class Recall is prioritized so appliances do not switch off while students are present.
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="name" fontSize={10} interval={0} angle={-10} textAnchor="end" height={45} />
                <YAxis domain={[40, 100]} unit="%" fontSize={11} />
                <Tooltip />
                <Bar dataKey="Recall" fill="#3b6650" radius={[3, 3, 0, 0]} />
                <Bar dataKey="F1" fill="#64748b" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <h2 className="text-sm font-semibold mb-1">Logistic Regression Coefficients & Decision Tree Importance</h2>
          <p className="text-xs text-[var(--text-secondary)] mb-3">
            Standardized coefficients show each sensor&apos;s directional impact on occupancy probability.
          </p>
          <div className="sense-table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>LR Coef (z-score)</th>
                  <th>LR Odds Ratio</th>
                  <th>DT Importance</th>
                </tr>
              </thead>
              <tbody>
                {fi?.logistic_regression_coefficients?.map((row: any, i: number) => (
                  <tr key={row.feature}>
                    <td className="font-medium">{row.feature}</td>
                    <td>{row.coefficient.toFixed(4)}</td>
                    <td>{row.odds_ratio.toFixed(4)}</td>
                    <td>{fi.decision_tree_importance?.[i]?.importance?.toFixed(4) ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      {/* Feature Scaling Experiment (MLB-CO1) */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold">Feature Scaling Experiment (MLB-CO1): StandardScaler & KNN</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Formula: z = (x − μ) / σ fit exclusively on datatraining.txt (k = {scaling.k}).
            </p>
          </div>
          <Badge variant="neutral">Honest Empirical Finding</Badge>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="sense-subtle rounded-lg p-4 space-y-2">
            <div className="font-semibold text-sm">Unscaled vs Scaled Euclidean Distance Example</div>
            <p className="text-[var(--text-secondary)]">
              Comparing an actual occupied row vs unoccupied row: before scaling, CO2 and Light contribute{' '}
              <strong>
                {(
                  distEx.unscaled_sq_contribution_pct.CO2 + distEx.unscaled_sq_contribution_pct.Light
                ).toFixed(2)}
                %
              </strong>{' '}
              of squared Euclidean distance, while HumidityRatio contributes{' '}
              <strong>{distEx.unscaled_sq_contribution_pct.HumidityRatio.toExponential(2)}%</strong>.
            </p>
            <p className="text-[var(--text-secondary)]">
              After StandardScaler, contributions balance across sensors (CO2:{' '}
              {distEx.scaled_sq_contribution_pct.CO2.toFixed(1)}%, Light:{' '}
              {distEx.scaled_sq_contribution_pct.Light.toFixed(1)}%, Temp:{' '}
              {distEx.scaled_sq_contribution_pct.Temperature.toFixed(1)}%).
            </p>
          </div>
          <div className="sense-subtle rounded-lg p-4 space-y-2">
            <div className="font-semibold text-sm">Why Unscaled KNN Scored Higher Here</div>
            <p className="text-[var(--text-secondary)]">
              On Test 1, KNN Unscaled achieved <strong>{(scaling.test1_unscaled.f1_score * 100).toFixed(2)}% F1</strong>{' '}
              vs Scaled <strong>{(scaling.test1_scaled.f1_score * 100).toFixed(2)}% F1</strong>. Because Light and CO2
              carry the strongest occupancy signal, unscaled variance implicitly suppresses Temperature/Humidity drift
              across days — proving scaling must be evaluated empirically rather than assumed.
            </p>
          </div>
        </div>
      </Card>

      {/* Sensor Ablation & Threshold Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <h2 className="text-sm font-semibold mb-1">Sensor Ablation Experiment (Test 1)</h2>
          <p className="text-xs text-[var(--text-secondary)] mb-3">
            Tests multi-sensor resilience when Light or CO2 is removed.
          </p>
          <div className="sense-table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Sensor Subset</th>
                  <th>Accuracy</th>
                  <th>Recall</th>
                  <th>F1 Score</th>
                </tr>
              </thead>
              <tbody>
                {comp.sensor_ablation.map((row: any) => (
                  <tr key={row.experiment}>
                    <td className="font-medium">{row.experiment}</td>
                    <td>{(row.accuracy * 100).toFixed(2)}%</td>
                    <td>{(row.recall * 100).toFixed(2)}%</td>
                    <td>{(row.f1_score * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card>
          <h2 className="text-sm font-semibold mb-1">Classification Threshold Trade-off (Chronological Val)</h2>
          <p className="text-xs text-[var(--text-secondary)] mb-3">
            Lower thresholds reduce False Negatives (missed occupancy) at a small precision trade-off.
          </p>
          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={comp.threshold_analysis}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="threshold" fontSize={11} />
                <YAxis domain={[0.5, 1]} fontSize={11} />
                <Tooltip />
                <Line type="monotone" dataKey="recall" stroke="#3b6650" strokeWidth={2} name="Recall" />
                <Line type="monotone" dataKey="precision" stroke="#64748b" strokeWidth={2} name="Precision" />
                <Line type="monotone" dataKey="f1_score" stroke="#d97706" strokeWidth={2} name="F1" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
}

