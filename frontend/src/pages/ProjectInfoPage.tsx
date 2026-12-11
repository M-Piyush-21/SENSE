import { Card, SectionHeader } from '../components/ui';

export function ProjectInfoPage() {
  return (
    <div className="space-y-6">
      <SectionHeader
        title="Project Information & Academic Mapping"
        description="SENSE — Privacy-First Occupancy Intelligence · B.Tech CSE Semester VII Case Study (FDS & MLB)."
      />

      <Card className="space-y-3">
        <h2 className="text-sm font-semibold">Course Outcome (CO) Mapping</h2>
        <div className="sense-table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Outcome</th>
                <th>Topic</th>
                <th>Implementation in SENSE</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="font-medium">FDS-CO1</td>
                <td>Agents & Environments</td>
                <td>Simple Reflex Agent vs 4-part Learning Agent, PEAS framework, environment classification</td>
              </tr>
              <tr>
                <td className="font-medium">FDS-CO3</td>
                <td>Exploratory Data Analysis</td>
                <td>Executed EDA notebook, time-series overlays, Pearson correlation, class comparisons</td>
              </tr>
              <tr>
                <td className="font-medium">MLB-CO1</td>
                <td>Feature Scaling</td>
                <td>StandardScaler (fit on train only), Euclidean distance example, KNN scaled vs unscaled</td>
              </tr>
              <tr>
                <td className="font-medium">MLB-CO2</td>
                <td>Classification</td>
                <td>Logistic Regression, KNN, and Decision Tree with chronological CV tuning</td>
              </tr>
              <tr>
                <td className="font-medium">MLB-CO5</td>
                <td>Generalisation</td>
                <td>Independent Test 1 validation and frozen held-out Test 2 distribution shift analysis</td>
              </tr>
              <tr>
                <td className="font-medium">FDS-CO5</td>
                <td>Surveillance & Misuse</td>
                <td>Camera-free architecture, one-page privacy policy, timetable-linkage risk analysis</td>
              </tr>
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Card className="space-y-2 text-xs text-[var(--text-secondary)]">
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">Dataset Attribution & Proxy Note</h2>
          <p>
            <strong>Citation:</strong> Candanedo, L. (2016). <em>Occupancy Detection</em>. UCI Machine Learning
            Repository. https://doi.org/10.24432/C5X01N (CC BY 4.0).
          </p>
          <p>
            The original dataset was collected in an office environment where ground-truth labels were captured using
            timestamped photographs. SENSE uses it strictly as a proxy for classroom occupancy; real classroom deployment
            would require local calibration, and our deployment architecture is 100% camera-free.
          </p>
        </Card>

        <Card className="space-y-2 text-xs text-[var(--text-secondary)]">
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">Deliverables & Documentation</h2>
          <ul className="space-y-1">
            <li>• <code>notebooks/01_eda_occupancy_detection.ipynb</code> (Executed EDA Notebook)</li>
            <li>• <code>notebooks/02_model_building_and_evaluation.ipynb</code> (Executed Model Notebook)</li>
            <li>• <code>docs/AGENT_DESIGN_NOTE.md</code> &amp; <code>docs/PRIVACY_POLICY_DRAFT.md</code></li>
            <li>• <code>docs/PROJECT_REPORT.md</code> &amp; <code>docs/VIVA_PREPARATION.md</code> (40+ Q&amp;As)</li>
          </ul>
        </Card>
      </div>
    </div>
  );
}

