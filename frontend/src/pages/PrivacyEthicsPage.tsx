import { Badge, Card, SectionHeader } from '../components/ui';

export function PrivacyEthicsPage() {
  return (
    <div className="space-y-6">
      <SectionHeader
        title="Privacy & Responsible AI Ethics (FDS-CO5)"
        description="Why SENSE avoids cameras and microphones, what data is collected, remaining indirect risks, and proposed institutional safeguards."
        actions={<Badge variant="sage">Privacy-by-Design</Badge>}
      />

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Card className="space-y-2">
          <h2 className="text-sm font-semibold">Permitted Environmental Telemetry</h2>
          <ul className="text-xs text-[var(--text-secondary)] space-y-1.5">
            <li>• Room-level Temperature (°C) and Relative Humidity (%)</li>
            <li>• Ambient Light Intensity (lux) and CO2 concentration (ppm)</li>
            <li>• Derived HumidityRatio (kg water vapor / kg dry air)</li>
            <li>• Binary room occupancy prediction (0 = Empty, 1 = Occupied)</li>
          </ul>
        </Card>

        <Card className="space-y-2">
          <h2 className="text-sm font-semibold">Strictly Prohibited Personal Data</h2>
          <ul className="text-xs text-[var(--text-secondary)] space-y-1.5">
            <li>• No cameras, CCTV feeds, or optical images</li>
            <li>• No microphones, audio recordings, or voiceprints</li>
            <li>• No facial recognition, biometrics, or MAC/Wi-Fi device tracking</li>
            <li>• No individual attendance, faculty identity, or performance tracking</li>
          </ul>
        </Card>
      </div>

      <Card className="space-y-3">
        <h2 className="text-sm font-semibold">Technology Privacy Trade-Off Comparison</h2>
        <div className="sense-table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Approach</th>
                <th>Privacy Risk</th>
                <th>Accuracy</th>
                <th>Cost & Complexity</th>
                <th>Intrusiveness</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="font-medium">Camera / Vision AI</td>
                <td>High (identifies faces & behavior)</td>
                <td>Very High</td>
                <td>High (compute + storage)</td>
                <td>High — rejected by faculty</td>
              </tr>
              <tr>
                <td className="font-medium">Wi-Fi / Bluetooth Tracking</td>
                <td>Medium-High (MAC/device linkage)</td>
                <td>Medium (misses non-connected users)</td>
                <td>Medium</td>
                <td>Medium-High</td>
              </tr>
              <tr>
                <td className="font-medium text-[var(--accent-sage)]">Environmental Sensors (SENSE)</td>
                <td>Low (aggregate room physics only)</td>
                <td>High (97–99% F1 on UCI benchmark)</td>
                <td>Low (commodity IoT sensors)</td>
                <td>Non-intrusive</td>
              </tr>
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Card className="space-y-2">
          <h2 className="text-sm font-semibold">Remaining Privacy Risks & Misuse Prevention</h2>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            Sensor-only occupancy is privacy-preserving relative to cameras, but <strong>not completely anonymous</strong>:
            if room-level occupancy timestamps are joined with faculty timetables or room booking logs, an administrator
            could infer when a specific instructor arrived or left. SENSE policy prohibits timetable linkage, disciplinary
            use, and employee monitoring.
          </p>
        </Card>

        <Card className="space-y-2">
          <h2 className="text-sm font-semibold">Prototype vs Future Institutional Safeguards</h2>
          <ul className="text-xs text-[var(--text-secondary)] space-y-1.5">
            <li>
              <strong>Implemented in Local Prototype:</strong> Camera-free 5-sensor input, anonymized feedback JSONL,
              privacy-conscious logging, manual appliance override.
            </li>
            <li>
              <strong>Proposed for Real Deployment:</strong> 24-hour raw telemetry retention, 90-day aggregated energy
              stats, RBAC authentication, TLS/AES encryption in transit & at rest, periodic privacy audits.
            </li>
          </ul>
        </Card>
      </div>
    </div>
  );
}

