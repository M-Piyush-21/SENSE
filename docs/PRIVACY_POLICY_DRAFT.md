# SENSE — Institutional Privacy Policy Draft (FDS-CO5)

**Effective Status:** Academic Prototype Policy Draft  
**System:** SENSE — Privacy-First Occupancy Intelligence  

## 1. Purpose of Data Collection
Environmental telemetry is collected solely to estimate room-level binary occupancy (`Occupied` or `Unoccupied`) for automated classroom lighting and HVAC energy conservation.

## 2. Permitted Sensor Data
Only aggregate, non-identifying physical room measurements are permitted:
- Ambient Temperature (°C)
- Relative Humidity (%)
- Light Intensity (lux)
- Carbon Dioxide (CO2) Concentration (ppm)
- Psychrometric HumidityRatio (kg water vapor / kg dry air)

## 3. Prohibited Personal Data
The following are strictly prohibited in both the prototype and any future deployment:
- Optical cameras, CCTV video streams, or still photographs
- Microphones, audio capture, or voiceprint analysis
- Facial recognition, biometric identifiers, or gait analysis
- Wi-Fi/Bluetooth MAC address or mobile device tracking
- Individual student attendance or faculty performance monitoring

## 4. Data Retention Policy
- **Prototype:** Processes readings in memory; anonymized verified feedback is stored locally without personal identifiers.
- **Proposed Institutional Deployment:** Raw operational sensor telemetry retained for a maximum of **24 hours** by default; aggregated room-level energy statistics retained for up to **90 days**.

## 5. Access Control & Data Security
- **Proposed Institutional Deployment:** Role-Based Access Control (RBAC) restricting telemetry and configuration to authorized Facilities/Energy Management personnel, with TLS encryption in transit, AES-256 encryption at rest, and edge/local processing wherever practical. *(Note: Authentication and encryption are proposed for institutional deployment and are not active in this local academic prototype.)*

## 6. Model Misuse Prevention
- Occupancy logs **must never** be joined with faculty timetables, room booking rosters, or HR records to infer individual presence, punctuality, or work hours.
- Occupancy predictions **must never** be used for disciplinary action or employee evaluation.

## 7. Transparency, Human Oversight & Manual Override
- Classrooms must display clear signage indicating environmental-only sensing (no cameras/microphones).
- Physical manual override switches must always allow occupants to keep lights/HVAC ON regardless of automated predictions.
- Emergency lighting, required fresh-air ventilation, and safety-critical equipment are permanently excluded from automated shutoff.

## 8. Privacy Trade-Off Comparison

| Method | Privacy Risk | Accuracy | Cost & Complexity | Intrusiveness |
| :--- | :--- | :--- | :--- | :--- |
| **Cameras / Vision** | High (identifies faces) | Very High | High | High (faculty objection) |
| **Wi-Fi / Device Tracking** | Medium-High (MAC linkage) | Medium | Medium | Medium-High |
| **Environmental Sensors (SENSE)** | **Low** (room physics only) | **High (98.3% F1)** | **Low** | **Non-intrusive** |

*Acknowledgment: Environmental sensing is privacy-preserving relative to cameras, but not completely anonymous if correlated with external schedules—hence strict timetable-isolation governance is mandatory.*

## 9. Incident Reporting
Any suspected unauthorized data linkage, sensor misuse, or unexpected shutoff must be reported to the Campus Data Governance Officer and Facilities Engineering for immediate manual-override review and periodic privacy auditing.

