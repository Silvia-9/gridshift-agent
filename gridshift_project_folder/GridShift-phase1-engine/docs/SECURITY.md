# Security Guardrails & Delivery Scope

## Security Guardrails

The GridShift system operates strictly as an advisory tool for planning and monitoring, eliminating risks of accidental command disruptions. Our security architecture relies on three core pillars:

- **Read-Only Dashboard Integrity:** The interface is strictly monitored with no direct permissions to send actuation commands to physical field equipment.
- **Secure Access Management:** All digital keys, cloud credentials, and AI model APIs are housed securely in encrypted vaults, never hardcoded or stored locally. Standard authentication is enforced for all team members and facility operators.
- **Immutable Audit Trails:** Every calculation, decision, and model query is automatically recorded in a permanent, tamper-proof log to provide verifiable proof of compliance during operational stress or grid restrictions.

### Automated Schema Validation

To ensure data integrity, the system implements strict automated schema and range checks for telemetry incoming from all device types—EV chargers, battery storage, lighting, HVAC, Production Machinery, and Solar PV—to instantly reject anomalous or fraudulent inputs.

## Delivery Scope

As the Track Lead for Cloud Cybersecurity and Delivery, the initial four-week Minimum Viable Product (MVP) rollout is structured as follows:

- **Target Deployment:** One facility center.
- **Device Integration:** Six device types (EV chargers, battery storage, lighting, HVAC, Production Machinery, and Solar PV onsite generation).
- **Operational Scenarios:** Three distinct comparison scenarios evaluated on a weekly basis to ensure every calculation demonstrates clear, working operational value.
