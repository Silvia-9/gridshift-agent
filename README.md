# GridShift

GridShift is a prototype facility energy-planning dashboard for exploring electricity demand, on-site solar, battery dispatch, tariff estimates, and grid-restriction scenarios. It combines a FastAPI backend, a browser dashboard, a scenario dataset, and the Phase 1 simulation engine.

> **Prototype notice:** GridShift is for demonstration and planning exploration only. The dataset includes modelled and assumed values, and tariff figures are placeholders. The browser login is a local demo feature, not secure authentication; it does not protect API routes or make the application suitable for deployment with sensitive data.

## Features

- Compare Normal peak, Heatwave, and Grid restriction scenarios.
- Explore hourly load, solar generation, battery dispatch, grid imports, and blackout impacts.
- Adjust facility loads, energy source, peak-shave threshold, and grid connection limit in the plan simulator.
- Download a facility plan workbook (`.xlsx`) containing plan settings, estimated results, and hourly data.
- Ask GridShift questions about scenario results, solar, battery dispatch, costs, grid capacity, and the Phase 1 engine package.
- Run the packaged Phase 1 engine through the backend API.
- Toggle the dashboard theme and use the browser-based demo login/logout flow.
