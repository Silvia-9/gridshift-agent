# GridShift MVP dataset v2.0 (real-data rebuild)

Data for the GridShift proof of concept, following the Data Validation Playbook v1.0. It is static data for one facility, with no persistence and no live feed.

## What changed from v1.0

v1.0 was fully synthetic. v2.0 builds the load shapes, temperatures and solar output from three real public sources, scaled to the same assumed facility. The scenarios now use real weeks of 2018 weather, and the file layout is the same as v1.0, plus one new full-year file.

## Sources

| Input | Source | Basis |
| --- | --- | --- |
| HVAC, lighting, other load shapes | NREL ComStock AMY2018, Texas, all commercial building types, 15-min | Modelled by NREL from real 2018 weather; we use the shape and scale it to each device's rating |
| Outdoor temperature | NOAA Local Climatological Data, DFW Airport (USW00003927), 2018 | Measured, hourly (2 of 8,760 hours interpolated) |
| Solar output | NREL PVWatts, DFW Airport, 300 kW DC, tilt 20, azimuth 180, losses 14.08% | Modelled, typical year (not actual 2018 weather) |
| Production machinery, EV charging | Shift and arrival schedules | Assumption |
| Battery, tariff, connection capacity | Playbook assumptions | Assumption (placeholders) |

### Time handling (checked)

- **ComStock** timestamps are true EST (UTC-5), 15-minute, interval ending. This was confirmed by exterior lighting switching on at local sunset in both July and December.
- **NOAA LCD** times are Local Standard Time (UTC-6) all year. Readings at about :53 are assigned to the hour ending at the next full hour.
- **PVWatts** hours are Local Standard Time, hour beginning. This was confirmed by output centred on solar noon.
- All sources are converted to UTC, then to America/Chicago. **Every output timestamp marks the END of its hour.** Use `interval_end_utc` as the key.

## Scenarios

| Scenario | Week (local) | Basis |
| --- | --- | --- |
| Normal peak | Mon 9 to Sun 15 Jul 2018 | Real typical week, highs up to 37.2 C, average 29.2 C |
| Heatwave | Mon 16 to Sun 22 Jul 2018 | Real heatwave, highs 38.3 to 42.2 C, average 34.4 C (hottest week of summer 2018) |
| Grid restriction | Same week as heatwave | Heatwave plus a hypothetical blackout, Wed 18 Jul 14:00 to 18:00 |

## Files

| File | What it holds | Use in the app |
| --- | --- | --- |
| `facility_config.json` | Site, sources, time conventions, devices, battery, solar, tariff, scenarios, dispatch rule | Settings, device cards, "show working" constants |
| `scenario_inputs_hourly.csv` | 504 rows (3 scenarios x 168 h): temperature, each device's load, solar, site and critical load | Load chart stacked by device |
| `golden_week_outputs_hourly.csv` | Battery dispatch, charge level, grid import, export, shed and unserved load, hourly cost | Expected results the app must match (playbook Step 3) |
| `scenario_summary.csv` | One row per scenario: totals, peaks, ratchet, costs, blackout impact | Headline strip and scenario comparison |
| `annual_baseline_hourly_2018.csv` | 8,760 hours of 2018: inputs plus baseline battery and grid results, including both DST days | Wider views, and DST tests (11 Mar = 23 h, 4 Nov = 25 h) |
| `bill_history.csv` | Monthly billed peak and energy, Jul 2017 to Jun 2018 | Ratchet floor (F09) |
| `meter_feed_raw.csv` | Raw main-meter feed for the normal week, with planted issues | Input validation demo (Step 4) |
| `data_dictionary.csv` | Every field, unit and provenance | Reference |
| `validation_report.csv` | 25 checks, all passing | QA evidence |
| `gridshift_dataset.json` | Config, summary, scenario inputs and outputs, bills in one file | Single load for a web dashboard |
| `build_gridshift_data_v2.py` | Rebuild script | Reproducibility |

## Headline results

| | Normal | Heatwave | Grid restriction |
| --- | --- | --- | --- |
| Site load (kWh/week) | 42,252 | 45,235 | 45,235 |
| Grid import (kWh/week) | 33,814 | 35,921 | 35,130 |
| Peak hourly import (kW) | 330.0 (Mon 08:00) | 420.8 (Mon 12:00) | 420.8 (Mon 12:00) |
| Billing kW (F09) | 445.0 (ratchet sets it) | 462.9 | 462.9 |
| Energy cost (USD/week) | 2,536 | 2,694 | 2,635 |
| Load shed / unserved (kWh) | 0 / 0 | 0 / 0 | 646 / 745 |
| Lowest battery charge | 33% | 20% | 20% |

What the data shows:

1. **Ratchet:** in the normal week the battery holds imports to 330 kW, but last August's peak sets billing demand at 445 kW through the 80% ratchet.
2. **Heatwave:** HVAC energy rises 15% and peaks at 216 of 220 kW. The battery runs to its 20% floor on the first day, and imports reach 421 kW.
3. **Peaks come in the morning, not late afternoon.** Solar covers much of the afternoon, so the highest imports happen at 08:00 to 12:00, when production, EV charging and lighting are all on.
4. **Blackout:** the battery covers about 1.3 of the 4 hours of critical load; 745 kWh goes unserved and 646 kWh is shed. 591 kWh of solar is lost because it cannot run without the grid. Holding the battery in reserve that morning pushes imports to 377-407 kW, against 330 kW without the blackout.

## Limits to know about

- ComStock is the Texas average across all commercial building types, not a Dallas warehouse. Its shapes are realistic, but the heatwave effect is milder than a single DFW building would see.
- PVWatts uses a typical year, so cloudy days do not match the actual 2018 weather.
- Battery peak-shave threshold: 330 kW, the level the battery can hold on 75% of summer weekdays.
- Bill history is modelled, not real bills. July to December 2017 use the same months of 2018 as a proxy, so the August 2017 peak that sets the ratchet is really August 2018's.
- Placeholders: energy rate $0.075/kWh, demand charge $8.50/kW, fixed charges $50/month, connection capacity 600 kW, all device ratings, battery specs, power factor. 4CP transmission charges are not modelled.

## Planted issues in `meter_feed_raw.csv`

- Missing hours: 10 Jul 03:00 and 04:00
- Duplicate hour: 12 Jul 10:00 appears twice
- Stuck meter: one value repeated for 8 hours, 14 Jul 23:00 to 15 Jul 06:00

## Rebuild

`python3 build_gridshift_data_v2.py <folder with the three source files> <output folder>` (pandas, numpy). The output is deterministic.

## Run the in-memory prototype

From the project folder, install the backend dependencies with `python -m pip install -r backend/requirements.txt`, then run `uvicorn backend.main:app --reload`. Open `http://127.0.0.1:8000/` for the dashboard or `http://127.0.0.1:8000/docs` for interactive API documentation. The FastAPI backend loads `gridshift_dataset.json` once at startup and keeps it in memory; restart the server to load a changed dataset.

- `GET /api/health` reports server status and dataset version.
- `GET /api/dataset` returns the complete source dataset for the website or an AI agent.
- `GET /api/dashboard` returns the dashboard-shaped data derived from the source dataset.

The dashboard is served using the same in-memory data. `backend/ai_agent.py` demonstrates reading the source dataset from the API; replace or extend it with the colleague's agent implementation. For an agent running on another computer on a trusted network, start with `uvicorn backend.main:app --host 0.0.0.0` and use the host computer's LAN address. This prototype has no authentication; do not expose it to untrusted networks.
