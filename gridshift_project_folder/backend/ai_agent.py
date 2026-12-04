"""Small API client for an AI agent that consumes GridShift data."""

import json
from typing import Any
from urllib.request import Request, urlopen


def get_dataset(
    api_url: str = "http://127.0.0.1:8000/api/dataset",
) -> dict[str, Any]:
    request = Request(api_url, headers={"Accept": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def recommend_plan(
    scenario: str,
    energy_source: str = "combined",
    grid_connection_limit_kw: float = 600,
    api_url: str = "http://127.0.0.1:8000/api/ai/recommend-plan",
) -> dict[str, Any]:
    payload = json.dumps({
        "scenario": scenario,
        "energy_source": energy_source,
        "grid_connection_limit_kw": grid_connection_limit_kw,
    }).encode("utf-8")
    request = Request(
        api_url,
        data=payload,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def main() -> None:
    data = get_dataset()
    scenarios = [item["scenario_name"] for item in data["scenario_summary"]]
    print(f"GridShift dataset v{data['config']['dataset_version']}: {', '.join(scenarios)}")
    recommendation = recommend_plan("normal", "combined")
    print(recommendation["explanation"])


if __name__ == "__main__":
    main()
