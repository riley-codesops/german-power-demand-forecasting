from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from german_power_demand_forecasting.dataset import default_dataset_path, load_records  # noqa: E402
from german_power_demand_forecasting.model import (  # noqa: E402
    ForecastScenario,
    exact_lag_load,
    feature_vector,
    scenario_to_dict,
    STEP_15M,
    STEP_24H,
    STEP_7D,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=default_dataset_path(PROJECT_ROOT))
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "app_snapshot.json",
    )
    parser.add_argument("--recent-days", type=int, default=14)
    args = parser.parse_args()

    records = load_records(args.csv)
    lower_bound = max(672, len(records) - args.recent_days * 24 * 4)
    scenarios: list[dict[str, object]] = []
    for index in range(lower_bound, len(records)):
        current = records[index]
        vector = feature_vector(records, index)
        if vector is None or current.load is None:
            continue

        lag_15m = exact_lag_load(records, index, 1, STEP_15M)
        lag_24h = exact_lag_load(records, index, 96, STEP_24H)
        lag_7d = exact_lag_load(records, index, 672, STEP_7D)
        if lag_15m is None or lag_24h is None or lag_7d is None:
            continue

        scenario = ForecastScenario(
            timestamp=current.timestamp,
            lag_15m=lag_15m,
            lag_24h=lag_24h,
            lag_7d=lag_7d,
            solar_forecast=float(current.solar_forecast or 0.0),
            wind_offshore_forecast=float(current.wind_offshore_forecast or 0.0),
            wind_onshore_forecast=float(current.wind_onshore_forecast or 0.0),
        )
        scenarios.append(
            {
                "scenario": scenario_to_dict(scenario),
                "actual_load": current.load,
            }
        )

    payload = {
        "source_csv": str(args.csv),
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote app snapshot to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
