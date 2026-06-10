from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from .dataset import Record


FEATURE_NAMES = [
    "bias",
    "lag_15m",
    "delta_vs_24h",
    "delta_vs_7d",
    "solar_forecast",
    "wind_offshore_forecast",
    "wind_onshore_forecast",
    "slot_sin",
    "slot_cos",
    "weekday_sin",
    "weekday_cos",
    "is_weekend",
    "is_holiday",
    "is_day_before_holiday",
    "is_day_after_holiday",
]

STEP_15M = timedelta(minutes=15)
STEP_24H = timedelta(days=1)
STEP_7D = timedelta(days=7)


@dataclass(slots=True)
class ForecastScenario:
    timestamp: datetime
    lag_15m: float
    lag_24h: float
    lag_7d: float
    solar_forecast: float
    wind_offshore_forecast: float
    wind_onshore_forecast: float


def scenario_to_dict(scenario: ForecastScenario) -> dict[str, object]:
    payload = asdict(scenario)
    payload["timestamp"] = scenario.timestamp.isoformat()
    return payload


def scenario_from_dict(payload: dict[str, object]) -> ForecastScenario:
    return ForecastScenario(
        timestamp=datetime.fromisoformat(str(payload["timestamp"])),
        lag_15m=float(payload["lag_15m"]),
        lag_24h=float(payload["lag_24h"]),
        lag_7d=float(payload["lag_7d"]),
        solar_forecast=float(payload["solar_forecast"]),
        wind_offshore_forecast=float(payload["wind_offshore_forecast"]),
        wind_onshore_forecast=float(payload["wind_onshore_forecast"]),
    )


def easter_sunday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def german_public_holidays(year: int) -> set[date]:
    easter = easter_sunday(year)
    return {
        date(year, 1, 1),
        easter - timedelta(days=2),
        easter + timedelta(days=1),
        date(year, 5, 1),
        easter + timedelta(days=39),
        easter + timedelta(days=50),
        date(year, 10, 3),
        date(year, 12, 25),
        date(year, 12, 26),
    }


def holiday_flags(timestamp: datetime) -> tuple[float, float, float]:
    current_day = timestamp.date()
    holidays = german_public_holidays(current_day.year)
    previous_holidays = german_public_holidays(current_day.year - 1)
    next_holidays = german_public_holidays(current_day.year + 1)
    all_holidays = holidays | previous_holidays | next_holidays
    return (
        1.0 if current_day in all_holidays else 0.0,
        1.0 if current_day + timedelta(days=1) in all_holidays else 0.0,
        1.0 if current_day - timedelta(days=1) in all_holidays else 0.0,
    )


def exact_lag_load(records: list[Record], index: int, steps: int, delta: timedelta) -> float | None:
    lag_index = index - steps
    if lag_index < 0:
        return None
    lag_record = records[lag_index]
    current = records[index]
    if current.timestamp - lag_record.timestamp != delta:
        return None
    return lag_record.load


def build_feature_vector(scenario: ForecastScenario) -> list[float]:
    slot_of_day = scenario.timestamp.hour * 4 + scenario.timestamp.minute // 15
    weekday = scenario.timestamp.weekday()
    is_holiday, is_day_before_holiday, is_day_after_holiday = holiday_flags(scenario.timestamp)
    return [
        1.0,
        scenario.lag_15m,
        scenario.lag_15m - scenario.lag_24h,
        scenario.lag_15m - scenario.lag_7d,
        scenario.solar_forecast,
        scenario.wind_offshore_forecast,
        scenario.wind_onshore_forecast,
        math.sin(2.0 * math.pi * slot_of_day / 96.0),
        math.cos(2.0 * math.pi * slot_of_day / 96.0),
        math.sin(2.0 * math.pi * weekday / 7.0),
        math.cos(2.0 * math.pi * weekday / 7.0),
        1.0 if weekday >= 5 else 0.0,
        is_holiday,
        is_day_before_holiday,
        is_day_after_holiday,
    ]


def feature_vector(records: list[Record], index: int) -> list[float] | None:
    current = records[index]
    if current.load is None:
        return None

    lag_15m = exact_lag_load(records, index, 1, STEP_15M)
    lag_24h = exact_lag_load(records, index, 96, STEP_24H)
    lag_7d = exact_lag_load(records, index, 672, STEP_7D)
    if lag_15m is None or lag_24h is None or lag_7d is None:
        return None

    weather = [
        current.solar_forecast,
        current.wind_offshore_forecast,
        current.wind_onshore_forecast,
    ]
    if any(value is None for value in weather):
        return None

    scenario = ForecastScenario(
        timestamp=current.timestamp,
        lag_15m=lag_15m,
        lag_24h=lag_24h,
        lag_7d=lag_7d,
        solar_forecast=weather[0],
        wind_offshore_forecast=weather[1],
        wind_onshore_forecast=weather[2],
    )
    return build_feature_vector(scenario)


def predict(weights: list[float], vector: list[float]) -> float:
    return sum(weight * value for weight, value in zip(weights, vector))


def load_weights(artifact_path: Path) -> list[float]:
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    weight_map = payload["weights"]
    return [float(weight_map[name]) for name in FEATURE_NAMES]
