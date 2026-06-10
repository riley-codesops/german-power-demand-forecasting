from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable


TARGET_COLUMN = "load_Actual Load"
FEATURE_COLUMNS = {
    "solar_forecast": "wind_and_solar_forecast_Solar",
    "wind_offshore_forecast": "wind_and_solar_forecast_Wind Offshore",
    "wind_onshore_forecast": "wind_and_solar_forecast_Wind Onshore",
}


@dataclass(slots=True)
class Record:
    timestamp: datetime
    load: float | None
    solar_forecast: float | None
    wind_offshore_forecast: float | None
    wind_onshore_forecast: float | None


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return float(value)


def default_dataset_path(project_root: Path) -> Path:
    return (
        project_root.parent.parent
        / ".downloads"
        / "german_power_consumption"
        / "power_consumption_germany.csv"
    )


def load_records(csv_path: Path) -> list[Record]:
    records: list[Record] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            timestamp_raw = row.get("")
            if not timestamp_raw:
                continue
            records.append(
                Record(
                    timestamp=datetime.fromisoformat(timestamp_raw),
                    load=_parse_float(row.get(TARGET_COLUMN)),
                    solar_forecast=_parse_float(row.get(FEATURE_COLUMNS["solar_forecast"])),
                    wind_offshore_forecast=_parse_float(
                        row.get(FEATURE_COLUMNS["wind_offshore_forecast"])
                    ),
                    wind_onshore_forecast=_parse_float(
                        row.get(FEATURE_COLUMNS["wind_onshore_forecast"])
                    ),
                )
            )
    return records


def summarize_records(records: Iterable[Record]) -> dict[str, object]:
    records = list(records)
    missing_loads = sum(record.load is None for record in records)
    interval_counts: Counter[str] = Counter()
    monotonic = True
    for current, nxt in zip(records, records[1:]):
        delta = nxt.timestamp - current.timestamp
        interval_counts[str(delta)] += 1
        if nxt.timestamp <= current.timestamp:
            monotonic = False

    summary = {
        "row_count": len(records),
        "missing_load_count": missing_loads,
        "start_timestamp": records[0].timestamp.isoformat() if records else None,
        "end_timestamp": records[-1].timestamp.isoformat() if records else None,
        "is_strictly_increasing": monotonic,
        "top_intervals": interval_counts.most_common(5),
        "interval_anomalies_preview": interval_anomalies(records),
        "major_gap_segments": summarize_major_gaps(records),
    }
    return summary


def interval_anomalies(
    records: Iterable[Record],
    expected_delta: timedelta = timedelta(minutes=15),
    limit: int = 10,
) -> list[dict[str, object]]:
    records = list(records)
    anomalies: list[dict[str, object]] = []
    for current, nxt in zip(records, records[1:]):
        delta = nxt.timestamp - current.timestamp
        if delta == expected_delta:
            continue
        anomalies.append(
            {
                "previous_timestamp": current.timestamp.isoformat(),
                "next_timestamp": nxt.timestamp.isoformat(),
                "delta": str(delta),
            }
        )
        if len(anomalies) >= limit:
            break
    return anomalies


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def records_as_preview(records: Iterable[Record], limit: int = 5) -> list[dict[str, object]]:
    preview = []
    for record in list(records)[:limit]:
        row = asdict(record)
        row["timestamp"] = record.timestamp.isoformat()
        preview.append(row)
    return preview


def segment_start_indices(
    records: Iterable[Record],
    major_gap_threshold: timedelta = timedelta(days=1),
) -> list[int]:
    records = list(records)
    if not records:
        return []

    starts = [0]
    for index, (current, nxt) in enumerate(zip(records, records[1:]), start=1):
        if nxt.timestamp - current.timestamp > major_gap_threshold:
            starts.append(index)
    return starts


def summarize_major_gaps(
    records: Iterable[Record],
    major_gap_threshold: timedelta = timedelta(days=1),
) -> list[dict[str, object]]:
    records = list(records)
    starts = segment_start_indices(records, major_gap_threshold=major_gap_threshold)
    if not starts:
        return []

    segments: list[dict[str, object]] = []
    end_markers = starts[1:] + [len(records)]
    for segment_id, (start, end) in enumerate(zip(starts, end_markers, strict=True), start=1):
        gap_from_previous = None
        if start > 0:
            gap_from_previous = str(records[start].timestamp - records[start - 1].timestamp)
        segments.append(
            {
                "segment_id": segment_id,
                "start_index": start,
                "end_index_exclusive": end,
                "row_count": end - start,
                "start_timestamp": records[start].timestamp.isoformat(),
                "end_timestamp": records[end - 1].timestamp.isoformat(),
                "gap_from_previous": gap_from_previous,
            }
        )
    return segments
