from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from german_power_demand_forecasting.dataset import (  # noqa: E402
    default_dataset_path,
    load_records,
    records_as_preview,
    summarize_records,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=default_dataset_path(PROJECT_ROOT))
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "validation_summary.json",
    )
    args = parser.parse_args()

    records = load_records(args.csv)
    summary = summarize_records(records)
    summary["source_csv"] = str(args.csv.resolve())
    summary["preview"] = records_as_preview(records)
    write_json(args.output, summary)
    print(f"Wrote validation summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

