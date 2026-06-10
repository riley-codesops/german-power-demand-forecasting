from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from german_power_demand_forecasting.dataset import (  # noqa: E402
    Record,
    default_dataset_path,
    load_records,
    summarize_major_gaps,
)
from german_power_demand_forecasting.model import (  # noqa: E402
    FEATURE_NAMES,
    feature_vector,
    predict,
)


def solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [value] for row, value in zip(matrix, vector)]

    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-9:
            raise ValueError("Singular matrix during regression solve")
        if pivot != col:
            augmented[col], augmented[pivot] = augmented[pivot], augmented[col]

        pivot_value = augmented[col][col]
        for idx in range(col, size + 1):
            augmented[col][idx] /= pivot_value

        for row in range(size):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor == 0:
                continue
            for idx in range(col, size + 1):
                augmented[row][idx] -= factor * augmented[col][idx]

    return [augmented[row][-1] for row in range(size)]


def fit_ridge_regression(
    records: list[Record],
    train_start_index: int,
    train_end_index: int,
    ridge_lambda: float,
) -> tuple[list[float], int]:
    size = len(FEATURE_NAMES)
    xtx = [[0.0 for _ in range(size)] for _ in range(size)]
    xty = [0.0 for _ in range(size)]
    sample_count = 0

    for index in range(train_start_index, train_end_index):
        vector = feature_vector(records, index)
        target = records[index].load
        if vector is None or target is None:
            continue
        sample_count += 1
        for i in range(size):
            xty[i] += vector[i] * target
            for j in range(size):
                xtx[i][j] += vector[i] * vector[j]

    for idx in range(1, size):
        xtx[idx][idx] += ridge_lambda

    if sample_count == 0:
        raise ValueError("No valid training samples were found in the selected window")

    return solve_linear_system(xtx, xty), sample_count


def predict(weights: list[float], vector: list[float]) -> float:
    return sum(weight * value for weight, value in zip(weights, vector))


def compute_metrics(actuals: list[float], predictions: list[float]) -> dict[str, float]:
    absolute_errors = [abs(actual - pred) for actual, pred in zip(actuals, predictions)]
    squared_errors = [(actual - pred) ** 2 for actual, pred in zip(actuals, predictions)]
    mape_terms = [
        abs((actual - pred) / actual)
        for actual, pred in zip(actuals, predictions)
        if actual != 0
    ]
    return {
        "mae": sum(absolute_errors) / len(absolute_errors),
        "rmse": (sum(squared_errors) / len(squared_errors)) ** 0.5,
        "mape": sum(mape_terms) / len(mape_terms),
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=default_dataset_path(PROJECT_ROOT))
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "baseline_metrics.json",
    )
    parser.add_argument("--holdout-days", type=int, default=28)
    parser.add_argument("--ridge-lambda", type=float, default=1.0)
    parser.add_argument("--train-history-days", type=int, default=365)
    args = parser.parse_args()

    records = load_records(args.csv)
    holdout_steps = args.holdout_days * 24 * 4
    train_end_index = len(records) - holdout_steps
    if train_end_index <= 672:
        raise ValueError("Dataset is too short for the requested holdout period")

    requested_history_steps = args.train_history_days * 24 * 4
    segment_start_index = 0
    for segment in summarize_major_gaps(records):
        if segment["start_index"] <= train_end_index - 1:
            segment_start_index = int(segment["start_index"])
        else:
            break
    train_start_index = max(672, segment_start_index, train_end_index - requested_history_steps)

    weights, sample_count = fit_ridge_regression(
        records,
        train_start_index,
        train_end_index,
        args.ridge_lambda,
    )

    model_actuals: list[float] = []
    model_predictions: list[float] = []
    naive_previous_day_predictions: list[float] = []
    naive_previous_step_predictions: list[float] = []

    for index in range(train_end_index, len(records)):
        target = records[index].load
        vector = feature_vector(records, index)
        if target is None or vector is None:
            continue

        previous_step = records[index - 1].load
        previous_day = records[index - 96].load
        if previous_step is None or previous_day is None:
            continue

        model_actuals.append(target)
        model_predictions.append(predict(weights, vector))
        naive_previous_step_predictions.append(previous_step)
        naive_previous_day_predictions.append(previous_day)

    payload = {
        "source_csv": str(args.csv.resolve()),
        "total_rows": len(records),
        "train_rows": train_end_index,
        "test_rows": len(model_actuals),
        "holdout_days": args.holdout_days,
        "train_history_days": args.train_history_days,
        "ridge_lambda": args.ridge_lambda,
        "training_samples_used": sample_count,
        "feature_names": FEATURE_NAMES,
        "weights": dict(zip(FEATURE_NAMES, weights, strict=True)),
        "metrics": {
            "recent_history_ridge": compute_metrics(model_actuals, model_predictions),
            "naive_previous_step": compute_metrics(model_actuals, naive_previous_step_predictions),
            "naive_previous_day": compute_metrics(model_actuals, naive_previous_day_predictions),
        },
        "training_window": {
            "start": records[train_start_index].timestamp.isoformat(),
            "end": records[train_end_index - 1].timestamp.isoformat(),
        },
        "test_window": {
            "start": records[train_end_index].timestamp.isoformat(),
            "end": records[-1].timestamp.isoformat(),
        },
        "segment_start_index": segment_start_index,
    }
    write_json(args.output, payload)
    print(f"Wrote baseline metrics to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
