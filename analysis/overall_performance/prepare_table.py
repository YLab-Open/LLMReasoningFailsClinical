"""Convert benchmark performance JSON files into a paired task-score table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PRIMARY_METRIC_PRIORITY = ("accuracy", "f1_event", "rouge")


def _load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read performance JSON {path}: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Performance JSON must contain at least one model: {path}")
    return data


def _metric_mean(model_metrics: dict, metric: str, path: Path) -> float:
    try:
        value = model_metrics[metric]["mean"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Missing {metric!r} mean in performance JSON {path}."
        ) from exc
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Non-numeric {metric!r} mean in performance JSON {path}: {value!r}"
        ) from exc


def _select_primary_metric(
    direct: dict,
    cot: dict,
    models: list[str],
    task: str,
) -> str:
    """Select the benchmark primary metric shared by every paired model."""
    for metric in PRIMARY_METRIC_PRIORITY:
        if all(metric in direct[model] and metric in cot[model] for model in models):
            return metric
    raise ValueError(
        f"Could not infer a primary metric for task {task!r}; expected one of "
        f"{PRIMARY_METRIC_PRIORITY} in every paired model."
    )


def build_task_score_table(
    performance_dir: str | Path,
    direct_mode: str = "direct",
    cot_mode: str = "cot",
    metadata_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Build one row per model-task pair from benchmark performance JSON files.

    Files are paired by the naming convention
    ``<task>.<mode>.performance.json``. Model sets must match within every
    task so incomplete evaluations cannot silently enter paired analyses.
    """
    performance_dir = Path(performance_dir)
    if not performance_dir.is_dir():
        raise ValueError(f"Performance directory does not exist: {performance_dir}")
    if not direct_mode or not cot_mode or direct_mode == cot_mode:
        raise ValueError("direct_mode and cot_mode must be distinct non-empty values.")

    direct_suffix = f".{direct_mode}.performance.json"
    cot_suffix = f".{cot_mode}.performance.json"
    direct_paths = {
        path.name[: -len(direct_suffix)]: path
        for path in performance_dir.glob(f"*{direct_suffix}")
    }
    cot_paths = {
        path.name[: -len(cot_suffix)]: path
        for path in performance_dir.glob(f"*{cot_suffix}")
    }
    if not direct_paths:
        raise ValueError(
            f"No files matching '*{direct_suffix}' found in {performance_dir}."
        )
    direct_only = sorted(set(direct_paths) - set(cot_paths))
    cot_only = sorted(set(cot_paths) - set(direct_paths))
    if direct_only or cot_only:
        raise ValueError(
            "Performance files are not fully paired. "
            f"Direct-only tasks: {direct_only}; ER-only tasks: {cot_only}."
        )

    rows = []
    for task in sorted(direct_paths):
        direct_path = direct_paths[task]
        cot_path = cot_paths[task]
        direct = _load_json(direct_path)
        cot = _load_json(cot_path)
        direct_models = set(direct)
        cot_models = set(cot)
        if direct_models != cot_models:
            raise ValueError(
                f"Model sets differ for task {task!r}. "
                f"Direct-only: {sorted(direct_models - cot_models)}; "
                f"ER-only: {sorted(cot_models - direct_models)}."
            )
        models = sorted(direct_models)
        metric = _select_primary_metric(direct, cot, models, task)
        for model in models:
            rows.append(
                {
                    "model": model,
                    "task": task,
                    "primary_metric": metric,
                    "direct_score": _metric_mean(
                        direct[model],
                        metric,
                        direct_path,
                    ),
                    "cot_score": _metric_mean(
                        cot[model],
                        metric,
                        cot_path,
                    ),
                }
            )

    table = pd.DataFrame(rows)
    if metadata_path is not None:
        metadata = pd.read_csv(metadata_path)
        if "task" not in metadata:
            raise ValueError("Task metadata must contain a 'task' column.")
        if metadata["task"].duplicated().any():
            raise ValueError("Each task metadata row must be unique.")
        table = table.merge(
            metadata,
            how="left",
            on="task",
            validate="many_to_one",
        )
    return table.sort_values(["task", "model"]).reset_index(drop=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert paired benchmark performance JSONs to a tidy CSV."
    )
    parser.add_argument("--performance-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--direct-mode", default="direct")
    parser.add_argument("--cot-mode", default="cot")
    parser.add_argument(
        "--metadata",
        default=None,
        help="Optional task metadata CSV joined by the task column.",
    )
    args = parser.parse_args(argv)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = build_task_score_table(
        args.performance_dir,
        direct_mode=args.direct_mode,
        cot_mode=args.cot_mode,
        metadata_path=args.metadata,
    )
    table.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
