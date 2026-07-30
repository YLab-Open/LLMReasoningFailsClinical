"""Compare single-sample and self-consistency task/model scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis.overall_performance.prepare_table import build_task_score_table


def build_decoding_comparison(
    single_performance_dir: str | Path,
    self_consistency_performance_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build tidy task scores and equal-task-weight model summaries."""
    tables = []
    for setting, directory in (
        ("single_sample", single_performance_dir),
        ("self_consistency", self_consistency_performance_dir),
    ):
        table = build_task_score_table(directory)
        table.insert(0, "decoding_setting", setting)
        tables.append(table)
    task_scores = pd.concat(tables, ignore_index=True)
    model_summary = (
        task_scores.groupby(["decoding_setting", "model"], as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            direct_score=("direct_score", "mean"),
            cot_score=("cot_score", "mean"),
        )
        .sort_values(["model", "decoding_setting"])
    )
    model_summary["delta_score"] = (
        model_summary["cot_score"] - model_summary["direct_score"]
    )
    model_summary["relative_change_pct"] = (
        model_summary["delta_score"] / model_summary["direct_score"] * 100
    )
    return task_scores, model_summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--single-performance-dir",
        default="experiment/cot_self_consistency/performance_single",
    )
    parser.add_argument(
        "--self-consistency-performance-dir",
        default="experiment/cot_self_consistency/performance_majority",
    )
    parser.add_argument(
        "--output-dir",
        default="experiment/cot_self_consistency/output",
    )
    args = parser.parse_args(argv)
    task_scores, model_summary = build_decoding_comparison(
        args.single_performance_dir,
        args.self_consistency_performance_dir,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    task_scores.to_csv(output_dir / "task_scores.csv", index=False)
    model_summary.to_csv(output_dir / "model_summary.csv", index=False)
    print(model_summary.to_string(index=False))


if __name__ == "__main__":
    main()
