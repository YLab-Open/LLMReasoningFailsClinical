"""Combine paired task scores across prompt variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis.overall_performance.prepare_table import build_task_score_table
from .prepare import load_prompt_variants


def build_variant_score_tables(
    performance_root: str | Path,
    variants_path: str | Path = "inference/prompt/prompt_variants.json",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return task- and model-level paired score tables for every variant."""
    performance_root = Path(performance_root)
    task_tables = []
    for variant in load_prompt_variants(variants_path):
        variant_id = variant["id"]
        table = build_task_score_table(performance_root / variant_id)
        table.insert(0, "prompt_variant", variant_id)
        task_tables.append(table)
    task_scores = pd.concat(task_tables, ignore_index=True)
    model_summary = (
        task_scores.groupby(["prompt_variant", "model"], as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            direct_score=("direct_score", "mean"),
            cot_score=("cot_score", "mean"),
        )
        .sort_values(["prompt_variant", "model"])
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
        "--performance-root",
        default="experiment/prompt_variants/performance",
    )
    parser.add_argument(
        "--variants-file",
        default="inference/prompt/prompt_variants.json",
    )
    parser.add_argument(
        "--output-dir",
        default="experiment/prompt_variants/output",
    )
    args = parser.parse_args(argv)

    task_scores, model_summary = build_variant_score_tables(
        args.performance_root,
        args.variants_file,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    task_scores.to_csv(output_dir / "task_scores.csv", index=False)
    model_summary.to_csv(output_dir / "model_summary.csv", index=False)
    print(model_summary.to_string(index=False))


if __name__ == "__main__":
    main()
