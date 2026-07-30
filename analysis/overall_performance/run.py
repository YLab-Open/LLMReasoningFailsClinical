"""Command-line entry point for overall paired performance analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import (
    build_capability_bins,
    load_model_summary,
    load_task_scores,
    plot_overall_performance,
    summarize_models,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize paired Direct and explicit-reasoning task scores."
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="Tidy task-level score CSV.")
    inputs.add_argument(
        "--model-summary",
        help="Pre-aggregated model score CSV with Direct and ER columns.",
    )
    parser.add_argument("--output-dir", default="analysis/overall_performance/output")
    parser.add_argument("--capability-bins", type=int, default=5)
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.model_summary:
        model_summary = load_model_summary(args.model_summary)
    else:
        task_scores = load_task_scores(args.input)
        model_summary = summarize_models(task_scores)
    capability_bins = build_capability_bins(
        model_summary,
        n_bins=args.capability_bins,
    )
    model_summary.to_csv(output_dir / "model_summary.csv", index=False)
    capability_bins.to_csv(output_dir / "capability_bins.csv", index=False)
    plot_overall_performance(
        model_summary,
        capability_bins,
        output_dir / "overall_performance.png",
    )

    delta = model_summary["delta_score"]
    summary = {
        "n_models": int(len(model_summary)),
        "n_degraded": int(delta.lt(0).sum()),
        "n_improved": int(delta.gt(0).sum()),
        "n_unchanged": int(delta.eq(0).sum()),
        "mean_delta": float(delta.mean()),
        "median_delta": float(delta.median()),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
