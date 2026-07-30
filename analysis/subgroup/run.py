"""Command-line entry point for language and task-type subgroup analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from analysis.overall_performance.analysis import load_task_scores

from .analysis import (
    load_subgroup_scores,
    plot_subgroup_changes,
    summarize_preaggregated_subgroup,
    summarize_subgroup,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze paired Direct/ER performance by language and task type."
    )
    parser.add_argument(
        "--input",
        help="Optional task-level CSV containing language and task_type.",
    )
    parser.add_argument(
        "--language-input",
        help="Pre-aggregated model-by-language paired score CSV.",
    )
    parser.add_argument(
        "--task-type-input",
        help="Pre-aggregated model-by-task-type paired score CSV.",
    )
    parser.add_argument("--output-dir", default="analysis/subgroup/output")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional representative model subset.",
    )
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    use_task_input = args.input is not None
    use_aggregate_inputs = (
        args.language_input is not None or args.task_type_input is not None
    )
    if use_task_input == use_aggregate_inputs:
        raise ValueError(
            "Provide either --input, or both --language-input and "
            "--task-type-input."
        )
    if use_aggregate_inputs and not (
        args.language_input and args.task_type_input
    ):
        raise ValueError(
            "Both --language-input and --task-type-input are required."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if use_task_input:
        task_scores = load_task_scores(args.input)
        language_models, language_overall = summarize_subgroup(
            task_scores,
            subgroup="language",
            models=args.models,
        )
        task_models, task_overall = summarize_subgroup(
            task_scores,
            subgroup="task_type",
            models=args.models,
        )
    else:
        language_scores = load_subgroup_scores(
            args.language_input,
            subgroup="language",
        )
        task_type_scores = load_subgroup_scores(
            args.task_type_input,
            subgroup="task_type",
        )
        language_models, language_overall = summarize_preaggregated_subgroup(
            language_scores,
            subgroup="language",
            models=args.models,
        )
        task_models, task_overall = summarize_preaggregated_subgroup(
            task_type_scores,
            subgroup="task_type",
            models=args.models,
        )
    language_models.to_csv(output_dir / "language_by_model.csv", index=False)
    language_overall.to_csv(output_dir / "language_overall.csv", index=False)
    task_models.to_csv(output_dir / "task_type_by_model.csv", index=False)
    task_overall.to_csv(output_dir / "task_type_overall.csv", index=False)
    plot_subgroup_changes(
        language_overall,
        task_overall,
        output_dir / "subgroup_changes.png",
    )


if __name__ == "__main__":
    main()
