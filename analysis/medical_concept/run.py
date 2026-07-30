"""Command-line entry point for medical concept alignment."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import (
    aggregate_alignment_bins,
    attach_model_valid_response_rates,
    compute_concept_alignment,
    load_annotations,
    load_model_valid_response_rates,
    load_performance,
    plot_alignment,
    select_analysis_cohort,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Analyze cTAKES CUI alignment for ER traces."
    )
    parser.add_argument("--performance", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output-dir", default="analysis/medical_concept/output")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument(
        "--valid-response-rates",
        default=None,
        help="Optional model-level valid-response-rate CSV.",
    )
    parser.add_argument(
        "--valid-response-rate-column",
        default="cot_valid_response_rate",
        help="Rate column selected from --valid-response-rates.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language value to retain, such as English.",
    )
    parser.add_argument(
        "--min-valid-response-rate",
        type=float,
        default=None,
        help="Optional exclusive ER valid-response-rate threshold in [0, 1].",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    performance = load_performance(args.performance)
    if args.valid_response_rates:
        rates = load_model_valid_response_rates(
            args.valid_response_rates,
            rate_column=args.valid_response_rate_column,
        )
        performance = attach_model_valid_response_rates(performance, rates)
    performance, valid_response_rates = select_analysis_cohort(
        performance,
        language=args.language,
        min_valid_response_rate=args.min_valid_response_rate,
    )
    annotations = load_annotations(args.annotations)
    aligned = compute_concept_alignment(performance, annotations)
    summary = aggregate_alignment_bins(aligned, num_bins=args.bins)
    aligned.to_csv(output_dir / "instance_alignment.csv", index=False)
    summary.to_csv(output_dir / "alignment_bin_summary.csv", index=False)
    if not valid_response_rates.empty:
        valid_response_rates.to_csv(
            output_dir / "model_valid_response_rates.csv",
            index=False,
        )
    plot_alignment(summary, output_dir / "medical_concept_alignment.png")


if __name__ == "__main__":
    main()
