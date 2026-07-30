"""Command-line entry point for reasoning-length analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import (
    aggregate_length_deciles,
    assign_length_deciles,
    load_paired_instances,
    plot_length_deciles,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze paired Direct/ER scores by ER trace length."
    )
    parser.add_argument("--input", required=True, help="Paired instance CSV.")
    parser.add_argument("--output-dir", default="analysis/length/output")
    parser.add_argument("--bins", type=int, default=10)
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paired = load_paired_instances(args.input)
    binned = assign_length_deciles(paired, num_bins=args.bins)
    summary = aggregate_length_deciles(binned)
    binned.to_csv(output_dir / "paired_instances_with_length_bins.csv", index=False)
    summary.to_csv(output_dir / "length_bin_summary.csv", index=False)
    plot_length_deciles(summary, output_dir / "length_performance.png")


if __name__ == "__main__":
    main()
