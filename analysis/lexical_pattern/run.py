"""Command-line entry point for lexical trace analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .analysis import (
    generate_scattertext_html,
    informative_log_odds,
    plot_term_frequencies,
    prepare_lexical_documents,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare lexical patterns in correct and incorrect ER traces."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="analysis/lexical_pattern/output")
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--prior-strength", type=float, default=1000.0)
    parser.add_argument("--scattertext-html", action="store_true")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    traces = pd.read_csv(args.input, dtype={"id": str})
    documents = prepare_lexical_documents(traces)
    statistics = informative_log_odds(
        documents,
        prior_strength=args.prior_strength,
        min_count=args.min_count,
    )
    documents.to_csv(output_dir / "prepared_documents.csv", index=False)
    statistics.to_csv(output_dir / "term_statistics.csv", index=False)
    plot_term_frequencies(statistics, output_dir / "lexical_patterns.png")
    if args.scattertext_html:
        generate_scattertext_html(
            documents,
            output_dir / "scattertext.html",
        )


if __name__ == "__main__":
    main()
