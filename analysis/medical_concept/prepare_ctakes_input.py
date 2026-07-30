"""Export paired input/reasoning text into a cTAKES document table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "model",
    "task",
    "id",
    "input_text",
    "reasoning_trace",
}


def export_documents(input_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Create one document row for each input and ER reasoning trace."""
    frame = pd.read_csv(input_path, dtype={"id": str})
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Paired text table is missing columns: {missing}")
    documents = []
    for row_index, row in frame.iterrows():
        for source, column in [
            ("input", "input_text"),
            ("reasoning", "reasoning_trace"),
        ]:
            documents.append(
                {
                    "document_id": f"doc-{row_index:06d}-{source}",
                    "model": row["model"],
                    "task": row["task"],
                    "id": row["id"],
                    "source": source,
                    "text": str(row[column]),
                }
            )
    output = pd.DataFrame(documents)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Export input and reasoning documents for cTAKES."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    export_documents(args.input, args.output)


if __name__ == "__main__":
    main()
