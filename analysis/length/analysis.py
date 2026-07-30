"""Paired Direct/ER performance analysis by reasoning-trace length."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import regex


REQUIRED_COLUMNS = {
    "model",
    "task",
    "id",
    "direct_score",
    "cot_score",
    "reasoning_trace",
}
WORD_PATTERN = regex.compile(
    r"[0-9]+(?:\.[0-9]+)?"
    r"|\p{Han}"
    r"|\p{Hiragana}+"
    r"|\p{Katakana}+"
    r"|\p{Cyrillic}+"
    r"|\p{Latin}+(?:[-'][\p{Latin}]+)*"
)


def extract_reasoning_trace(output: str) -> str:
    """Extract the rationale before a known final-answer marker."""
    text = str(output or "").strip()
    if not text:
        return ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[0].replace("<think>", "", 1).strip()
    if "assistantfinal" in text:
        return text.rsplit("assistantfinal", 1)[0].strip()

    match = re.search(
        r"(?:^|\n)\s*analysis\s*:\s*(.*?)"
        r"(?:\n\s*(?:result|final answer)\s*:)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return match.group(1).strip()

    marker = re.search(
        r"(?:^|\n)\s*(?:result|final answer)\s*:",
        text,
        flags=re.IGNORECASE,
    )
    if marker:
        prefix = text[: marker.start()].strip()
        return re.sub(
            r"^\s*analysis\s*:\s*",
            "",
            prefix,
            flags=re.IGNORECASE,
        ).strip()
    return text


def tokenize_words_multilingual(text: str) -> list[str]:
    """
    Tokenize multilingual reasoning text with Unicode script-aware rules.

    The tokenizer is intentionally model-independent:

    - decimal numbers form one token;
    - every Han character forms one token;
    - consecutive Hiragana, Katakana, or Cyrillic letters form one token;
    - consecutive Latin letters, including diacritics and internal hyphens or
      apostrophes, form one token;
    - punctuation and unsupported symbols are ignored.

    These rules cover the English, Chinese, Spanish, Japanese, German, Russian,
    French, Norwegian, and Portuguese scripts used by the benchmark while
    preserving the original length experiment's treatment of Han characters.
    """
    return WORD_PATTERN.findall(str(text or ""))


def count_words_multilingual(text: str) -> int:
    """Count tokens returned by :func:`tokenize_words_multilingual`."""
    return len(tokenize_words_multilingual(text))


def load_paired_instances(path: str | Path) -> pd.DataFrame:
    """Load a paired instance table and derive reasoning word counts."""
    frame = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Paired instance table is missing columns: {missing}")
    if frame.duplicated(["model", "task", "id"]).any():
        raise ValueError("Each model-task-id row must be unique.")
    frame = frame.copy()
    frame["direct_score"] = pd.to_numeric(frame["direct_score"], errors="raise")
    frame["cot_score"] = pd.to_numeric(frame["cot_score"], errors="raise")
    frame["reasoning_trace"] = frame["reasoning_trace"].fillna("").astype(str)
    frame["trace_word_count"] = frame["reasoning_trace"].map(
        count_words_multilingual
    )
    return frame


def assign_length_deciles(
    paired_instances: pd.DataFrame,
    num_bins: int = 10,
) -> pd.DataFrame:
    """Rank trace lengths within each model-task pair and assign equal-count bins."""
    if num_bins < 1:
        raise ValueError("num_bins must be >= 1.")
    missing = sorted(REQUIRED_COLUMNS - set(paired_instances.columns))
    if missing:
        raise ValueError(f"Paired instance table is missing columns: {missing}")

    frame = paired_instances.copy()
    if "trace_word_count" not in frame:
        frame["trace_word_count"] = frame["reasoning_trace"].map(
            count_words_multilingual
        )
    pieces = []
    for _, group in frame.groupby(["model", "task"], sort=True):
        ordered = group.sort_values(
            ["trace_word_count", "id"],
            kind="stable",
        ).copy()
        rank = np.arange(len(ordered))
        ordered["length_bin"] = np.floor(rank * num_bins / len(ordered)).astype(int) + 1
        pieces.append(ordered)
    return pd.concat(pieces, ignore_index=True) if pieces else frame


def aggregate_length_deciles(binned_instances: pd.DataFrame) -> pd.DataFrame:
    """
    Compute task-macro Direct/ER performance within model-specific length bins.

    Each task contributes one mean to a model-bin aggregate, preventing large
    tasks from dominating the trend.
    """
    required = {
        "model",
        "task",
        "direct_score",
        "cot_score",
        "trace_word_count",
        "length_bin",
    }
    missing = sorted(required - set(binned_instances.columns))
    if missing:
        raise ValueError(f"Binned instance table is missing columns: {missing}")

    per_task = (
        binned_instances.groupby(["model", "task", "length_bin"], as_index=False)
        .agg(
            direct_score=("direct_score", "mean"),
            cot_score=("cot_score", "mean"),
            mean_trace_words=("trace_word_count", "mean"),
            n_samples=("id", "size"),
        )
    )
    overall = (
        per_task.groupby(["model", "length_bin"], as_index=False)
        .agg(
            direct_score=("direct_score", "mean"),
            cot_score=("cot_score", "mean"),
            mean_trace_words=("mean_trace_words", "mean"),
            n_samples=("n_samples", "sum"),
            n_tasks=("task", "nunique"),
        )
        .sort_values(["model", "length_bin"])
    )
    overall["delta_score"] = overall["cot_score"] - overall["direct_score"]
    overall["relative_change_pct"] = np.where(
        overall["direct_score"].ne(0),
        overall["delta_score"] / overall["direct_score"] * 100,
        np.nan,
    )
    return overall.reset_index(drop=True)


def plot_length_deciles(
    length_summary: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot paired Direct and ER scores across length bins for each model."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = list(length_summary["model"].drop_duplicates())
    if not models:
        raise ValueError("Length summary is empty.")
    n_columns = min(2, len(models))
    n_rows = int(np.ceil(len(models) / n_columns))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(6.2 * n_columns, 3.7 * n_rows),
        squeeze=False,
        sharex=True,
    )
    axes_flat = axes.ravel()
    for axis, model in zip(axes_flat, models):
        frame = length_summary[length_summary["model"].eq(model)]
        axis.plot(
            frame["length_bin"],
            frame["direct_score"],
            marker="o",
            color="#398E42",
            label="Direct",
        )
        axis.plot(
            frame["length_bin"],
            frame["cot_score"],
            marker="s",
            color="#A03623",
            label="ER",
        )
        axis.fill_between(
            frame["length_bin"],
            frame["direct_score"],
            frame["cot_score"],
            color="#D9D9D9",
            alpha=0.35,
        )
        axis.set_title(model)
        axis.set_xlabel("Within-model-task trace-length bin")
        axis.set_ylabel("Task-macro score")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False)
    for axis in axes_flat[len(models) :]:
        axis.set_visible(False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path
