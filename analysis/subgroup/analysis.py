"""Subgroup summaries for paired Direct and explicit-reasoning scores."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_subgroup_scores(
    path: str | Path,
    subgroup: str,
) -> pd.DataFrame:
    """Load one pre-aggregated model-by-subgroup paired score table."""
    frame = pd.read_csv(path)
    required = {"model", subgroup, "direct_score", "cot_score"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Subgroup score table is missing columns: {missing}")
    frame = frame.copy()
    for column in ("model", subgroup):
        frame[column] = frame[column].astype(str).str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"{column} contains an empty value.")
    for column in ("direct_score", "cot_score"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if frame.duplicated(["model", subgroup]).any():
        raise ValueError(f"Each model-{subgroup} pair must be unique.")
    return frame


def _select_models(
    frame: pd.DataFrame,
    models: Sequence[str] | None,
) -> pd.DataFrame:
    if models is None:
        return frame
    requested = list(dict.fromkeys(models))
    missing_models = sorted(set(requested) - set(frame["model"]))
    if missing_models:
        raise ValueError(f"Requested models are absent: {missing_models}")
    return frame[frame["model"].isin(requested)]


def _add_changes(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["delta_score"] = frame["cot_score"] - frame["direct_score"]
    frame["relative_change_pct"] = np.where(
        frame["direct_score"].ne(0),
        frame["delta_score"] / frame["direct_score"] * 100,
        np.nan,
    )
    return frame


def _overall_summary(per_model: pd.DataFrame, subgroup: str) -> pd.DataFrame:
    overall = (
        per_model.groupby(subgroup, as_index=False)
        .agg(
            n_models=("model", "nunique"),
            mean_direct_score=("direct_score", "mean"),
            mean_cot_score=("cot_score", "mean"),
        )
        .sort_values(subgroup)
    )
    overall["delta_score"] = (
        overall["mean_cot_score"] - overall["mean_direct_score"]
    )
    overall["relative_change_pct"] = np.where(
        overall["mean_direct_score"].ne(0),
        overall["delta_score"] / overall["mean_direct_score"] * 100,
        np.nan,
    )
    return overall.reset_index(drop=True)


def summarize_preaggregated_subgroup(
    subgroup_scores: pd.DataFrame,
    subgroup: str,
    models: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize an already aggregated model-by-language or model-by-task table."""
    required = {"model", subgroup, "direct_score", "cot_score"}
    missing = sorted(required - set(subgroup_scores.columns))
    if missing:
        raise ValueError(f"Subgroup score table is missing columns: {missing}")
    frame = _select_models(subgroup_scores.copy(), models)
    if frame.empty:
        raise ValueError(f"No rows remain for subgroup {subgroup!r}.")
    per_model = _add_changes(frame).sort_values([subgroup, "model"])
    return per_model.reset_index(drop=True), _overall_summary(per_model, subgroup)


def summarize_subgroup(
    task_scores: pd.DataFrame,
    subgroup: str,
    models: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Summarize Direct and ER scores by model and subgroup.

    Tasks are averaged within each model-subgroup pair first. Overall subgroup
    values then average those model-level means, ensuring each selected model
    has equal weight even if task counts differ.
    """
    required = {"model", "task", "direct_score", "cot_score", subgroup}
    missing = sorted(required - set(task_scores.columns))
    if missing:
        raise ValueError(f"Task score table is missing columns: {missing}")

    frame = task_scores.copy()
    frame = _select_models(frame, models)
    frame = frame.dropna(subset=[subgroup, "direct_score", "cot_score"])
    frame[subgroup] = frame[subgroup].astype(str).str.strip()
    frame = frame[frame[subgroup].ne("")]
    if frame.empty:
        raise ValueError(f"No rows remain for subgroup {subgroup!r}.")

    per_model = (
        frame.groupby(["model", subgroup], as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            direct_score=("direct_score", "mean"),
            cot_score=("cot_score", "mean"),
        )
        .sort_values([subgroup, "model"])
    )
    per_model = _add_changes(per_model)
    return per_model.reset_index(drop=True), _overall_summary(per_model, subgroup)


def plot_subgroup_changes(
    language_summary: pd.DataFrame,
    task_type_summary: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot average relative ER changes for language and task-type subgroups."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for axis, frame, column, title in [
        (axes[0], language_summary, "language", "(a) Language"),
        (axes[1], task_type_summary, "task_type", "(b) Task type"),
    ]:
        if column not in frame:
            raise ValueError(f"Subgroup summary is missing {column!r}.")
        ordered = frame.sort_values("relative_change_pct")
        colors = np.where(
            ordered["relative_change_pct"].ge(0),
            "#6D8FB3",
            "#D98B7E",
        )
        axis.barh(
            ordered[column],
            ordered["relative_change_pct"],
            color=colors,
        )
        axis.axvline(0, color="#333333", linestyle="--", linewidth=1)
        axis.set_xlabel("Relative change: (ER − Direct) / Direct (%)")
        axis.set_title(title, loc="left")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path
