"""Overall performance analysis for paired Direct and ER task scores."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


REQUIRED_COLUMNS = {
    "model",
    "task",
    "direct_score",
    "cot_score",
}
MODEL_SUMMARY_REQUIRED_COLUMNS = {
    "model",
    "direct_score",
    "cot_score",
}


def load_task_scores(path: str | Path) -> pd.DataFrame:
    """Load and validate one tidy task-level score table."""
    frame = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Task score table is missing columns: {missing}")

    frame = frame.copy()
    for column in ("model", "task"):
        frame[column] = frame[column].astype(str).str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"{column} contains an empty value.")
    for column in ("direct_score", "cot_score"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if frame.duplicated(["model", "task"]).any():
        duplicates = frame.loc[
            frame.duplicated(["model", "task"], keep=False),
            ["model", "task"],
        ]
        raise ValueError(
            "Each model-task pair must be unique. Duplicates: "
            f"{duplicates.drop_duplicates().to_dict(orient='records')}"
        )
    return frame


def load_model_summary(path: str | Path) -> pd.DataFrame:
    """Load a pre-aggregated model table such as an exported result workbook."""
    frame = pd.read_csv(path)
    missing = sorted(MODEL_SUMMARY_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Model summary is missing columns: {missing}")
    if frame["model"].isna().any():
        raise ValueError("model contains a missing value.")
    frame = frame.copy()
    frame["model"] = frame["model"].astype(str).str.strip()
    if frame["model"].eq("").any():
        raise ValueError("model contains an empty value.")
    if frame["model"].duplicated().any():
        duplicates = sorted(frame.loc[frame["model"].duplicated(), "model"].unique())
        raise ValueError(f"Each model summary row must be unique: {duplicates}")

    numeric_columns = [
        column
        for column in (
            "direct_score",
            "direct_ci_low",
            "direct_ci_high",
            "cot_score",
            "cot_ci_low",
            "cot_ci_high",
            "few_shot_score",
            "few_shot_ci_low",
            "few_shot_ci_high",
            "paired_p_value",
        )
        if column in frame
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    frame["delta_score"] = frame["cot_score"] - frame["direct_score"]
    frame["relative_change_pct"] = np.where(
        frame["direct_score"].ne(0),
        frame["delta_score"] / frame["direct_score"] * 100,
        np.nan,
    )
    frame["direct_rank"] = (
        frame["direct_score"].rank(method="min", ascending=False).astype(int)
    )
    frame["cot_rank"] = (
        frame["cot_score"].rank(method="min", ascending=False).astype(int)
    )
    return frame.sort_values("direct_score", ascending=False).reset_index(drop=True)


def _mean_ci(values: pd.Series, confidence: float = 0.95) -> tuple[float, float, float]:
    """Return mean and a two-sided t confidence interval."""
    array = np.asarray(values.dropna(), dtype=float)
    if len(array) == 0:
        return np.nan, np.nan, np.nan
    mean = float(array.mean())
    if len(array) == 1 or np.allclose(array, array[0]):
        return mean, mean, mean
    half_width = float(
        stats.t.ppf((1 + confidence) / 2, len(array) - 1)
        * stats.sem(array)
    )
    return mean, mean - half_width, mean + half_width


def _paired_p_value(direct: pd.Series, cot: pd.Series) -> float:
    """Run a paired t-test over task scores, handling constant differences."""
    direct_array = np.asarray(direct, dtype=float)
    cot_array = np.asarray(cot, dtype=float)
    mask = np.isfinite(direct_array) & np.isfinite(cot_array)
    direct_array = direct_array[mask]
    cot_array = cot_array[mask]
    if len(direct_array) < 2:
        return np.nan
    difference = cot_array - direct_array
    if np.allclose(difference, 0):
        return 1.0
    if np.allclose(difference, difference[0]):
        return 0.0
    return float(stats.ttest_rel(cot_array, direct_array).pvalue)


def summarize_models(task_scores: pd.DataFrame) -> pd.DataFrame:
    """Compute paired model-level Direct/ER summaries across tasks."""
    missing = sorted(REQUIRED_COLUMNS - set(task_scores.columns))
    if missing:
        raise ValueError(f"Task score table is missing columns: {missing}")

    rows = []
    metadata_columns = [
        column
        for column in ("model_type", "model_domain")
        if column in task_scores.columns
    ]
    for model, group in task_scores.groupby("model", sort=True):
        direct, direct_low, direct_high = _mean_ci(group["direct_score"])
        cot, cot_low, cot_high = _mean_ci(group["cot_score"])
        delta = cot - direct
        row = {
            "model": model,
            "n_tasks": int(len(group)),
            "direct_score": direct,
            "direct_ci_low": direct_low,
            "direct_ci_high": direct_high,
            "cot_score": cot,
            "cot_ci_low": cot_low,
            "cot_ci_high": cot_high,
            "delta_score": delta,
            "relative_change_pct": (delta / direct * 100) if direct != 0 else np.nan,
            "paired_p_value": _paired_p_value(
                group["direct_score"],
                group["cot_score"],
            ),
        }
        for column in metadata_columns:
            values = group[column].dropna().astype(str).str.strip().unique()
            if len(values) > 1:
                raise ValueError(
                    f"Model {model!r} has inconsistent {column}: {values.tolist()}"
                )
            row[column] = values[0] if len(values) else ""
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary["direct_rank"] = (
        summary["direct_score"].rank(method="min", ascending=False).astype(int)
    )
    summary["cot_rank"] = (
        summary["cot_score"].rank(method="min", ascending=False).astype(int)
    )
    return summary.sort_values("direct_score", ascending=False).reset_index(drop=True)


def build_capability_bins(
    model_summary: pd.DataFrame,
    n_bins: int = 5,
) -> pd.DataFrame:
    """Bin models by Direct performance and summarize ER change in each bin."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    required = {"model", "direct_score", "cot_score"}
    missing = sorted(required - set(model_summary.columns))
    if missing:
        raise ValueError(f"Model summary is missing columns: {missing}")
    if model_summary.empty:
        return pd.DataFrame()

    frame = model_summary.copy()
    effective_bins = min(n_bins, len(frame))
    ranks = frame["direct_score"].rank(method="first", ascending=True)
    frame["capability_bin"] = (
        pd.qcut(ranks, q=effective_bins, labels=False, duplicates="drop").astype(int)
        + 1
    )
    grouped = (
        frame.groupby("capability_bin", as_index=False)
        .agg(
            n_models=("model", "size"),
            mean_direct_score=("direct_score", "mean"),
            mean_cot_score=("cot_score", "mean"),
        )
        .sort_values("capability_bin")
    )
    grouped["delta_score"] = (
        grouped["mean_cot_score"] - grouped["mean_direct_score"]
    )
    grouped["relative_change_pct"] = np.where(
        grouped["mean_direct_score"].ne(0),
        grouped["delta_score"] / grouped["mean_direct_score"] * 100,
        np.nan,
    )
    return grouped.reset_index(drop=True)


def plot_overall_performance(
    model_summary: pd.DataFrame,
    capability_bins: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Create paired scores, change distribution, and capability-bin panels."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame = model_summary.sort_values("direct_score").reset_index(drop=True)
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    x = np.arange(len(frame))
    for index, row in frame.iterrows():
        color = "#6D8FB3" if row["delta_score"] >= 0 else "#D98B7E"
        axes[0].plot(
            [index, index],
            [row["direct_score"], row["cot_score"]],
            color=color,
            linewidth=1,
        )
    axes[0].scatter(x, frame["direct_score"], color="#398E42", s=24, label="Direct")
    axes[0].scatter(x, frame["cot_score"], color="#A03623", s=24, label="ER")
    axes[0].set_xlabel("Models ordered by Direct score")
    axes[0].set_ylabel("Average task score")
    axes[0].set_xticks([])
    axes[0].legend(frameon=False)
    axes[0].set_title("(a) Paired overall scores", loc="left")

    delta = frame["delta_score"].to_numpy(dtype=float)
    bins = max(3, min(20, int(np.ceil(np.sqrt(len(delta)) * 2))))
    axes[1].hist(
        delta[delta < 0],
        bins=bins,
        color="#D98B7E",
        edgecolor="white",
        label="Degraded",
    )
    axes[1].hist(
        delta[delta >= 0],
        bins=bins,
        color="#6D8FB3",
        edgecolor="white",
        label="Improved",
    )
    axes[1].axvline(0, color="#333333", linestyle="--", linewidth=1)
    axes[1].set_xlabel("ER − Direct score")
    axes[1].set_ylabel("Number of models")
    axes[1].set_title("(b) Model-level change", loc="left")
    axes[1].legend(frameon=False)

    axes[2].plot(
        capability_bins["mean_direct_score"],
        capability_bins["relative_change_pct"],
        marker="o",
        color="#6F4E7C",
    )
    axes[2].axhline(0, color="#333333", linestyle="--", linewidth=1)
    for _, row in capability_bins.iterrows():
        axes[2].annotate(
            f"B{int(row['capability_bin'])}",
            (row["mean_direct_score"], row["relative_change_pct"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axes[2].set_xlabel("Mean Direct score in capability bin")
    axes[2].set_ylabel("Relative change (%)")
    axes[2].set_title("(c) Change by Direct capability", loc="left")

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path
