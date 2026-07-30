"""CUI overlap and coverage analysis for input text and ER traces."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KEY_COLUMNS = ["model", "task", "id"]
PERFORMANCE_COLUMNS = set(KEY_COLUMNS + ["direct_score", "cot_score"])
ANNOTATION_COLUMNS = set(KEY_COLUMNS + ["source", "cui"])
ALIGNMENT_METRICS = ("alignment_overlap", "alignment_coverage")


def load_performance(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"id": str})
    missing = sorted(PERFORMANCE_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Performance table is missing columns: {missing}")
    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError("Each model-task-id performance row must be unique.")
    frame["direct_score"] = pd.to_numeric(frame["direct_score"], errors="raise")
    frame["cot_score"] = pd.to_numeric(frame["cot_score"], errors="raise")
    return frame


def _coerce_valid_response(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "valid"}:
        return True
    if normalized in {"0", "false", "no", "invalid"}:
        return False
    raise ValueError(f"Cannot parse cot_valid value: {value!r}")


def select_analysis_cohort(
    performance: pd.DataFrame,
    language: str | None = None,
    min_valid_response_rate: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select a language and models above an ER valid-response-rate threshold.

    Valid-response rates are calculated over the full supplied table before
    language filtering. Provide per-instance ``cot_valid`` values or a
    model-level ``valid_response_rate`` repeated on its instance rows.
    """
    frame = performance.copy()
    rates = pd.DataFrame(columns=["model", "valid_response_rate"])
    if min_valid_response_rate is not None:
        if not 0 <= min_valid_response_rate <= 1:
            raise ValueError("min_valid_response_rate must be between 0 and 1.")
        if "cot_valid" in frame:
            valid = frame["cot_valid"].map(_coerce_valid_response)
            rates = (
                frame.assign(_cot_valid=valid)
                .groupby("model", as_index=False)
                .agg(
                    valid_response_rate=("_cot_valid", "mean"),
                    n_responses=("_cot_valid", "size"),
                )
            )
        elif "valid_response_rate" in frame:
            frame["valid_response_rate"] = pd.to_numeric(
                frame["valid_response_rate"],
                errors="raise",
            )
            if not frame["valid_response_rate"].between(0, 1).all():
                raise ValueError("valid_response_rate values must be between 0 and 1.")
            ranges = frame.groupby("model")["valid_response_rate"].agg(["min", "max"])
            inconsistent = ranges[~np.isclose(ranges["min"], ranges["max"])]
            if not inconsistent.empty:
                raise ValueError(
                    "valid_response_rate must be consistent within each model."
                )
            rates = (
                frame.groupby("model", as_index=False)
                .agg(valid_response_rate=("valid_response_rate", "first"))
            )
        else:
            raise ValueError(
                "A valid-response threshold requires a cot_valid or "
                "valid_response_rate column."
            )
        eligible_models = rates.loc[
            rates["valid_response_rate"].gt(min_valid_response_rate),
            "model",
        ]
        frame = frame[frame["model"].isin(eligible_models)]

    if language is not None:
        if "language" not in frame:
            raise ValueError("Language filtering requires a 'language' column.")
        frame = frame[
            frame["language"].astype(str).str.casefold().eq(language.casefold())
        ]
    if frame.empty:
        raise ValueError("No performance rows remain after cohort selection.")
    return frame.reset_index(drop=True), rates.reset_index(drop=True)


def load_annotations(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"id": str, "cui": str})
    missing = sorted(ANNOTATION_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Annotation table is missing columns: {missing}")
    frame["source"] = frame["source"].astype(str).str.lower().str.strip()
    invalid = sorted(set(frame["source"]) - {"input", "reasoning"})
    if invalid:
        raise ValueError(f"Unknown annotation source values: {invalid}")
    frame["cui"] = frame["cui"].fillna("").astype(str).str.upper().str.strip()
    return frame


def load_model_valid_response_rates(
    path: str | Path,
    rate_column: str = "cot_valid_response_rate",
) -> pd.DataFrame:
    """Load model-level valid-response rates expressed as proportions."""
    frame = pd.read_csv(path)
    required = {"model", rate_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Valid-response table is missing columns: {missing}")
    if frame["model"].duplicated().any():
        raise ValueError("Each valid-response table model must be unique.")
    frame = frame.copy()
    frame["model"] = frame["model"].astype(str).str.strip()
    frame[rate_column] = pd.to_numeric(frame[rate_column], errors="raise")
    if not frame[rate_column].between(0, 1).all():
        raise ValueError(f"{rate_column} values must be between 0 and 1.")
    return frame[["model", rate_column]].rename(
        columns={rate_column: "valid_response_rate"}
    )


def attach_model_valid_response_rates(
    performance: pd.DataFrame,
    valid_response_rates: pd.DataFrame,
) -> pd.DataFrame:
    """Attach one model-level valid-response rate to instance rows."""
    required = {"model", "valid_response_rate"}
    missing = sorted(required - set(valid_response_rates.columns))
    if missing:
        raise ValueError(f"Valid-response table is missing columns: {missing}")
    if valid_response_rates["model"].duplicated().any():
        raise ValueError("Each valid-response table model must be unique.")
    merged = performance.merge(
        valid_response_rates,
        on="model",
        how="left",
        validate="many_to_one",
    )
    missing_models = sorted(
        merged.loc[merged["valid_response_rate"].isna(), "model"].unique()
    )
    if missing_models:
        raise ValueError(
            f"Valid-response rates are missing for models: {missing_models}"
        )
    return merged


def _sets_by_key(annotations: pd.DataFrame) -> dict[tuple[str, str, str, str], set[str]]:
    mapping: dict[tuple[str, str, str, str], set[str]] = {}
    for key, group in annotations.groupby(KEY_COLUMNS + ["source"], dropna=False):
        mapping[tuple(str(value) for value in key)] = {
            cui for cui in group["cui"] if cui
        }
    return mapping


def compute_concept_alignment(
    performance: pd.DataFrame,
    annotations: pd.DataFrame,
) -> pd.DataFrame:
    """Join normalized cTAKES CUIs and calculate per-instance alignment."""
    missing_performance = sorted(PERFORMANCE_COLUMNS - set(performance.columns))
    missing_annotations = sorted(ANNOTATION_COLUMNS - set(annotations.columns))
    if missing_performance:
        raise ValueError(f"Performance table is missing columns: {missing_performance}")
    if missing_annotations:
        raise ValueError(f"Annotation table is missing columns: {missing_annotations}")

    concept_sets = _sets_by_key(annotations)
    rows = []
    for record in performance.to_dict(orient="records"):
        base_key = tuple(str(record[column]) for column in KEY_COLUMNS)
        input_cuis = concept_sets.get(base_key + ("input",), set())
        reasoning_cuis = concept_sets.get(base_key + ("reasoning",), set())
        intersection = input_cuis & reasoning_cuis
        union = input_cuis | reasoning_cuis
        row = dict(record)
        row.update(
            {
                "n_input_concepts": len(input_cuis),
                "n_reasoning_concepts": len(reasoning_cuis),
                "n_shared_concepts": len(intersection),
                "input_cuis": "|".join(sorted(input_cuis)),
                "reasoning_cuis": "|".join(sorted(reasoning_cuis)),
                "alignment_overlap": (
                    len(intersection) / len(union) if union else np.nan
                ),
                "alignment_coverage": (
                    len(intersection) / len(input_cuis) if input_cuis else np.nan
                ),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def assign_alignment_bins(
    aligned_instances: pd.DataFrame,
    metric: str,
    num_bins: int = 10,
) -> pd.DataFrame:
    """Assign within-model-task alignment bins for one alignment metric."""
    if metric not in ALIGNMENT_METRICS:
        raise ValueError(f"metric must be one of {ALIGNMENT_METRICS}.")
    if num_bins < 1:
        raise ValueError("num_bins must be >= 1.")
    frame = aligned_instances.dropna(subset=[metric]).copy()
    pieces = []
    for _, group in frame.groupby(["model", "task"], sort=True):
        ordered = group.sort_values([metric, "id"], kind="stable").copy()
        rank = np.arange(len(ordered))
        ordered["alignment_bin"] = (
            np.floor(rank * num_bins / len(ordered)).astype(int) + 1
        )
        ordered["alignment_metric"] = metric
        pieces.append(ordered)
    return pd.concat(pieces, ignore_index=True) if pieces else frame


def aggregate_alignment_bins(
    aligned_instances: pd.DataFrame,
    num_bins: int = 10,
) -> pd.DataFrame:
    """Aggregate paired scores by overlap and coverage bins."""
    summaries = []
    for metric in ALIGNMENT_METRICS:
        binned = assign_alignment_bins(aligned_instances, metric, num_bins=num_bins)
        if binned.empty:
            continue
        per_task = (
            binned.groupby(
                ["alignment_metric", "model", "task", "alignment_bin"],
                as_index=False,
            )
            .agg(
                direct_score=("direct_score", "mean"),
                cot_score=("cot_score", "mean"),
                mean_alignment=(metric, "mean"),
                n_samples=("id", "size"),
            )
        )
        overall = (
            per_task.groupby(
                ["alignment_metric", "alignment_bin"],
                as_index=False,
            )
            .agg(
                direct_score=("direct_score", "mean"),
                cot_score=("cot_score", "mean"),
                mean_alignment=("mean_alignment", "mean"),
                n_samples=("n_samples", "sum"),
                n_models=("model", "nunique"),
                n_model_tasks=("task", "size"),
            )
        )
        overall["delta_score"] = overall["cot_score"] - overall["direct_score"]
        overall["relative_change_pct"] = np.where(
            overall["direct_score"].ne(0),
            overall["delta_score"] / overall["direct_score"] * 100,
            np.nan,
        )
        summaries.append(overall)
    return pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()


def plot_alignment(
    alignment_summary: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot paired scores across concept-overlap and concept-coverage bins."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    titles = {
        "alignment_overlap": "(a) CUI overlap (Jaccard)",
        "alignment_coverage": "(b) Input-CUI coverage",
    }
    for axis, metric in zip(axes, ALIGNMENT_METRICS):
        frame = alignment_summary[
            alignment_summary["alignment_metric"].eq(metric)
        ].sort_values("alignment_bin")
        axis.plot(
            frame["alignment_bin"],
            frame["direct_score"],
            marker="o",
            color="#398E42",
            label="Direct",
        )
        axis.plot(
            frame["alignment_bin"],
            frame["cot_score"],
            marker="s",
            color="#A03623",
            label="ER",
        )
        axis.set_xlabel("Within-model-task alignment bin")
        axis.set_title(titles[metric], loc="left")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Task-macro score")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path
