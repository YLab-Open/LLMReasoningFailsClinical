"""Build public aggregate analysis examples from benchmark result exports."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


REPRESENTATIVE_MODELS = (
    "gpt-4o",
    "Qwen2.5-72B-Instruct",
    "Llama-3.3-70B-Instruct",
    "medgemma-27b-it",
)
EXAMPLE_MODELS = (
    "gpt-4o",
    "gemini-2.5-flash",
    "DeepSeek-R1",
    "Qwen3-Next-80B-A3B-Thinking",
    "Athene-V2-Chat",
    "Qwen2.5-72B-Instruct",
    "Llama-3.3-70B-Instruct",
    "medgemma-27b-it",
    "HuatuoGPT-o1-72B",
    "MeLLaMA-70B-chat",
    "gemma-3-1b-it",
    "meditron-7b",
)
LANGUAGE_COLUMNS = {
    "Chinese": "Score ZH",
    "English": "Score EN",
    "French": "Score FR",
    "German": "Score DE",
    "Japanese": "Score JA",
    "Norwegian": "Score NO",
    "Portuguese": "Score PT",
    "Russian": "Score RU",
    "Spanish": "Score ES",
}
TASK_TYPE_COLUMNS = {
    "Text Classification": "Score CLF",
    "Normalization and Coding": "Score NOR",
    "Semantic Similarity": "Score SS",
    "Natural Language Inference": "Score NLI",
    "Event Extraction": "Score EE",
    "Named Entity Recognition": "Score NER",
    "Question Answering": "Score QA",
    "Summarization": "Score SUM",
}
INTERVAL_PATTERN = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*"
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]\s*$"
)


def _read_indexed_excel(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path)
    first_column = frame.columns[0]
    return frame.rename(columns={first_column: "model"}).set_index("model")


def _parse_interval(value: str) -> tuple[float, float, float]:
    match = INTERVAL_PATTERN.match(str(value))
    if not match:
        raise ValueError(f"Cannot parse score interval: {value!r}")
    return tuple(float(item) for item in match.groups())


def _parse_score(value) -> float:
    return float(str(value).split()[0])


def build_model_examples(
    aggregate_dir: Path,
    models: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read overall performance and valid-response workbooks."""
    inference = _read_indexed_excel(
        aggregate_dir / "LLMs-Inference strategy.xlsx"
    )
    if models is not None:
        missing_models = sorted(set(models) - set(inference.index))
        if missing_models:
            raise ValueError(
                f"Models missing from inference workbook: {missing_models}"
            )
        inference = inference.loc[models]
    rows = []
    for model, record in inference.iterrows():
        direct, direct_low, direct_high = _parse_interval(record["Score zero-shot"])
        cot, cot_low, cot_high = _parse_interval(record["Score cot"])
        few, few_low, few_high = _parse_interval(record["Score few-shot"])
        rows.append(
            {
                "model": model,
                "model_type": record["Model Type"],
                "model_domain": record["Model Domain"],
                "direct_score": direct,
                "direct_ci_low": direct_low,
                "direct_ci_high": direct_high,
                "cot_score": cot,
                "cot_ci_low": cot_low,
                "cot_ci_high": cot_high,
                "few_shot_score": few,
                "few_shot_ci_low": few_low,
                "few_shot_ci_high": few_high,
                "paired_p_value": float(record["P value cot vs zero-shot"]),
            }
        )
    model_scores = pd.DataFrame(rows)

    invalid = _read_indexed_excel(aggregate_dir / "LLMs-Invalid rate.xlsx")
    invalid = invalid.loc[model_scores["model"]]
    valid_rates = (
        invalid[["Score zero-shot", "Score cot", "Score few-shot"]]
        .rename(
            columns={
                "Score zero-shot": "direct_valid_response_rate",
                "Score cot": "cot_valid_response_rate",
                "Score few-shot": "few_shot_valid_response_rate",
            }
        )
        .div(100)
        .round(4)
        .reset_index()
        .merge(
            model_scores[["model", "model_type", "model_domain"]],
            on="model",
            how="left",
            validate="one_to_one",
        )
    )
    valid_rates = valid_rates[
        [
            "model",
            "model_type",
            "model_domain",
            "direct_valid_response_rate",
            "cot_valid_response_rate",
            "few_shot_valid_response_rate",
        ]
    ]
    return model_scores, valid_rates


def _collect_subgroup_scores(
    performance_csv_dir: Path,
    prompt_mode: str,
    models: list[str],
) -> tuple[dict, dict]:
    """Reproduce the primary-metric subgroup aggregation from exported CSVs."""
    language_values = defaultdict(lambda: defaultdict(list))
    task_type_values = defaultdict(lambda: defaultdict(list))
    suffix = "" if prompt_mode == "direct" else "-CoT"
    for family in ("CLF", "EXT", "GEN"):
        path = (
            performance_csv_dir
            / f"Clinical Benchmark and LLM - B-{family}{suffix}.csv"
        )
        frame = pd.read_csv(path)
        model_names = [
            column.strip()
            for column in frame.columns[8:]
            if "Unnamed" not in column
            and not column.endswith((".1", ".2", ".3"))
        ]
        increment = (frame.shape[1] - 8) // len(model_names)
        start = 8 if family == "CLF" else 9
        model_columns = dict(
            zip(model_names, range(start, frame.shape[1], increment))
        )
        missing_models = sorted(set(models) - set(model_columns))
        if missing_models:
            raise ValueError(f"Models missing from {path.name}: {missing_models}")

        for index, row in frame.iterrows():
            if index < 1 or index == frame.shape[0] - 1:
                continue
            language = str(row.iloc[1])
            task_type = str(row.iloc[0])
            for model in models:
                score = _parse_score(row.iloc[model_columns[model]])
                language_values[language][model].append(score)
                task_type_values[task_type][model].append(score)

    def average(values):
        return {
            group: {
                model: float(np.nanmean(scores))
                for model, scores in model_values.items()
            }
            for group, model_values in values.items()
        }

    return average(language_values), average(task_type_values)


def _validate_direct_workbook(
    workbook: pd.DataFrame,
    computed: dict,
    column_map: dict[str, str],
    models: list[str],
) -> None:
    for group, column in column_map.items():
        for model in models:
            workbook_value = float(workbook.loc[model, column])
            computed_value = round(computed[group][model], 1)
            if not np.isclose(workbook_value, computed_value, atol=0.05):
                raise ValueError(
                    f"Direct subgroup mismatch for {model}, {group}: "
                    f"workbook={workbook_value}, computed={computed_value}"
                )


def build_subgroup_examples(
    aggregate_dir: Path,
    performance_csv_dir: Path,
    models: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build paired language and task-type examples for representative models."""
    language_book = _read_indexed_excel(
        aggregate_dir / "LLMs-Language-zero shot.xlsx"
    )
    task_book = _read_indexed_excel(
        aggregate_dir / "LLMs-Task-zero shot.xlsx"
    )
    direct_language, direct_task = _collect_subgroup_scores(
        performance_csv_dir,
        "direct",
        models,
    )
    cot_language, cot_task = _collect_subgroup_scores(
        performance_csv_dir,
        "cot",
        models,
    )
    _validate_direct_workbook(
        language_book,
        direct_language,
        LANGUAGE_COLUMNS,
        models,
    )
    _validate_direct_workbook(
        task_book,
        direct_task,
        TASK_TYPE_COLUMNS,
        models,
    )

    language_rows = []
    task_rows = []
    for model in models:
        metadata = {
            "model": model,
            "model_type": language_book.loc[model, "Model Type"],
            "model_domain": language_book.loc[model, "Model Domain"],
        }
        for language, column in LANGUAGE_COLUMNS.items():
            language_rows.append(
                {
                    **metadata,
                    "language": language,
                    "direct_score": float(language_book.loc[model, column]),
                    "cot_score": round(cot_language[language][model], 1),
                }
            )
        for task_type, column in TASK_TYPE_COLUMNS.items():
            task_rows.append(
                {
                    **metadata,
                    "task_type": task_type,
                    "direct_score": float(task_book.loc[model, column]),
                    "cot_score": round(cot_task[task_type][model], 1),
                }
            )
    return pd.DataFrame(language_rows), pd.DataFrame(task_rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate aggregate score examples from result exports."
    )
    parser.add_argument("--aggregate-dir", type=Path, required=True)
    parser.add_argument("--performance-csv-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(REPRESENTATIVE_MODELS),
        help="Representative models included in subgroup examples.",
    )
    parser.add_argument(
        "--example-models",
        nargs="+",
        default=list(EXAMPLE_MODELS),
        help="Models included in overall and valid-response examples.",
    )
    args = parser.parse_args(argv)

    model_scores, valid_rates = build_model_examples(
        args.aggregate_dir,
        models=args.example_models,
    )
    language_scores, task_scores = build_subgroup_examples(
        args.aggregate_dir,
        args.performance_csv_dir,
        args.models,
    )

    overall_examples = (
        args.output_root / "analysis" / "overall_performance" / "examples"
    )
    subgroup_examples = args.output_root / "analysis" / "subgroup" / "examples"
    concept_examples = (
        args.output_root / "analysis" / "medical_concept" / "examples"
    )
    for directory in (overall_examples, subgroup_examples, concept_examples):
        directory.mkdir(parents=True, exist_ok=True)

    model_scores.to_csv(
        overall_examples / "model_prompt_scores.csv",
        index=False,
    )
    language_scores.to_csv(
        subgroup_examples / "language_scores.csv",
        index=False,
    )
    task_scores.to_csv(
        subgroup_examples / "task_type_scores.csv",
        index=False,
    )
    valid_rates.to_csv(
        concept_examples / "model_valid_response_rates.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
