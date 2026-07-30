"""Regression tests for the maintained explicit-reasoning analyses."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.length.analysis import (
    aggregate_length_deciles,
    assign_length_deciles,
    count_words_multilingual,
    extract_reasoning_trace,
    load_paired_instances,
    tokenize_words_multilingual,
)
from analysis.length.run import main as run_length
from analysis.lexical_pattern.analysis import (
    generate_scattertext_html,
    informative_log_odds,
    prepare_lexical_documents,
)
from analysis.lexical_pattern.run import main as run_lexical
from analysis.medical_concept.analysis import (
    aggregate_alignment_bins,
    attach_model_valid_response_rates,
    compute_concept_alignment,
    load_annotations,
    load_model_valid_response_rates,
    load_performance,
    select_analysis_cohort,
)
from analysis.medical_concept.prepare_ctakes_input import export_documents
from analysis.medical_concept.run import main as run_medical_concept
from analysis.overall_performance.analysis import (
    build_capability_bins,
    load_model_summary,
    summarize_models,
)
from analysis.overall_performance.prepare_table import build_task_score_table
from analysis.overall_performance.run import main as run_overall
from analysis.subgroup.analysis import (
    load_subgroup_scores,
    summarize_preaggregated_subgroup,
)
from analysis.subgroup.run import main as run_subgroup


ROOT = Path(__file__).resolve().parents[1]
MODEL_SCORE_EXAMPLE = (
    ROOT
    / "analysis"
    / "overall_performance"
    / "examples"
    / "model_prompt_scores.csv"
)
LANGUAGE_EXAMPLE = (
    ROOT / "analysis" / "subgroup" / "examples" / "language_scores.csv"
)
TASK_TYPE_EXAMPLE = (
    ROOT / "analysis" / "subgroup" / "examples" / "task_type_scores.csv"
)
LENGTH_EXAMPLE = (
    ROOT / "analysis" / "length" / "examples" / "paired_instances.csv"
)
CONCEPT_PERFORMANCE = (
    ROOT / "analysis" / "medical_concept" / "examples" / "performance.csv"
)
CONCEPT_ANNOTATIONS = (
    ROOT
    / "analysis"
    / "medical_concept"
    / "examples"
    / "concept_annotations.csv"
)
VALID_RATE_EXAMPLE = (
    ROOT
    / "analysis"
    / "medical_concept"
    / "examples"
    / "model_valid_response_rates.csv"
)
LEXICAL_EXAMPLE = (
    ROOT / "analysis" / "lexical_pattern" / "examples" / "traces.csv"
)


def _write_performance_json(
    path: Path,
    metric: str,
    values: dict[str, float],
) -> None:
    payload = {
        model: {metric: {"mean": value, "std": 0.0, "ci": [value, value]}}
        for model, value in values.items()
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_performance_json_converter_selects_primary_metrics(tmp_path):
    pairs = [
        ("Task-Classification", "accuracy", {"A": 80, "B": 70}, {"A": 75, "B": 65}),
        ("Task-Extraction", "f1_event", {"A": 60, "B": 50}, {"A": 55, "B": 45}),
        ("Task-Generation", "rouge", {"A": 40, "B": 30}, {"A": 35, "B": 25}),
    ]
    for task, metric, direct, cot in pairs:
        _write_performance_json(
            tmp_path / f"{task}.direct.performance.json",
            metric,
            direct,
        )
        _write_performance_json(
            tmp_path / f"{task}.cot.performance.json",
            metric,
            cot,
        )
    metadata_path = tmp_path / "metadata.csv"
    pd.DataFrame(
        {
            "task": [pair[0] for pair in pairs],
            "language": ["English", "Spanish", "English"],
            "task_type": ["Classification", "Extraction", "Generation"],
        }
    ).to_csv(metadata_path, index=False)

    table = build_task_score_table(tmp_path, metadata_path=metadata_path)

    assert len(table) == 6
    assert set(table["primary_metric"]) == {"accuracy", "f1_event", "rouge"}
    assert set(table["language"]) == {"English", "Spanish"}
    row = table[
        table["task"].eq("Task-Extraction") & table["model"].eq("A")
    ].iloc[0]
    assert row["direct_score"] == 60
    assert row["cot_score"] == 55
    summary = summarize_models(table)
    assert len(summary) == 2


def test_performance_json_converter_rejects_unpaired_tasks(tmp_path):
    _write_performance_json(
        tmp_path / "Task.direct.performance.json",
        "accuracy",
        {"A": 80},
    )
    with pytest.raises(ValueError, match="not fully paired"):
        build_task_score_table(tmp_path)


def test_overall_performance_summary_and_cli(tmp_path):
    summary = load_model_summary(MODEL_SCORE_EXAMPLE)
    bins = build_capability_bins(summary, n_bins=5)

    gpt = summary[summary["model"].eq("gpt-4o")].iloc[0]
    medgemma = summary[summary["model"].eq("medgemma-27b-it")].iloc[0]
    assert len(summary) == 12
    assert gpt["direct_score"] == pytest.approx(44.2)
    assert gpt["cot_score"] == pytest.approx(40.7)
    assert gpt["delta_score"] == pytest.approx(-3.5)
    assert medgemma["direct_score"] == pytest.approx(40.8)
    assert medgemma["cot_score"] == pytest.approx(38.2)
    assert len(bins) == 5

    output_dir = tmp_path / "overall"
    run_overall(
        [
            "--model-summary",
            str(MODEL_SCORE_EXAMPLE),
            "--output-dir",
            str(output_dir),
            "--capability-bins",
            "5",
        ]
    )
    assert (output_dir / "model_summary.csv").is_file()
    assert (output_dir / "capability_bins.csv").is_file()
    assert (output_dir / "summary.json").is_file()
    assert (output_dir / "overall_performance.png").stat().st_size > 0


def test_language_and_task_type_subgroups_and_cli(tmp_path):
    language_scores = load_subgroup_scores(LANGUAGE_EXAMPLE, "language")
    task_scores = load_subgroup_scores(TASK_TYPE_EXAMPLE, "task_type")
    per_model, language = summarize_preaggregated_subgroup(
        language_scores,
        "language",
    )
    _, task_type = summarize_preaggregated_subgroup(
        task_scores,
        "task_type",
    )

    general_english = per_model[
        per_model["model"].eq("gpt-4o")
        & per_model["language"].eq("English")
    ].iloc[0]
    assert general_english["direct_score"] == pytest.approx(47.2)
    assert general_english["cot_score"] == pytest.approx(43.1)
    assert language["language"].nunique() == 9
    assert task_type["task_type"].nunique() == 8

    output_dir = tmp_path / "subgroup"
    run_subgroup(
        [
            "--language-input",
            str(LANGUAGE_EXAMPLE),
            "--task-type-input",
            str(TASK_TYPE_EXAMPLE),
            "--output-dir",
            str(output_dir),
            "--models",
            "gpt-4o",
            "Qwen2.5-72B-Instruct",
            "Llama-3.3-70B-Instruct",
            "medgemma-27b-it",
        ]
    )
    assert (output_dir / "language_by_model.csv").is_file()
    assert (output_dir / "task_type_overall.csv").is_file()
    assert (output_dir / "subgroup_changes.png").stat().st_size > 0


def test_actual_valid_response_rate_example():
    rates = load_model_valid_response_rates(VALID_RATE_EXAMPLE)
    indexed = rates.set_index("model")["valid_response_rate"]
    assert len(rates) == 12
    assert indexed["gpt-4o"] == pytest.approx(0.987)
    assert indexed["MeLLaMA-70B-chat"] == pytest.approx(0.874)

    performance = pd.DataFrame(
        {
            "model": ["gpt-4o", "MeLLaMA-70B-chat"],
            "task": ["Task-A", "Task-A"],
            "id": ["1", "1"],
            "direct_score": [1, 1],
            "cot_score": [1, 1],
        }
    )
    attached = attach_model_valid_response_rates(performance, rates)
    selected, _ = select_analysis_cohort(
        attached,
        min_valid_response_rate=0.90,
    )
    assert selected["model"].tolist() == ["gpt-4o"]


def test_reasoning_trace_extraction_and_multilingual_count():
    assert (
        extract_reasoning_trace("Analysis: clinical evidence\nResult: A")
        == "clinical evidence"
    )
    assert extract_reasoning_trace("<think>reason here</think>answer") == "reason here"
    assert count_words_multilingual("two words 糖尿病") == 5
    tokens = tokenize_words_multilingual(
        "hello presión français Größe blåbær ação русский 糖尿病 かな カタカナ 6.5"
    )
    assert tokens == [
        "hello",
        "presión",
        "français",
        "Größe",
        "blåbær",
        "ação",
        "русский",
        "糖",
        "尿",
        "病",
        "かな",
        "カタカナ",
        "6.5",
    ]
    assert count_words_multilingual(" ".join(tokens)) == len(tokens)


def test_length_deciles_and_cli(tmp_path):
    paired = load_paired_instances(LENGTH_EXAMPLE)
    binned = assign_length_deciles(paired, num_bins=10)
    summary = aggregate_length_deciles(binned)

    assert len(paired) == 40
    assert set(binned["length_bin"]) == set(range(1, 11))
    assert (
        binned.groupby("model")["length_bin"].nunique().eq(10).all()
    )
    gpt = summary[summary["model"].eq("GPT-4o")].sort_values("length_bin")
    assert gpt.iloc[-1]["delta_score"] < gpt.iloc[0]["delta_score"]

    output_dir = tmp_path / "length"
    run_length(
        [
            "--input",
            str(LENGTH_EXAMPLE),
            "--output-dir",
            str(output_dir),
        ]
    )
    assert (output_dir / "paired_instances_with_length_bins.csv").is_file()
    assert (output_dir / "length_bin_summary.csv").is_file()
    assert (output_dir / "length_performance.png").stat().st_size > 0


def test_medical_concept_alignment_ctakes_export_and_cli(tmp_path):
    performance = load_performance(CONCEPT_PERFORMANCE)
    performance, rates = select_analysis_cohort(
        performance,
        language="English",
        min_valid_response_rate=0.90,
    )
    assert len(rates) == 2
    assert rates["valid_response_rate"].eq(1.0).all()
    annotations = load_annotations(CONCEPT_ANNOTATIONS)
    aligned = compute_concept_alignment(performance, annotations)
    summary = aggregate_alignment_bins(aligned, num_bins=5)

    model_a = aligned[aligned["model"].eq("Model-A")].set_index("id")
    assert model_a.loc["1", "alignment_overlap"] == pytest.approx(0.0)
    assert model_a.loc["2", "alignment_overlap"] == pytest.approx(0.5)
    assert model_a.loc["2", "alignment_coverage"] == pytest.approx(0.5)
    assert model_a.loc["3", "alignment_overlap"] == pytest.approx(1 / 3)
    assert model_a.loc["5", "alignment_coverage"] == pytest.approx(1.0)
    assert set(summary["alignment_metric"]) == {
        "alignment_overlap",
        "alignment_coverage",
    }

    ctakes_path = tmp_path / "ctakes_documents.csv"
    documents = export_documents(CONCEPT_PERFORMANCE, ctakes_path)
    assert len(documents) == 20
    assert set(documents["source"]) == {"input", "reasoning"}
    assert ctakes_path.is_file()

    output_dir = tmp_path / "concept"
    run_medical_concept(
        [
            "--performance",
            str(CONCEPT_PERFORMANCE),
            "--annotations",
            str(CONCEPT_ANNOTATIONS),
            "--output-dir",
            str(output_dir),
            "--bins",
            "5",
            "--language",
            "English",
            "--min-valid-response-rate",
            "0.90",
        ]
    )
    assert (output_dir / "instance_alignment.csv").is_file()
    assert (output_dir / "alignment_bin_summary.csv").is_file()
    assert (output_dir / "model_valid_response_rates.csv").is_file()
    assert (output_dir / "medical_concept_alignment.png").stat().st_size > 0


def test_lexical_patterns_and_cli(tmp_path):
    traces = pd.read_csv(LEXICAL_EXAMPLE, dtype={"id": str})
    documents = prepare_lexical_documents(traces, lemmatize=False)
    statistics = informative_log_odds(documents, min_count=1)

    first_document = documents.set_index("id").loc["1", "cleaned_trace"].split()
    assert "pneumonia" not in first_document
    assert set(documents["category"]) == {"correct", "incorrect"}
    z_scores = statistics.set_index("term")["z_score"]
    assert z_scores["treatment"] > 0
    assert z_scores["numeric"] < 0
    assert np.isfinite(statistics["z_score"]).all()

    output_dir = tmp_path / "lexical"
    run_lexical(
        [
            "--input",
            str(LEXICAL_EXAMPLE),
            "--output-dir",
            str(output_dir),
            "--min-count",
            "1",
        ]
    )
    assert (output_dir / "prepared_documents.csv").is_file()
    assert (output_dir / "term_statistics.csv").is_file()
    assert (output_dir / "lexical_patterns.png").stat().st_size > 0


def test_scattertext_dependency_is_optional(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "scattertext", None)
    documents = pd.DataFrame(
        {
            "id": ["1", "2"],
            "category": ["correct", "incorrect"],
            "cleaned_trace": ["evidence", "uncertainty"],
        }
    )
    with pytest.raises(RuntimeError, match="Scattertext is optional"):
        generate_scattertext_html(documents, tmp_path / "scattertext.html")
