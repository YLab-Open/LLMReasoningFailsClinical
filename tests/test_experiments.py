import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from inference.dataset.config import get_template_cot, get_template_direct
from inference.dataset.config import list_str_templates_direct_legacy
from inference.dataset.dataset import GeneralTask
from inference.dataset.task import get_cls_for_clf
from inference.evaluation.runner import EvaluationConfig, evaluate_all
from inference.evaluation.task_registry import select_task_groups
from experiment.cot_few_shot.prepare_examples import (
    finalize_cot_examples,
    prepare_few_shot_assets,
)
from experiment.cot_self_consistency.aggregate import (
    aggregate_result_file,
    select_majority_response,
)
from experiment.cot_self_consistency.analyze import build_decoding_comparison
from experiment.overall_performance.audit_results import audit_result_matrix
from experiment.overall_performance.run_models import (
    build_model_command,
    load_model_names,
)
from experiment.prompt_variants.prepare import (
    COT_RESPONSE_SCAFFOLD,
    load_prompt_variants,
    prepare_variant_datasets,
)
from experiment.prompt_variants.analyze import build_variant_score_tables


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = ROOT / "inference/dataset_example"


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_public_example_dataset_contract_and_registered_tasks():
    expected = {
        "Example-Classification": "classification",
        "Example-Extraction": "extraction",
        "Example-Generation": "generation",
    }
    for task_name, task_type in expected.items():
        records = _read_json(EXAMPLE_DIR / f"{task_name}.SFT.json")
        assert len(records) == 8
        assert [record["split"] for record in records].count("train") == 5
        assert [record["split"] for record in records].count("dev") == 1
        assert [record["split"] for record in records].count("test") == 2
        assert {record["type"] for record in records} == {task_type}
        assert len({record["id"] for record in records}) == len(records)
        for record in records:
            assert {
                "id",
                "split",
                "language",
                "type",
                "instruction",
                "input",
                "output",
            } <= set(record)

    args = SimpleNamespace(dir_dataset=[str(EXAMPLE_DIR)])
    task = GeneralTask(args, "Example-Classification")
    task.setup(tokenizer=None, prompt_mode="cot")
    assert len(task.dataset_test) == 2
    assert all("Analysis:" in row["instruction"] for row in task.dataset_test)

    default_groups = select_task_groups(["clf", "ext", "gen"])
    assert all(
        not task_name.startswith("Example-")
        for group in default_groups.values()
        for task_name in group["registry"]
    )
    explicit_groups = select_task_groups(
        ["clf"],
        tasks=["Example-Classification"],
    )
    assert list(explicit_groups["clf"]["registry"]) == ["Example-Classification"]


def test_prompt_json_and_runtime_templates_are_exactly_aligned():
    variants = load_prompt_variants(
        ROOT / "inference" / "prompt" / "prompt_variants.json"
    )
    assert get_template_direct() == [item["direct_answer"] for item in variants]
    assert get_template_cot() == [
        item["explicit_reasoning"] + COT_RESPONSE_SCAFFOLD for item in variants
    ]


def test_prompt_variant_preparation_writes_five_matched_copies(tmp_path):
    output_dir = tmp_path / "variants"
    written = prepare_variant_datasets(
        source_dir=EXAMPLE_DIR,
        output_dir=output_dir,
        variants_path=ROOT / "inference" / "prompt" / "prompt_variants.json",
        tasks=["Example-Classification"],
    )
    assert len(written) == 5
    variants = load_prompt_variants(
        ROOT / "inference" / "prompt" / "prompt_variants.json"
    )
    for variant in variants:
        records = _read_json(
            output_dir / variant["id"] / "Example-Classification.SFT.json"
        )
        assert {record["prompt_variant"] for record in records} == {variant["id"]}
        assert all(
            variant["direct_answer"] in record["instruction"] for record in records
        )

    task = GeneralTask(
        SimpleNamespace(dir_dataset=[str(output_dir / "prompt_2")]),
        "Example-Classification",
    )
    task.setup(tokenizer=None, prompt_mode="cot")
    assert variants[1]["explicit_reasoning"] in task.dataset_test[0]["instruction"]

    legacy_instruction = (
        "Do the task. "
        + list_str_templates_direct_legacy[0]
        + "\nAnswer: <label>"
    )
    from experiment.prompt_variants.prepare import replace_response_instruction

    normalized = replace_response_instruction(
        legacy_instruction,
        variants[1]["direct_answer"],
        variants,
    )
    assert variants[1]["direct_answer"] in normalized


def test_few_shot_selection_and_teacher_trace_finalization(tmp_path):
    generated = tmp_path / "generated"
    teacher_dataset = tmp_path / "teacher_dataset"
    prepared = prepare_few_shot_assets(
        source_dir=EXAMPLE_DIR,
        output_dir=generated,
        teacher_dataset_dir=teacher_dataset,
        tasks=["Example-Classification"],
        n_examples=5,
        seed=42,
    )
    assert prepared == ["Example-Classification"]
    direct_examples = _read_json(
        generated / "example" / "Example-Classification.example.json"
    )
    assert len(direct_examples) == 5
    assert all(item["split"] != "test" for item in direct_examples)
    teacher_records = _read_json(
        teacher_dataset / "Example-Classification.SFT.json"
    )
    assert all(item["split"] == "test" for item in teacher_records)

    teacher_root = tmp_path / "teacher_result"
    result_path = (
        teacher_root
        / "Example-Classification"
        / "teacher-model"
        / "Example-Classification-cot-greedy-42.result.json"
    )
    _write_json(
        result_path,
        [
            {
                **item,
                "pred": (
                    "Analysis:\nThe statement explicitly determines the label.\n"
                    "Result:\nAnswer: no"
                ),
            }
            for item in direct_examples
        ],
    )
    written = finalize_cot_examples(
        dataset_dir=generated,
        teacher_result_root=teacher_root,
        model_name="teacher-model",
    )
    assert len(written) == 1
    cot_examples = _read_json(written[0])
    for direct, cot in zip(direct_examples, cot_examples):
        assert "The statement explicitly determines the label." in cot["output"]
        assert cot["output"].endswith(direct["output"])
        assert cot["rationale_source"] == "teacher_model"

    task = GeneralTask(
        SimpleNamespace(dir_dataset=[str(generated)]),
        "Example-Classification",
    )
    task.setup(tokenizer=None, prompt_mode="direct-5-shot")
    assert len(task.examples) == 5
    assert all("Analysis:" not in example["output"] for example in task.examples)
    task.setup(tokenizer=None, prompt_mode="cot-5-shot")
    assert len(task.examples) == 5
    assert all("Analysis:" in example["output"] for example in task.examples)


def test_self_consistency_votes_on_parsed_labels_and_preserves_samples(tmp_path):
    task_cls = get_cls_for_clf()["Example-Classification"]
    task = task_cls(
        SimpleNamespace(
            dir_dataset=[str(EXAMPLE_DIR)],
            dir_result=[],
            seed=42,
            sample_eval_index=0,
        ),
        "Example-Classification",
    )
    record = _read_json(EXAMPLE_DIR / "Example-Classification.SFT.json")[-2]
    samples = [
        "Answer: no",
        "Answer: yes",
        "unparseable",
        "Answer: yes",
        "Answer: yes",
    ]
    selected, metadata = select_majority_response(
        task,
        record,
        samples,
        prompt_mode="direct",
    )
    assert selected == "Answer: yes"
    assert metadata["majority_vote_count"] == 3
    assert metadata["valid_vote_count"] == 4
    assert metadata["selected_sample_index"] == 1

    input_path = tmp_path / "sampled.json"
    output_path = tmp_path / "majority.json"
    _write_json(input_path, [{**record, "pred": samples}])
    aggregate_result_file(input_path, output_path, task, "direct")
    aggregated = _read_json(output_path)[0]
    assert aggregated["pred"] == "Answer: yes"
    assert aggregated["pred_samples"] == samples
    assert aggregated["self_consistency"]["sample_size"] == 5


def test_public_example_results_complete_evaluation_pipeline(tmp_path):
    result_root = tmp_path / "result"
    model = "example-model"
    for task_name in ("Example-Classification", "Example-Extraction"):
        test_records = [
            record
            for record in _read_json(EXAMPLE_DIR / f"{task_name}.SFT.json")
            if record["split"] == "test"
        ]
        direct = [{**record, "pred": record["output"]} for record in test_records]
        cot = [
            {
                **record,
                "pred": f"Analysis:\nSynthetic check.\nResult:\n{record['output']}",
            }
            for record in test_records
        ]
        model_dir = result_root / task_name / model
        _write_json(
            model_dir / f"{task_name}-direct-greedy-42.result.json",
            direct,
        )
        _write_json(
            model_dir / f"{task_name}-cot-greedy-42.result.json",
            cot,
        )

    performance_root = tmp_path / "performance"
    config = EvaluationConfig(
        dir_dataset=[str(EXAMPLE_DIR)],
        dir_result=[str(result_root)],
        dir_performance=str(performance_root),
        prompt_modes=["direct", "cot"],
        model_names=[model],
        models_to_print=[model],
        task_types=["clf", "ext"],
        tasks=["Example-Classification", "Example-Extraction"],
        bootstrap=0,
        seed=42,
        sample_eval_index=0,
        print_summary=False,
    )
    evaluate_all(config)
    for task_name in ("Example-Classification", "Example-Extraction"):
        for prompt_mode in ("direct", "cot"):
            data = _read_json(
                performance_root
                / f"{task_name}.{prompt_mode}.performance.json"
            )
            assert model in data


def test_overall_runner_manifest_command_and_result_audit(tmp_path):
    models_path = tmp_path / "models.txt"
    models_path.write_text("# comment\nmodel-a\nmodel-b # note\n", encoding="utf-8")
    assert load_model_names(models_path) == ["model-a", "model-b"]
    command = build_model_command("model-a", "config.yaml", "models.json", "0,1")
    assert command[1:5] == ["-m", "inference.main", "--model_name", "model-a"]
    assert command[-2:] == ["--config", "config.yaml"]

    config = {
        "dir_result": str(tmp_path / "result"),
        "tasks": ["Example-Classification"],
        "experiments": [["direct", "greedy", 42], ["cot", "greedy", 42]],
    }
    config_path = tmp_path / "inference.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    for prompt_mode in ("direct", "cot"):
        path = (
            tmp_path
            / "result"
            / "Example-Classification"
            / "model-a"
            / (
                "Example-Classification-"
                f"{prompt_mode}-greedy-42.result.json"
            )
        )
        _write_json(path, [{"id": "one", "pred": "Answer: yes"}])

    audits = audit_result_matrix(config_path, ["model-a"])
    assert len(audits) == 2
    assert {audit.status for audit in audits} == {"ok"}
    audits[0].path.unlink()
    assert {audit.status for audit in audit_result_matrix(config_path, ["model-a"])} == {
        "ok",
        "missing",
    }


def _write_paired_performance(directory, direct_score, cot_score):
    direct = {"model-a": {"accuracy": {"mean": direct_score}}}
    cot = {"model-a": {"accuracy": {"mean": cot_score}}}
    _write_json(
        Path(directory) / "Example-Classification.direct.performance.json",
        direct,
    )
    _write_json(
        Path(directory) / "Example-Classification.cot.performance.json",
        cot,
    )


def test_experiment_analysis_tables_cover_variants_and_decoding(tmp_path):
    variants = load_prompt_variants(
        ROOT / "inference" / "prompt" / "prompt_variants.json"
    )
    variant_root = tmp_path / "variant_performance"
    for index, variant in enumerate(variants):
        _write_paired_performance(
            variant_root / variant["id"],
            direct_score=80 + index,
            cot_score=75 + index,
        )
    task_scores, model_summary = build_variant_score_tables(
        variant_root,
        ROOT / "inference" / "prompt" / "prompt_variants.json",
    )
    assert len(task_scores) == 5
    assert len(model_summary) == 5
    assert set(model_summary["delta_score"]) == {-5}

    single_dir = tmp_path / "single"
    majority_dir = tmp_path / "majority"
    _write_paired_performance(single_dir, direct_score=80, cot_score=75)
    _write_paired_performance(majority_dir, direct_score=85, cot_score=83)
    task_scores, model_summary = build_decoding_comparison(
        single_dir,
        majority_dir,
    )
    assert set(task_scores["decoding_setting"]) == {
        "single_sample",
        "self_consistency",
    }
    assert set(model_summary["delta_score"]) == {-5, -2}
