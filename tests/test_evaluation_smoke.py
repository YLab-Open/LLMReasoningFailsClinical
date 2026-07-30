import json

from inference.evaluation.runner import EvaluationConfig, evaluate_all


def test_classification_evaluation_end_to_end(tmp_path):
    task_name = "BrainMRI-AIS"
    model_name = "mock-model"
    dataset_root = tmp_path / "dataset_raw"
    result_root = tmp_path / "result"
    performance_root = tmp_path / "performance"
    dataset_root.mkdir()

    records = [
        {
            "id": "sample-yes",
            "split": "test",
            "language": "en",
            "type": "classification",
            "instruction": "Determine whether acute ischemic stroke is present.",
            "input": "Example positive report.",
            "output": "AIS: yes",
        },
        {
            "id": "sample-no",
            "split": "test",
            "language": "en",
            "type": "classification",
            "instruction": "Determine whether acute ischemic stroke is present.",
            "input": "Example negative report.",
            "output": "AIS: no",
        },
    ]
    (dataset_root / f"{task_name}.SFT.json").write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    result_records = [
        {**records[0], "pred": "AIS: yes"},
        {**records[1], "pred": "AIS: no"},
    ]
    result_path = (
        result_root
        / task_name
        / model_name
        / f"{task_name}-direct-greedy-42.result.json"
    )
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps(result_records), encoding="utf-8")

    config = EvaluationConfig(
        dir_dataset=[str(dataset_root)],
        dir_result=[str(result_root)],
        dir_performance=str(performance_root),
        prompt_modes=["direct"],
        model_names=[model_name],
        task_types=["clf"],
        tasks=[task_name],
        bootstrap=0,
        seed=42,
        print_summary=False,
    )

    evaluate_all(config)

    performance_path = performance_root / f"{task_name}.direct.performance.json"
    assert performance_path.exists()
    performance = json.loads(performance_path.read_text(encoding="utf-8"))
    assert performance[model_name]["accuracy"] == {
        "mean": 100.0,
        "std": 0,
        "ci": [100.0, 100.0],
    }
    assert performance[model_name]["num_failed"]["mean"] == 0


def test_extraction_evaluation_end_to_end(tmp_path):
    task_name = "ADE-Drug dosage"
    model_name = "mock-model"
    dataset_root = tmp_path / "dataset_raw"
    result_root = tmp_path / "result"
    performance_root = tmp_path / "performance"
    dataset_root.mkdir()

    records = [
        {
            "id": "sample-1",
            "split": "test",
            "language": "en",
            "type": "extraction",
            "instruction": "Extract each drug and dosage.",
            "input": "The patient received aspirin 81 mg.",
            "output": "Drug: aspirin, Dosage: 81 mg;",
        }
    ]
    (dataset_root / f"{task_name}.SFT.json").write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    result_records = [{**records[0], "pred": records[0]["output"]}]
    result_path = (
        result_root
        / task_name
        / model_name
        / f"{task_name}-direct-greedy-42.result.json"
    )
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps(result_records), encoding="utf-8")

    config = EvaluationConfig(
        dir_dataset=[str(dataset_root)],
        dir_result=[str(result_root)],
        dir_performance=str(performance_root),
        prompt_modes=["direct"],
        model_names=[model_name],
        task_types=["ext"],
        tasks=[task_name],
        bootstrap=0,
        seed=42,
        print_summary=False,
    )

    evaluate_all(config)

    performance_path = performance_root / f"{task_name}.direct.performance.json"
    performance = json.loads(performance_path.read_text(encoding="utf-8"))
    assert performance[model_name]["f1_subject"]["mean"] == 100.0
    assert performance[model_name]["f1_event"]["mean"] == 100.0
