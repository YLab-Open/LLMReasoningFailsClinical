"""Audit a model-task-experiment result matrix before evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from inference.util.runtime import load_yaml_config, parse_path_list

from .run_models import load_model_names


@dataclass(frozen=True)
class ResultAudit:
    model: str
    task: str
    prompt_mode: str
    decoding_strategy: str
    seed: int
    path: Path
    status: str
    rows: int | None
    message: str = ""


def _validate_result_file(path: Path, expected_sample_size: int) -> tuple[str, int | None, str]:
    if not path.is_file():
        return "missing", None, "file does not exist"
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return "invalid", None, str(exc)
    if not isinstance(records, list) or not records:
        return "invalid", 0, "result must be a non-empty JSON list"
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "pred" not in record:
            return "invalid", len(records), f"row {index} has no pred field"
        pred = record["pred"]
        if expected_sample_size > 1 and (
            not isinstance(pred, list) or len(pred) != expected_sample_size
        ):
            return (
                "invalid",
                len(records),
                f"row {index} does not contain {expected_sample_size} samples",
            )
    return "ok", len(records), ""


def audit_result_matrix(
    config_path: str | Path,
    models: list[str],
    result_root: str | Path | None = None,
) -> list[ResultAudit]:
    """Return one audit record per expected model/task/experiment result."""
    config = load_yaml_config(str(config_path))
    tasks = config.get("tasks")
    experiments = config.get("experiments")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Inference config must define a non-empty tasks list.")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("Inference config must define a non-empty experiments list.")

    if result_root is None:
        roots = parse_path_list(config.get("dir_result"), "dir_result")
        result_root = roots[0]
    result_root = Path(result_root)
    sample_size = int(config.get("sample_size", 1))

    audits = []
    for model in models:
        for task in tasks:
            for experiment in experiments:
                if not isinstance(experiment, list) or len(experiment) != 3:
                    raise ValueError(
                        "Each experiment must be [prompt_mode, decoding_strategy, seed]."
                    )
                prompt_mode, decoding_strategy, seed = experiment
                expected_sample_size = (
                    sample_size if str(decoding_strategy).lower() == "sampling" else 1
                )
                path = (
                    result_root
                    / str(task)
                    / model
                    / (
                        f"{task}-{prompt_mode}-{decoding_strategy}-{seed}"
                        ".result.json"
                    )
                )
                status, rows, message = _validate_result_file(
                    path,
                    expected_sample_size,
                )
                audits.append(
                    ResultAudit(
                        model=model,
                        task=str(task),
                        prompt_mode=str(prompt_mode),
                        decoding_strategy=str(decoding_strategy),
                        seed=int(seed),
                        path=path,
                        status=status,
                        rows=rows,
                        message=message,
                    )
                )
    return audits


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-file",
        default="experiment/overall_performance/models.example.txt",
    )
    parser.add_argument(
        "--config",
        default="experiment/overall_performance/inference.example.yaml",
    )
    parser.add_argument("--result-root")
    args = parser.parse_args(argv)

    audits = audit_result_matrix(
        config_path=args.config,
        models=load_model_names(args.models_file),
        result_root=args.result_root,
    )
    for audit in audits:
        print(
            f"{audit.status:7} {audit.model} | {audit.task} | "
            f"{audit.prompt_mode}/{audit.decoding_strategy}/{audit.seed} | "
            f"{audit.path}"
        )
        if audit.message:
            print(f"         {audit.message}")
    failures = [audit for audit in audits if audit.status != "ok"]
    print(f"Checked {len(audits)} expected files; {len(failures)} incomplete.")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
