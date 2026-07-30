"""Select demonstrations and build ER examples from teacher-model traces."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


def _read_task(path: Path) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Task file must contain a non-empty JSON list: {path}")
    return records


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def select_demonstrations(
    records: list[dict],
    n_examples: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Select reproducible, non-test demonstrations with non-empty references."""
    if n_examples < 1:
        raise ValueError("n_examples must be >= 1.")
    candidates = [
        record
        for record in records
        if record.get("split") != "test" and str(record.get("output", "")).strip()
    ]
    if len(candidates) < n_examples:
        raise ValueError(
            f"Need {n_examples} non-test examples, found {len(candidates)}."
        )
    selected = random.Random(seed).sample(candidates, n_examples)
    return [record.copy() for record in selected]


def prepare_few_shot_assets(
    source_dir: str | Path,
    output_dir: str | Path,
    teacher_dataset_dir: str | Path,
    tasks: list[str] | None = None,
    n_examples: int = 5,
    seed: int = 42,
    overwrite: bool = False,
) -> list[str]:
    """
    Copy task files, write Direct examples, and create teacher-generation data.

    Teacher records are marked as test records so a small `mode: test` inference
    run generates exactly the selected demonstration traces.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    teacher_dataset_dir = Path(teacher_dataset_dir)
    if not source_dir.is_dir():
        raise ValueError(f"Dataset directory does not exist: {source_dir}")

    if tasks:
        task_paths = [source_dir / f"{task}.SFT.json" for task in tasks]
    else:
        task_paths = sorted(source_dir.glob("*.SFT.json"))
    missing = [str(path) for path in task_paths if not path.is_file()]
    if missing:
        raise ValueError(f"Task files do not exist: {missing}")
    if not task_paths:
        raise ValueError(f"No *.SFT.json files found in {source_dir}.")

    prepared = []
    for task_path in task_paths:
        task_name = task_path.name[: -len(".SFT.json")]
        records = _read_task(task_path)
        selected = select_demonstrations(records, n_examples, seed)
        destinations = [
            output_dir / task_path.name,
            output_dir / "example" / f"{task_name}.example.json",
            teacher_dataset_dir / task_path.name,
        ]
        existing = [str(path) for path in destinations if path.exists()]
        if existing and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {existing}; pass --overwrite."
            )

        _write_json(output_dir / task_path.name, records)
        _write_json(
            output_dir / "example" / f"{task_name}.example.json",
            selected,
        )
        teacher_records = [
            {
                **record,
                "split": "test",
                "source_split": record.get("split"),
            }
            for record in selected
        ]
        _write_json(teacher_dataset_dir / task_path.name, teacher_records)
        prepared.append(task_name)
    return prepared


def extract_reasoning_trace(response: str) -> str:
    """Extract text before the final `Result:` marker from a teacher response."""
    response = str(response).strip()
    matches = list(re.finditer(r"(?i)\bresult\s*:", response))
    if not matches:
        raise ValueError("Teacher response does not contain a Result: marker.")
    reasoning = response[: matches[-1].start()].strip()
    reasoning = re.sub(r"(?i)^analysis\s*:\s*", "", reasoning, count=1).strip()
    if not reasoning:
        raise ValueError("Teacher response has an empty reasoning trace.")
    return reasoning


def build_cot_demonstrations(
    direct_examples: list[dict],
    teacher_results: list[dict],
) -> list[dict]:
    """Combine teacher reasoning with the gold final answer for each example."""
    result_by_id = {}
    for result in teacher_results:
        sample_id = str(result.get("id", ""))
        if not sample_id or sample_id in result_by_id:
            raise ValueError("Teacher result IDs must be present and unique.")
        result_by_id[sample_id] = result

    demonstrations = []
    for example in direct_examples:
        sample_id = str(example.get("id", ""))
        if sample_id not in result_by_id:
            raise ValueError(f"Missing teacher result for demonstration {sample_id}.")
        pred = result_by_id[sample_id].get("pred", "")
        if isinstance(pred, list):
            if not pred:
                raise ValueError(f"Empty teacher samples for {sample_id}.")
            pred = pred[0]
        reasoning = extract_reasoning_trace(str(pred))
        demonstration = example.copy()
        demonstration["output"] = (
            f"Analysis:\n{reasoning}\nResult:\n{example['output']}"
        )
        demonstration["rationale_source"] = "teacher_model"
        demonstrations.append(demonstration)
    return demonstrations


def _find_teacher_result(
    result_root: Path,
    task_name: str,
    model_name: str,
) -> Path:
    model_dir = result_root / task_name / model_name
    candidates = sorted(model_dir.glob(f"{task_name}-cot-*.result.json"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one CoT teacher result for {task_name} under {model_dir}, "
            f"found {len(candidates)}."
        )
    return candidates[0]


def finalize_cot_examples(
    dataset_dir: str | Path,
    teacher_result_root: str | Path,
    model_name: str,
    tasks: list[str] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Create `example_cot/*.example.json` from teacher inference results."""
    dataset_dir = Path(dataset_dir)
    teacher_result_root = Path(teacher_result_root)
    direct_paths = sorted((dataset_dir / "example").glob("*.example.json"))
    if tasks:
        direct_paths = [
            dataset_dir / "example" / f"{task}.example.json" for task in tasks
        ]
    missing = [str(path) for path in direct_paths if not path.is_file()]
    if missing:
        raise ValueError(f"Direct example files do not exist: {missing}")
    if not direct_paths:
        raise ValueError(f"No Direct examples found under {dataset_dir / 'example'}.")

    written = []
    for direct_path in direct_paths:
        task_name = direct_path.name[: -len(".example.json")]
        destination = dataset_dir / "example_cot" / direct_path.name
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {destination}; pass --overwrite."
            )
        result_path = _find_teacher_result(
            teacher_result_root,
            task_name,
            model_name,
        )
        cot_examples = build_cot_demonstrations(
            json.loads(direct_path.read_text(encoding="utf-8")),
            json.loads(result_path.read_text(encoding="utf-8")),
        )
        _write_json(destination, cot_examples)
        written.append(destination)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    select = subparsers.add_parser("select")
    select.add_argument("--source-dir", required=True)
    select.add_argument(
        "--output-dir",
        default="experiment/cot_few_shot/generated",
    )
    select.add_argument(
        "--teacher-dataset-dir",
        default="experiment/cot_few_shot/teacher_dataset",
    )
    select.add_argument("--tasks", nargs="*")
    select.add_argument("--n-examples", type=int, default=5)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--overwrite", action="store_true")

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument(
        "--dataset-dir",
        default="experiment/cot_few_shot/generated",
    )
    finalize.add_argument(
        "--teacher-result-root",
        default="experiment/cot_few_shot/teacher_result",
    )
    finalize.add_argument("--model-name", required=True)
    finalize.add_argument("--tasks", nargs="*")
    finalize.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "select":
        prepared = prepare_few_shot_assets(
            source_dir=args.source_dir,
            output_dir=args.output_dir,
            teacher_dataset_dir=args.teacher_dataset_dir,
            tasks=args.tasks,
            n_examples=args.n_examples,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        print(f"Prepared {len(prepared)} tasks: {', '.join(prepared)}")
    else:
        written = finalize_cot_examples(
            dataset_dir=args.dataset_dir,
            teacher_result_root=args.teacher_result_root,
            model_name=args.model_name,
            tasks=args.tasks,
            overwrite=args.overwrite,
        )
        print(f"Wrote {len(written)} CoT example files.")


if __name__ == "__main__":
    main()
