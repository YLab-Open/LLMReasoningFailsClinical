"""Aggregate multi-sample classification outputs by majority vote."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from inference.dataset.task import get_cls_for_clf


def _label_key(label) -> str:
    """Create a stable, hashable representation of a parsed label."""
    return json.dumps(label, sort_keys=True, ensure_ascii=False)


def _is_invalid_label(label) -> bool:
    if label == -1:
        return True
    if isinstance(label, list):
        return not label or any(_is_invalid_label(item) for item in label)
    return False


def select_majority_response(
    task,
    record: dict,
    samples: list[str],
    prompt_mode: str,
) -> tuple[str, dict]:
    """
    Select the first response carrying the majority parsed final label.

    Invalid labels do not vote. Ties are resolved by earliest sample order so
    aggregation is deterministic. If every sample is invalid, the first sample
    is retained and the downstream evaluator records an invalid response.
    """
    if not isinstance(samples, list) or not samples:
        raise ValueError("Self-consistency requires a non-empty prediction list.")

    parsed = []
    for sample in samples:
        sample_record = record.copy()
        sample_record["pred"] = str(sample)
        label = task.get_pred([sample_record], prompt_mode=prompt_mode)[0]
        parsed.append(label)

    valid_keys = [
        _label_key(label) for label in parsed if not _is_invalid_label(label)
    ]
    if not valid_keys:
        selected_index = 0
        winning_key = None
        vote_count = 0
    else:
        counts = Counter(valid_keys)
        max_votes = max(counts.values())
        winning_key = next(
            key for key in valid_keys if counts[key] == max_votes
        )
        selected_index = next(
            index
            for index, label in enumerate(parsed)
            if _label_key(label) == winning_key
        )
        vote_count = counts[winning_key]

    metadata = {
        "sample_size": len(samples),
        "valid_vote_count": len(valid_keys),
        "majority_vote_count": vote_count,
        "selected_sample_index": selected_index,
        "parsed_labels": parsed,
    }
    return str(samples[selected_index]), metadata


def aggregate_result_file(
    input_path: str | Path,
    output_path: str | Path,
    task,
    prompt_mode: str,
) -> Path:
    """Aggregate every row in one multi-sample result JSON."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    records = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Result file must contain a non-empty list: {input_path}")

    aggregated = []
    for record in records:
        samples = record.get("pred")
        selected, metadata = select_majority_response(
            task,
            record,
            samples,
            prompt_mode,
        )
        item = record.copy()
        item["pred_samples"] = samples
        item["pred"] = selected
        item["self_consistency"] = metadata
        aggregated.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(aggregated, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def aggregate_result_tree(
    input_root: str | Path,
    output_root: str | Path,
    dataset_dir: str | Path,
    tasks: list[str] | None = None,
    models: list[str] | None = None,
    seed: int = 42,
) -> list[Path]:
    """Aggregate all selected classification result files in a result tree."""
    input_root = Path(input_root)
    output_root = Path(output_root)
    registry = get_cls_for_clf()
    task_names = tasks or sorted(registry)
    unknown = sorted(set(task_names) - set(registry))
    if unknown:
        raise ValueError(f"Self-consistency tasks are not registered as clf: {unknown}")

    written = []
    for task_name in task_names:
        task_dir = input_root / task_name
        if not task_dir.is_dir():
            if tasks:
                raise ValueError(f"Result task directory does not exist: {task_dir}")
            continue
        task = registry[task_name](
            args=SimpleNamespace(
                dir_dataset=[str(dataset_dir)],
                dir_result=[str(input_root)],
                seed=seed,
                sample_eval_index=0,
            ),
            task=task_name,
        )
        model_names = models or sorted(
            path.name for path in task_dir.iterdir() if path.is_dir()
        )
        for model_name in model_names:
            model_dir = task_dir / model_name
            if not model_dir.is_dir():
                raise ValueError(f"Model result directory does not exist: {model_dir}")
            candidates = sorted(model_dir.glob(f"{task_name}-*-sampling-*.result.json"))
            if not candidates:
                raise ValueError(f"No sampled result files found under {model_dir}.")
            for input_path in candidates:
                remainder = input_path.name[len(task_name) + 1 :]
                prompt_mode = remainder.split("-sampling-", 1)[0]
                if prompt_mode not in {"direct", "cot"}:
                    raise ValueError(
                        f"Expected direct/cot sampled result, found {input_path.name}."
                    )
                output_path = (
                    output_root / task_name / model_name / input_path.name
                )
                written.append(
                    aggregate_result_file(
                        input_path,
                        output_path,
                        task,
                        prompt_mode,
                    )
                )
    if not written:
        raise ValueError(f"No sampled result files found under {input_root}.")
    return written


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        default="experiment/cot_self_consistency/result_samples",
    )
    parser.add_argument(
        "--output-root",
        default="experiment/cot_self_consistency/result_majority",
    )
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    written = aggregate_result_tree(
        input_root=args.input_root,
        output_root=args.output_root,
        dataset_dir=args.dataset_dir,
        tasks=args.tasks,
        models=args.models,
        seed=args.seed,
    )
    print(f"Wrote {len(written)} majority-voted result files.")


if __name__ == "__main__":
    main()
