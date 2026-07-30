"""Run inference or evaluation once for each prepared prompt variant."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from .prepare import load_prompt_variants


REPO_ROOT = Path(__file__).resolve().parents[2]


def _selected_variant_ids(variants_path: str | Path, selected: list[str] | None):
    available = [item["id"] for item in load_prompt_variants(variants_path)]
    if selected is None:
        return available
    missing = sorted(set(selected) - set(available))
    if missing:
        raise ValueError(f"Unknown prompt variant(s): {missing}")
    return [variant_id for variant_id in available if variant_id in set(selected)]


def _run_with_temp_yaml(config: dict, command: list[str], dry_run: bool) -> None:
    if dry_run:
        print(" ".join(command + ["--config", "<generated-config.yaml>"]))
        print(yaml.safe_dump(config, sort_keys=False).strip())
        return
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
        handle.flush()
        subprocess.run(
            command + ["--config", handle.name],
            cwd=REPO_ROOT,
            check=True,
        )


def run_inference_variants(
    base_config: str | Path,
    model_name: str,
    model_file: str | Path,
    gpus: str,
    dataset_root: str | Path,
    result_root: str | Path,
    variants_path: str | Path,
    selected: list[str] | None = None,
    dry_run: bool = False,
) -> None:
    """Invoke `inference.main` with isolated dataset/result roots per variant."""
    config = yaml.safe_load(Path(base_config).read_text(encoding="utf-8"))
    for variant_id in _selected_variant_ids(variants_path, selected):
        variant_config = dict(config)
        variant_config["dir_dataset"] = str(Path(dataset_root) / variant_id)
        variant_config["dir_result"] = str(Path(result_root) / variant_id)
        command = [
            sys.executable,
            "-m",
            "inference.main",
            "--model_name",
            model_name,
            "--model_file",
            str(model_file),
            "--gpus",
            gpus,
        ]
        print(f"Prompt variant: {variant_id}")
        _run_with_temp_yaml(variant_config, command, dry_run)


def run_evaluation_variants(
    base_config: str | Path,
    dataset_root: str | Path,
    result_root: str | Path,
    performance_root: str | Path,
    variants_path: str | Path,
    selected: list[str] | None = None,
    dry_run: bool = False,
) -> None:
    """Invoke the maintained evaluator with isolated paths per variant."""
    config = yaml.safe_load(Path(base_config).read_text(encoding="utf-8"))
    for variant_id in _selected_variant_ids(variants_path, selected):
        variant_config = dict(config)
        variant_config["dir_dataset"] = [str(Path(dataset_root) / variant_id)]
        variant_config["dir_result"] = [str(Path(result_root) / variant_id)]
        variant_config["dir_performance"] = str(
            Path(performance_root) / variant_id
        )
        command = [sys.executable, "-m", "inference.evaluation.runner"]
        print(f"Prompt variant: {variant_id}")
        _run_with_temp_yaml(variant_config, command, dry_run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--variants-file",
        default="inference/prompt/prompt_variants.json",
    )
    common.add_argument(
        "--variants",
        nargs="*",
        help="Optional subset such as prompt_1 prompt_2.",
    )
    common.add_argument(
        "--dataset-root",
        default="experiment/prompt_variants/generated",
    )
    common.add_argument(
        "--result-root",
        default="experiment/prompt_variants/result",
    )
    common.add_argument("--dry-run", action="store_true")

    inference = subparsers.add_parser("inference", parents=[common])
    inference.add_argument(
        "--base-config",
        default="experiment/prompt_variants/inference.example.yaml",
    )
    inference.add_argument("--model-name", required=True)
    inference.add_argument(
        "--model-file",
        default="inference/configs/dict_model_path.json",
    )
    inference.add_argument("--gpus", default="0")

    evaluation = subparsers.add_parser("evaluate", parents=[common])
    evaluation.add_argument(
        "--base-config",
        default="experiment/prompt_variants/evaluation.example.yaml",
    )
    evaluation.add_argument(
        "--performance-root",
        default="experiment/prompt_variants/performance",
    )
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "inference":
        run_inference_variants(
            base_config=args.base_config,
            model_name=args.model_name,
            model_file=args.model_file,
            gpus=args.gpus,
            dataset_root=args.dataset_root,
            result_root=args.result_root,
            variants_path=args.variants_file,
            selected=args.variants,
            dry_run=args.dry_run,
        )
    else:
        run_evaluation_variants(
            base_config=args.base_config,
            dataset_root=args.dataset_root,
            result_root=args.result_root,
            performance_root=args.performance_root,
            variants_path=args.variants_file,
            selected=args.variants,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
