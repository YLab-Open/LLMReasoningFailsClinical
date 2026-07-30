"""Run the maintained inference entry point sequentially for a model list."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def load_model_names(path: str | Path) -> list[str]:
    """Read one model name per line, ignoring blanks and comments."""
    models = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        value = line.split("#", 1)[0].strip()
        if value:
            models.append(value)
    if not models:
        raise ValueError(f"No model names found in {path}.")
    if len(models) != len(set(models)):
        raise ValueError(f"Duplicate model names found in {path}.")
    return models


def build_model_command(
    model_name: str,
    config: str | Path,
    model_file: str | Path,
    gpus: str,
) -> list[str]:
    """Build one isolated model-process command."""
    return [
        sys.executable,
        "-m",
        "inference.main",
        "--model_name",
        model_name,
        "--model_file",
        str(model_file),
        "--gpus",
        gpus,
        "--config",
        str(config),
    ]


def run_models(
    models: list[str],
    config: str | Path,
    model_file: str | Path,
    gpus: str,
    dry_run: bool = False,
    continue_on_error: bool = False,
) -> list[str]:
    """Run each model in a fresh process and return failed model names."""
    failed = []
    for index, model_name in enumerate(models, start=1):
        command = build_model_command(model_name, config, model_file, gpus)
        print(f"[{index}/{len(models)}] {model_name}")
        if dry_run:
            print(" ".join(command))
            continue
        completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
        if completed.returncode:
            failed.append(model_name)
            if not continue_on_error:
                raise subprocess.CalledProcessError(completed.returncode, command)
    return failed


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
    parser.add_argument(
        "--model-file",
        default="inference/configs/dict_model_path.json",
    )
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args(argv)

    models = load_model_names(args.models_file)
    failed = run_models(
        models=models,
        config=args.config,
        model_file=args.model_file,
        gpus=args.gpus,
        dry_run=args.dry_run,
        continue_on_error=args.continue_on_error,
    )
    if failed:
        raise SystemExit(f"Failed models: {', '.join(failed)}")


if __name__ == "__main__":
    main()
