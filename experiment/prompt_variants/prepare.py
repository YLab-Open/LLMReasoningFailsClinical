"""Create matched task-data copies for every documented prompt variant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from inference.dataset.config import (
    list_str_templates_cot_legacy,
    list_str_templates_direct_legacy,
)


COT_RESPONSE_SCAFFOLD = "\nAnalysis:\n...\nResult:"


def load_prompt_variants(path: str | Path = "inference/prompt/prompt_variants.json") -> list[dict]:
    """Load and validate the paired prompt definitions."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    variants = data.get("prompt_variants")
    if not isinstance(variants, list) or not variants:
        raise ValueError(f"No prompt_variants list found in {path}.")

    required = {"id", "direct_answer", "explicit_reasoning"}
    seen_ids = set()
    for variant in variants:
        missing = required - set(variant)
        if missing:
            raise ValueError(
                f"Prompt variant in {path} is missing fields: {sorted(missing)}"
            )
        if variant["id"] in seen_ids:
            raise ValueError(f"Duplicate prompt variant id: {variant['id']}")
        seen_ids.add(variant["id"])
    return variants


def replace_response_instruction(
    instruction: str,
    target_direct_instruction: str,
    variants: list[dict],
) -> str:
    """
    Normalize one Direct/ER instruction to a selected Direct variant.

    The runtime subsequently receives the normalized task file and applies
    `direct` or `cot`, which keeps all non-response task wording identical.
    """
    matches = []
    for variant in variants:
        direct = variant["direct_answer"]
        explicit = variant["explicit_reasoning"]
        explicit_with_scaffold = explicit + COT_RESPONSE_SCAFFOLD
        if direct in instruction:
            matches.append(direct)
        if explicit_with_scaffold in instruction:
            matches.append(explicit_with_scaffold)
        elif explicit in instruction:
            matches.append(explicit)
    for legacy in list_str_templates_direct_legacy + list_str_templates_cot_legacy:
        if legacy in instruction:
            matches.append(legacy)

    unique_matches = list(dict.fromkeys(matches))
    if len(unique_matches) != 1:
        raise ValueError(
            "Expected exactly one known response instruction, found "
            f"{len(unique_matches)}."
        )
    return instruction.replace(unique_matches[0], target_direct_instruction, 1)


def transform_records(
    records: list[dict],
    target_variant: dict,
    variants: list[dict],
) -> list[dict]:
    """Return a copy of task records using one selected Direct formulation."""
    transformed = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "instruction" not in record:
            raise ValueError(f"Record {index} is not a task record with instruction.")
        item = record.copy()
        try:
            item["instruction"] = replace_response_instruction(
                str(item["instruction"]),
                target_variant["direct_answer"],
                variants,
            )
        except ValueError as exc:
            sample_id = item.get("id", index)
            raise ValueError(f"Cannot transform sample {sample_id}: {exc}") from exc
        item["prompt_variant"] = target_variant["id"]
        transformed.append(item)
    return transformed


def prepare_variant_datasets(
    source_dir: str | Path,
    output_dir: str | Path,
    variants_path: str | Path = "inference/prompt/prompt_variants.json",
    tasks: list[str] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Write `<output>/<variant>/<task>.SFT.json` for paired inference."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    variants = load_prompt_variants(variants_path)

    if not source_dir.is_dir():
        raise ValueError(f"Dataset directory does not exist: {source_dir}")
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("source_dir and output_dir must be different.")

    if tasks:
        paths = [source_dir / f"{task}.SFT.json" for task in tasks]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise ValueError(f"Task files do not exist: {missing}")
    else:
        paths = sorted(source_dir.glob("*.SFT.json"))
    if not paths:
        raise ValueError(f"No *.SFT.json files found in {source_dir}.")

    written = []
    for variant in variants:
        variant_dir = output_dir / variant["id"]
        for source_path in paths:
            destination = variant_dir / source_path.name
            if destination.exists() and not overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite {destination}; pass --overwrite."
                )
            records = json.loads(source_path.read_text(encoding="utf-8"))
            if not isinstance(records, list) or not records:
                raise ValueError(f"Task file must contain a non-empty list: {source_path}")
            transformed = transform_records(records, variant, variants)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(transformed, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            written.append(destination)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create one matched task-data directory per prompt variant."
    )
    parser.add_argument("--source-dir", required=True)
    parser.add_argument(
        "--output-dir",
        default="experiment/prompt_variants/generated",
    )
    parser.add_argument(
        "--variants",
        default="inference/prompt/prompt_variants.json",
        help="Machine-readable paired prompt definitions.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        help="Optional task names without the .SFT.json suffix.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    written = prepare_variant_datasets(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        variants_path=args.variants,
        tasks=args.tasks,
        overwrite=args.overwrite,
    )
    print(f"Wrote {len(written)} task files under {args.output_dir}.")


if __name__ == "__main__":
    main()
