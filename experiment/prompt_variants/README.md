# Prompt-Variant Experiment

This experiment tests whether the Direct-versus-explicit-reasoning (ER)
difference is robust to response-instruction wording. It uses the five paired
formulations in `inference/prompt/prompt_variants.json`; task wording, clinical input,
test instances, model, decoding, and final-answer format remain matched within
each pair.

## 1. Prepare Variant Data

Create one normalized task-data copy per variant:

```bash
python -m experiment.prompt_variants.prepare \
  --source-dir inference/dataset_example \
  --output-dir experiment/prompt_variants/generated
```

Each generated task file stores the selected Direct instruction. At runtime,
the existing `direct` and `cot` modes turn that same file into the matched
Direct and ER conditions. `--tasks TaskA TaskB` restricts preparation, and
`--overwrite` deliberately replaces an earlier generated copy.

## 2. Run Paired Inference

```bash
python -m experiment.prompt_variants.run inference \
  --model-name Llama-3.1-8B-Instruct \
  --model-file inference/configs/dict_model_path.json \
  --gpus 0
```

The runner creates a temporary config for each variant and isolates results
under `experiment/prompt_variants/result/<prompt_id>/`. Use `--dry-run` to
inspect every generated config without loading a model. For a subset, add
`--variants prompt_1 prompt_3`.

For a full benchmark run, copy `inference.example.yaml`, point preparation at
the benchmark dataset, list all intended tasks, and keep all other settings
identical across variants. Use greedy decoding for the primary paired
comparison.

## 3. Evaluate

```bash
python -m experiment.prompt_variants.run evaluate
```

This applies the maintained task-specific answer extractors and metrics, with
1,000 bootstrap iterations by default. Outputs are isolated under
`experiment/prompt_variants/performance/<prompt_id>/`.

## 4. Analyze

```bash
python -m experiment.prompt_variants.analyze
```

The analysis pairs Direct and ER performance by task and model, then writes:

- `output/task_scores.csv`: one row per variant, model, and task.
- `output/model_summary.csv`: equal-weight macro-average across tasks and the
  ER-minus-Direct absolute and relative differences.

Do not compare unpaired task/model sets across variants. Preserve full-precision
scores for statistical comparisons and round only display tables.
