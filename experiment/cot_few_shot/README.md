# CoT Few-Shot Experiment

This experiment compares four matched conditions: zero-shot Direct, zero-shot
explicit reasoning (ER), five-shot Direct, and five-shot ER. Demonstrations are
selected only from non-test records. Direct demonstrations contain the input
and reference answer; ER demonstrations combine a teacher-generated reasoning
trace with the same reference answer.

## 1. Select Demonstrations

```bash
python -m experiment.cot_few_shot.prepare_examples select \
  --source-dir inference/dataset_example \
  --n-examples 5 \
  --seed 42
```

This writes:

- `generated/<task>.SFT.json`: the evaluation task data.
- `generated/example/<task>.example.json`: Direct demonstrations.
- `teacher_dataset/<task>.SFT.json`: only the selected records, prepared for
  rationale generation.

Selection is reproducible and excludes the test split.

## 2. Generate ER Rationales

Run a designated teacher model on the selected records:

```bash
python -m inference.main \
  --model_name Qwen3-Next-80B-A3B-Thinking \
  --model_file inference/configs/dict_model_path.json \
  --gpus 0 \
  --config experiment/cot_few_shot/teacher_inference.example.yaml
```

The teacher must return an `Analysis:` section followed by `Result:`. Finalize
the ER demonstrations:

```bash
python -m experiment.cot_few_shot.prepare_examples finalize \
  --model-name Qwen3-Next-80B-A3B-Thinking
```

Finalization retains the teacher reasoning but replaces the teacher's final
answer with the gold reference. This prevents a teacher error from silently
changing the demonstration label. The resulting files are stored under
`generated/example_cot/`.

For another teacher or result location, pass `--teacher-result-root`. Record the
teacher model, model revision, generation settings, selection seed, and task
list with every released experiment.

## 3. Run and Evaluate

```bash
python -m inference.main \
  --model_name Llama-3.1-8B-Instruct \
  --model_file inference/configs/dict_model_path.json \
  --gpus 0 \
  --config experiment/cot_few_shot/inference.example.yaml

python -m inference.evaluation.runner \
  --config experiment/cot_few_shot/evaluation.example.yaml
```

Use identical test instances and decoding settings in all four conditions.
Macro-average task-level scores so large tasks do not dominate. The standard
study setup uses five demonstrations and 1,000 bootstrap iterations; the
example task is only a pipeline check.
