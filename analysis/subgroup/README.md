# Subgroup Analysis

This module compares paired Direct and explicit-reasoning (ER) performance by:

- task language;
- clinical NLP task type.

For each subgroup, task scores are averaged within each model first. The overall
subgroup estimate then averages the model-level means so every selected model
has equal weight. Relative change is:

```text
100 × (mean ER score − mean Direct score) / mean Direct score
```

This is a within-subgroup Direct-versus-ER comparison. It should not be used to
rank languages because their task composition and difficulty differ.

## Inputs

The committed aggregate examples contain actual reported scores for the four
representative models:

- `examples/language_scores.csv`: nine-language Direct/ER scores. Direct values
  are from `LLMs-Language-zero shot.xlsx`; paired ER values use the same
  aggregate CoT exports and grouping formula.
- `examples/task_type_scores.csv`: eight-task-type Direct/ER scores. Direct
  values are from `LLMs-Task-zero shot.xlsx`; paired ER values use the same
  aggregate CoT exports and grouping formula.

Each table contains `model`, its subgroup column, `direct_score`, `cot_score`,
and model metadata. No task text or clinical records are included.

## Run

```bash
python -m analysis.subgroup.run \
  --language-input analysis/subgroup/examples/language_scores.csv \
  --task-type-input analysis/subgroup/examples/task_type_scores.csv \
  --output-dir analysis/subgroup/output \
  --models gpt-4o Qwen2.5-72B-Instruct Llama-3.3-70B-Instruct medgemma-27b-it
```

For a task-level table that contains both `language` and `task_type`, use
`--input task_scores.csv` instead. The module will first average tasks within
each model-subgroup pair. Outputs include detailed per-model tables, overall
subgroup tables, and a two-panel relative-change plot.
