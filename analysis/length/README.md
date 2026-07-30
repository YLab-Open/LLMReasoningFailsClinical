# Reasoning-Length Analysis

This module measures rationale length by script-aware word count, ranks instances
within each model-task pair, and divides them into equal-count bins. Direct and
explicit-reasoning (ER) performance are then evaluated on the same instances.
Task-level bin means are macro-averaged so large tasks do not dominate.

`tokenize_words_multilingual()` implements a model-independent Unicode
tokenizer extracted from the original length workflow. Decimal numbers are one
token, Han characters are counted individually, and consecutive Hiragana,
Katakana, Cyrillic, or Latin characters form script-specific word tokens.
Latin diacritics, internal hyphens, and apostrophes are retained. The companion
`count_words_multilingual()` function returns the resulting token count.

The table contract avoids the old workflow of copying complete result trees into
separate length folders. It also prevents difficulty confounding from mismatched
instances because every row contains paired Direct and ER scores.

## Input

`examples/paired_instances.csv` is synthetic and contains:

| Column | Description |
| --- | --- |
| `model`, `task`, `id` | Unique model-task-instance key. |
| `direct_score` | Per-instance Direct score. |
| `cot_score` | Per-instance ER score on the same instance. |
| `reasoning_trace` | Extracted ER rationale, excluding the final answer. |

Scores may be binary correctness values or another per-instance metric whose
direction is consistent across tasks. For raw model output,
`extract_reasoning_trace()` supports `Analysis:/Result:`, `<think>...</think>`,
and related final-answer markers.

## Run

```bash
python -m analysis.length.run \
  --input analysis/length/examples/paired_instances.csv \
  --output-dir analysis/length/output \
  --bins 10
```

The standard study analysis uses ten bins and four representative models.
