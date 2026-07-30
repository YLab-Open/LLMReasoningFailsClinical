# LLMReasoningFailsClinical Evaluation

This folder contains the maintained evaluation entry point and reusable helpers
for LLMReasoningFailsClinical result analysis.

Evaluation is configured through `config.yaml` in this same folder. The
The legacy root-level evaluation script has been removed to keep the entry point and its
config together.

## Command Examples

Run with the default config:

```bash
python -m inference.evaluation.runner
```

Run with another config:

```bash
python -m inference.evaluation.runner --config inference/evaluation/config.yaml
```

Configure multiple models and prompt modes in YAML:

```yaml
models:
  - model_a
  - model_b

prompt_modes:
  - direct
  - cot
  - direct-5-shot

dir_result:
  - result
  - result_gpt_oss
```

`dir_result` can be one path, a comma-separated string, or a YAML list. The
evaluation search traverses every configured result root.

## Modules

- `runner.py`: CLI entry point and high-level task evaluation orchestration.
- `config.yaml`: default evaluation config.
- `common.py`: CLI parsing helpers, JSON I/O, seed setup, task args adapter.
- `task_registry.py`: classification, extraction, and generation task registry
  loading.
- `performance.py`: performance JSON merge/load/print helpers.
- `result_utils.py`: result-file discovery, filename parsing, and lightweight
  result inventory helpers for analysis code.

The folder is named `evaluation` instead of `evaluate` to avoid shadowing the
Hugging Face `evaluate` package used by generation metrics.
