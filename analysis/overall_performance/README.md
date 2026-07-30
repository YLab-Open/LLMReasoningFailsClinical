# Overall Performance Analysis

This module replaces path-specific score-table scripts with a reproducible
analysis over a tidy, paired task-score table. It produces:

- model-level mean Direct and explicit-reasoning (ER) scores;
- confidence intervals and paired task-level p-values;
- absolute and relative ER changes;
- Direct-performance capability bins;
- a three-panel overall-performance figure.

## Inputs

### Task-level scores

The CSV must contain one unique row per model-task pair:

| Column | Description |
| --- | --- |
| `model` | Model identifier. |
| `task` | Task identifier. |
| `direct_score` | Primary task metric under Direct prompting. |
| `cot_score` | The same metric under ER prompting. |
| `model_type` | Optional proprietary/open-source metadata. |
| `model_domain` | Optional general/medical metadata. |
| `language` | Optional task language, used by subgroup analysis. |
| `task_type` | Optional task type, used by subgroup analysis. |

Scores must already use a common direction: larger values mean better
performance.

To create this table directly from benchmark evaluation outputs:

```bash
python -m analysis.overall_performance.prepare_table \
  --performance-dir performance \
  --output task_scores.csv
```

The converter pairs `<task>.direct.performance.json` with
`<task>.cot.performance.json` and selects the benchmark primary metric:
`accuracy` for classification, `f1_event` for extraction, and `rouge` for
generation. It fails on missing task pairs or inconsistent model sets rather
than silently dropping results. An optional task metadata CSV can be joined
with `--metadata`; it must contain a unique `task` column and may provide
`language` and `task_type` for the subgroup module.

### Pre-aggregated model scores

`examples/model_prompt_scores.csv` contains aggregate scores from
`LLMs-Inference strategy.xlsx`. It includes 12 selected models spanning
proprietary, open-source, general, medical, stronger, and smaller systems, with
the following reported fields:

| Column | Description |
| --- | --- |
| `direct_score`, `cot_score`, `few_shot_score` | Aggregate scores for the three prompting modes. |
| `*_ci_low`, `*_ci_high` | Reported confidence-interval bounds. |
| `paired_p_value` | Reported Direct-versus-ER paired p-value. |
| `model_type`, `model_domain` | Model metadata. |

This aggregate example contains no task text or clinical records. Use
`--model-summary` when the task-level rows have already been summarized.

## Run

```bash
python -m analysis.overall_performance.run \
  --model-summary analysis/overall_performance/examples/model_prompt_scores.csv \
  --output-dir analysis/overall_performance/output \
  --capability-bins 5
```

Outputs include `model_summary.csv`, `capability_bins.csv`, `summary.json`, and
`overall_performance.png`.
