# Overall Performance Experiment

This directory describes the large paired comparison across models and tasks.
The public configs use the synthetic example tasks; replace their task and data
settings with the full benchmark configuration for a study-scale run.

## Experimental Matrix

For every model and task, run the same test instances under:

- Direct-answer prompting with greedy decoding.
- Explicit reasoning (ER) prompting with greedy decoding.

Keep the model revision, chat template, context/output limits, and hardware
settings fixed within each pair. Greedy decoding should disable sampling. Run
each model in a fresh process so GPU memory and model-specific generation
configuration do not leak across models.

## 1. Configure Models and Tasks

Copy the examples and edit them:

```bash
cp experiment/overall_performance/models.example.txt \
  experiment/overall_performance/models.txt
cp experiment/overall_performance/inference.example.yaml \
  experiment/overall_performance/inference.yaml
cp experiment/overall_performance/evaluation.example.yaml \
  experiment/overall_performance/evaluation.yaml
```

Add one model name per line to `models.txt`; each name must exist in
`inference/configs/dict_model_path.json` or be supported by the selected API provider.
In both YAML files, use the same task list and dataset/result roots.

## 2. Inspect and Run the Matrix

```bash
python -m experiment.overall_performance.run_models \
  --models-file experiment/overall_performance/models.txt \
  --config experiment/overall_performance/inference.yaml \
  --model-file inference/configs/dict_model_path.json \
  --gpus 0,1,2,3 \
  --dry-run
```

Remove `--dry-run` to execute. The runner processes models sequentially and
fails immediately by default. `--continue-on-error` finishes the remaining
models and reports all failures.

For multi-node execution, split `models.txt` into non-overlapping files and use
one result root shared by all jobs. Do not run the same model-task-condition
twice into the same path.

## 3. Audit Completeness

Before scoring, verify every expected model-task-condition file and its JSON
structure:

```bash
python -m experiment.overall_performance.audit_results \
  --models-file experiment/overall_performance/models.txt \
  --config experiment/overall_performance/inference.yaml
```

The command exits nonzero when a file is missing, malformed, lacks predictions,
or has the wrong number of samples for a sampling experiment.

## 4. Evaluate

```bash
python -m inference.evaluation.runner \
  --config experiment/overall_performance/evaluation.yaml
```

Use task-specific primary metrics: accuracy for classification-style tasks,
event F1 for structured extraction, and ROUGE for generation. Use 1,000
bootstrap iterations for confidence intervals and score only the extracted
final answer.

## 5. Macro-Average and Compare

Convert the paired performance JSON files into one task-level table:

```bash
python -m analysis.overall_performance.prepare_table \
  --performance-dir experiment/overall_performance/performance \
  --output experiment/overall_performance/task_scores.csv

python -m analysis.overall_performance.run \
  --input experiment/overall_performance/task_scores.csv \
  --output-dir experiment/overall_performance/output
```

The final model score is the equal-weight macro-average across tasks. Report
Direct and ER scores, confidence intervals, absolute change
`ER - Direct`, relative change, and valid-response rate. Verify paired task
coverage before model-level statistical tests, retain full-precision values for
testing, and round only presentation tables.
