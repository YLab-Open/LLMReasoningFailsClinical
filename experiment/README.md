# Experiment Workflows

The experiment packages connect data preparation, inference, evaluation, and
analysis for the main robustness settings:

- `prompt_variants/`: five paired prompt formulations.
- `cot_few_shot/`: Direct and ER demonstrations.
- `cot_self_consistency/`: multi-sample majority voting.
- `overall_performance/`: large model-task matrices.

Each subpackage includes example YAML files and an end-to-end README. Generated
datasets, raw model results, performance files, and figures are ignored by git.
