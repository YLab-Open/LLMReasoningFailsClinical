# Analysis Modules

Each subpackage implements one secondary analysis with its own data contract,
CLI, example inputs, and README:

- `overall_performance/`: paired task and model performance.
- `subgroup/`: language and task-type comparisons.
- `length/`: reasoning-trace length and paired performance.
- `medical_concept/`: clinical concept overlap and coverage.
- `lexical_pattern/`: correct-versus-incorrect lexical contrasts.

Generated artifacts are written to each module's `output/` directory and are
ignored by git.
