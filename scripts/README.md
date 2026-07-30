# Run Scripts

This folder contains inference launchers, delayed wrappers, and
analysis-maintenance utilities.

## Files

- `run.sh`: run one configured local model.
- `run_multiple_model.sh`: run configured models sequentially.
- `run_timing.sh`: submit `run.sh` after a delay.
- `run_multiple_model_timing.sh`: submit `run_multiple_model.sh` after a delay.
- `build_analysis_examples.py`: regenerate public aggregate overall, subgroup,
  and valid-response examples from exported result workbooks and paired
  performance CSVs.

`run_multiple_model_timing.sh` is not a second copy of the multi-model runner.
It only waits for the requested interval and then invokes
`scripts/run_multiple_model.sh`.

Run scripts from the repository root:

```bash
bash scripts/run.sh
bash scripts/run_multiple_model.sh
bash scripts/run_timing.sh 45
bash scripts/run_multiple_model_timing.sh 45
```

Edit `scripts/run.sh` and `scripts/run_multiple_model.sh` directly for model
names, GPU IDs, config paths, and log locations.

Use `--dry-run` to validate paths and print the command without launching
inference:

```bash
bash scripts/run.sh --dry-run
bash scripts/run_multiple_model.sh --dry-run
```
