# Tests

This folder contains lightweight regression and smoke tests for configuration,
local inference, provider request dispatch, and result evaluation.

## Files

- `test_runtime.py`: tests strict prompt-mode parsing, GPU parsing,
  duplicate-key YAML rejection, CLI/YAML merge priority, runtime validation,
  local API-key config validation, model-path mapping validation, default
  evaluation config path, and documentation naming.
- `test_provider_helpers.py`: tests shared provider prompt helpers and Azure
  request-body, response-parsing, client dispatch, model-detection, and cost
  helpers without making network requests.
- `test_inference_smoke.py`: exercises Hugging Face and vLLM generation loops
  with small in-memory stand-ins, including standardized result writing.
- `test_evaluation_smoke.py`: runs classification and extraction results
  through the evaluation registry and verifies generated performance JSON.
- `test_cot_analyses.py`: validates performance-JSON conversion, overall and
  subgroup summaries, length bins, cTAKES CUI alignment, lexical statistics,
  actual aggregate score examples, and every analysis CLI. Instance-level
  trace and concept fixtures remain synthetic.
- `test_experiments.py`: validates the public example dataset, prompt-variant
  transformation, few-shot asset construction, majority-vote aggregation,
  multi-model command building, and result-matrix auditing.

## Running

```bash
pytest -q
```

`pytest.ini` sets the repository import path and prevents pytest from walking
large data, result, performance, and provider-output folders.

These tests intentionally avoid loading real LLM checkpoints or calling external
APIs, so they should be fast enough to run before committing framework changes.
