# Usage Guide

This repository provides a configurable pipeline for running local or batch
inference on clinical text tasks and evaluating model outputs with task-specific
parsers and metrics. It is designed around paired comparisons between
direct-answer prompting and explicit reasoning (ER), implemented here with
chain-of-thought (CoT)-style prompting.

Run all commands in this guide from the repository root.

The core workflow is:

1. Store benchmark data as `<task_name>.SFT.json`.
2. Configure task names, data paths, result paths, prompt modes, decoding modes,
   token budgets, and runtime options in `inference/configs/inference.yaml`.
3. Run inference through `python -m inference.main`, `scripts/run.sh`, or
   `scripts/run_multiple_model.sh`.
4. Save standardized result JSON files under `<dir_result[0]>/<task>/<model>/`.
5. Evaluate result files with `python -m inference.evaluation.runner`.

## Experimental Framing

The primary comparison changes the response format while keeping the task
instruction, clinical input, and required final-answer format matched:

- `direct` requests only the final answer in the required format.
- `cot` requests a free-form reasoning trace followed by the same final-answer
  format.

Only the extracted final answer is used for task scoring. The reasoning trace is
retained for secondary analyses such as length, clinical concept alignment,
lexical patterns, and error auditing. A direct-answer response should therefore
be interpreted as a response without an externalized rationale, not as evidence
that the model performed no internal reasoning.

A minimal paired experiment is:

```yaml
experiments:
  - [direct, greedy, 42]
  - [cot, greedy, 42]
```

The main comparison uses deterministic decoding. For few-shot or
self-consistency experiments, keep tasks, models, examples, and decoding
settings matched across direct-answer and ER conditions.

## Runtime

The default local runtime is vLLM. The runtime field is named `engine` in the
YAML and CLI:

```yaml
engine: vllm
```

Valid values:

- `vllm`: high-throughput local inference with vLLM.
- `hf`: Hugging Face `generate()` inference.

Verify the vLLM installation after creating and activating your Python
environment:

```bash
python -c "import vllm; print(vllm.__version__)"
```

Install the Python dependencies listed in `requirements.txt` when preparing a
new environment. Generation-task evaluation additionally requires `bert-score`;
classification and extraction evaluation do not.

Run help:

```bash
python -m inference.main --help
```

Direct run example:

```bash
python -m inference.main \
  --model_name gpt-oss-20b \
  --gpus 0,1 \
  --engine vllm \
  --config inference/configs/inference.yaml \
  --model_file inference/configs/dict_model_path.json
```

`--model_file` should point to a JSON mapping from model name to local model
path:

```json
{
  "gpt-oss-20b": "models/gpt-oss-20b"
}
```

Local machine-specific files are ignored by git. Start from the example files:

```bash
cp inference/configs/API.key.example.yaml inference/configs/API.key.yaml
cp inference/configs/dict_model_path.example.json inference/configs/dict_model_path.json
```

Use `inference/configs/API.key.yaml` for provider credentials such as `AZURE-OPENAI`. Use
`inference/configs/dict_model_path.json` for local checkpoint paths. Shared
loaders live in `inference/util/local_config.py`.

## Data Format

Each task file is a JSON list:

```text
<dir_dataset>/<task_name>.SFT.json
```

Each sample should contain at least:

```json
{
  "id": "sample-id",
  "split": "test",
  "language": "en",
  "type": "classification",
  "instruction": "Task instruction...",
  "input": "Clinical text...",
  "output": "Ground truth answer..."
}
```

The repository includes three fully synthetic public tasks in
`inference/dataset_example/` plus minimal inference and evaluation configs. They are
software fixtures, not clinical benchmarks; see `inference/dataset_example/README.md`.

Optional few-shot examples are loaded from:

```text
<dir_dataset>/example/<task_name>.example.json
<dir_dataset>/example_cot/<task_name>.example.json
```

## Configuration

Important `inference/configs/inference.yaml` fields:

- `engine`: inference engine, `vllm` or `hf`.
- `mode`: dataset split to run, one of `train`, `dev`, `test`, or `all`.
- `experiments`: list of `[prompt_mode, decoding_strategy, seed]`.
- `batch_size`: number of formatted prompts submitted per dataloader batch.
- `save_every_n_batches`: optional partial-save interval.
- `save_input`: whether to keep instruction/input metadata in result JSON.
- `max_token_all`: full context window passed to vLLM as `max_model_len`.
- `max_token_input`: prompt budget after formatting and truncation.
- `max_token_output`: generation budget.
- `gpu_memory_util`: vLLM GPU memory utilization.
- `dir_dataset`: one or more comma-separated dataset roots.
- `dir_result`: result root(s). Use a comma-separated string or YAML list. In
  inference, new files are saved to the first root; evaluation searches all
  configured roots.
- `tasks`: list of task names matching `<task_name>.SFT.json`.

The config loader rejects duplicate YAML keys and validates required fields
before model loading starts.

## Sampling Configuration

For experiments whose `decoding_strategy` is `sampling`, decoding parameters are
resolved in this order:

1. Explicit values in YAML, such as `temperature`, `top_p`, `top_k`, or
   `repetition_penalty`.
2. The local model directory's `generation_config.json`.
3. Code defaults.

The default `sample_size` is `1`, so saved predictions remain directly
evaluable. If `sample_size > 1`, `pred` is saved as a list of generated strings.
Evaluation selects `sample_eval_index` from that list, with default index `0`.
Selecting one sample is not self-consistency. Majority-vote aggregation for
classification tasks is implemented in
`experiment/cot_self_consistency/aggregate.py`.

Common optional fields:

- `sample_size`
- `temperature`
- `top_p`
- `top_k`
- `min_p`
- `repetition_penalty`
- `presence_penalty`
- `frequency_penalty`
- `sample_eval_index`

## Prompt Modes

Supported modes:

- `direct`
- `cot`
- `direct-N-shot`, for example `direct-5-shot`
- `cot-N-shot`, for example `cot-5-shot`

Prompt setup happens in `GeneralTask.setup()`. Each experiment starts from a
fresh copy of the base task data, so Direct, CoT, and few-shot transformations do
not mutate later experiments in the same process.

For study terminology, `direct-N-shot` is few-shot direct-answer prompting and
`cot-N-shot` is few-shot ER prompting. The standard few-shot comparison uses
five task-specific demonstrations.

Prompt modes are validated strictly. Strings such as `directly`, `cot-shot`, or
`direct-0-shot` are rejected. CoT conversion raises an error if the task
instruction does not contain a known Direct template. Few-shot modes raise an
error if the matching example file is missing.

## Inference Flow

The main local path is:

1. `inference.main` parses CLI arguments.
2. `inference.util.runtime.load_yaml_config()` loads YAML and rejects duplicate
   keys.
3. `inference.util.runtime.merge_config_into_args()` merges YAML into CLI args.
4. `inference.util.runtime.validate_args()` validates runtime fields and token
   budgets.
5. `inference.util.runtime.normalize_runtime_args()` normalizes GPU IDs and
   dataset roots.
6. `inference.model.init.init_model()` resolves `model_path`, token budgets,
   chat template kwargs, tokenizer, and model.
7. `inference.dataset.dataset.GeneralTask` loads the task file and split lists.
8. `GeneralTask.setup()` applies prompt transforms and optional examples.
9. `inference.util.runtime.get_task_dataloader()` returns the selected split.
10. `inference.model.inference.run_vllm()` or `run_hf()` generates outputs.
11. `inference.model.inference.save_result()` validates and writes results.

## Result Format

Inference saves:

```text
<dir_result[0]>/<task_name>/<model_name>/<task_name>-<prompt_mode>-<decoding_strategy>-<seed>.result.json
```

For `save_input: true`, each output row keeps the original sample fields and adds
`pred`. For `save_input: false`, each row keeps only compact metadata:

```json
{
  "id": "sample-id",
  "type": "classification",
  "language": "en",
  "output": "gold answer",
  "pred": "model output"
}
```

`save_result()` raises an error if the number of predictions does not match the
number of samples being saved.

## Evaluation Flow

`python -m inference.evaluation.runner` reads `inference/evaluation/config.yaml`, then
loads standardized result files and dispatches each task to the matching task
class from `inference.dataset.task`. The evaluation config is intentionally independent
from the inference YAML. `dir_result` may contain multiple result roots; all of
them are searched for matching task/model/prompt result files.

Common examples:

```bash
python -m inference.evaluation.runner

python -m inference.evaluation.runner --config inference/evaluation/config.yaml
```

Set models, prompt modes, task types, and task subsets in
`inference/evaluation/config.yaml`. Use `models: all` to evaluate every model
folder found under `result/<task>/`, or provide a YAML list for an explicit
subset.

Evaluation path:

1. `inference.dataset.task` maps task names to classification, extraction, or
   generation classes.
2. `GeneralEvaluation.search_result_by_model()` finds result JSON files for a
   task/model/prompt mode.
3. Task-specific `get_label()` and `get_pred()` parse labels and model outputs.
4. Invalid predictions are normalized by task-specific `get_pred_none()`.
5. Metrics are computed through `inference.metric.classification`,
   `inference.metric.extraction`, or `inference.metric.generation`.
6. Bootstrap statistics are aggregated and written to `performance/`.

Evaluation warns, but does not fail, if a result file has fewer or more rows than
the expected task split. This supports partial sampling runs while making
misaligned result files visible. Invalid classification predictions are still
randomly replaced with valid labels, but the evaluation RNG is seeded per result
file so repeated runs with the same seed are reproducible.

For study-aligned reporting, direct-answer and ER results are paired on the
same test instances. Task-specific scores are macro-averaged so each clinical
task receives equal weight, and the default evaluation configuration uses 1,000
bootstrap iterations. Accuracy is used for classification-style tasks,
event-level F1 for structured extraction tasks, and ROUGE-based scores for
question answering and summarization. Valid-response rate should be reported
separately because an answer that cannot be parsed into the required final
format is scored as incorrect.

## Experiment Workflows

Four reproducible experiment directories connect data preparation, inference,
evaluation, and analysis:

- `experiment/prompt_variants/` creates one matched data copy for each paired
  prompt wording, runs Direct/ER inference in isolated roots, and combines
  task/model differences across variants.
- `experiment/cot_few_shot/` selects five non-test demonstrations, prepares a
  small teacher-inference dataset, combines teacher traces with gold final
  answers, and runs zero-/five-shot Direct and ER conditions.
- `experiment/cot_self_consistency/` separates greedy and five-sample runs,
  parses each final label with the registered task adapter, performs
  deterministic majority voting, and compares both decoding settings.
- `experiment/overall_performance/` runs a model manifest sequentially, audits
  the complete model-task-condition result matrix, evaluates task-specific
  metrics, and macro-averages paired task scores.

Each folder includes public example YAML files and a README with commands. Their
generated data, raw results, performance JSON files, and analysis outputs are
ignored by git.

## Explicit-Reasoning Analyses

The analysis code uses explicit tabular contracts rather than paths embedded in
ad hoc analysis files. Aggregate overall, subgroup, and valid-response examples
use reported benchmark results and contain no task text or clinical records.
Instance-level trace and CUI fixtures remain synthetic. Generated files are
written below each module's `output/` directory by default and are ignored by
git.

### Prepare the paired task-score table

Convert standard evaluation JSON files to one row per model-task pair:

```bash
python -m analysis.overall_performance.prepare_table \
  --performance-dir performance \
  --output task_scores.csv
```

The converter pairs `<task>.direct.performance.json` and
`<task>.cot.performance.json`, verifies identical model sets, and records the
selected primary metric. Use `--metadata task_metadata.csv` to join a unique
`task` row containing fields such as `language` and `task_type`.

### Overall performance

```bash
python -m analysis.overall_performance.run \
  --model-summary analysis/overall_performance/examples/model_prompt_scores.csv \
  --output-dir analysis/overall_performance/output
```

This produces model-level Direct/ER means and confidence intervals, paired
task-level tests, rank changes, capability bins, summary counts, and a
three-panel figure. Language and task-type comparisons are intentionally kept
in the subgroup module. To recompute model summaries from task-level scores,
replace `--model-summary ...` with `--input task_scores.csv`.

### Language and task-type subgroups

```bash
python -m analysis.subgroup.run \
  --language-input analysis/subgroup/examples/language_scores.csv \
  --task-type-input analysis/subgroup/examples/task_type_scores.csv \
  --output-dir analysis/subgroup/output \
  --models gpt-4o Qwen2.5-72B-Instruct Llama-3.3-70B-Instruct medgemma-27b-it
```

The committed examples contain the actual aggregate nine-language and
eight-task-type paired scores. A task-level table containing both `language`
and `task_type` can instead be passed with `--input task_scores.csv`; tasks are
then averaged within each model-subgroup pair. Selected models receive equal
weight in the overall subgroup summary. These within-subgroup results should
not be interpreted as a ranking of languages with different task compositions.

### Reasoning-trace length

```bash
python -m analysis.length.run \
  --input analysis/length/examples/paired_instances.csv \
  --output-dir analysis/length/output \
  --bins 10
```

The input contains unique `model,task,id` keys, paired per-instance scores, and
the extracted ER `reasoning_trace`. Instances are ranked by script-aware word
count within every model-task pair and split into equal-count bins; Direct and
ER scores are compared on the same instances.

### Medical concept alignment

First export input and reasoning documents for cTAKES, normalize the resulting
CUIs to the documented long annotation table, and run the alignment analysis:

```bash
python -m analysis.medical_concept.prepare_ctakes_input \
  --input analysis/medical_concept/examples/performance.csv \
  --output analysis/medical_concept/output/ctakes_documents.csv

python -m analysis.medical_concept.run \
  --performance analysis/medical_concept/examples/performance.csv \
  --annotations analysis/medical_concept/examples/concept_annotations.csv \
  --output-dir analysis/medical_concept/output \
  --bins 10 \
  --language English \
  --min-valid-response-rate 0.90
```

The module reports de-duplicated CUI Jaccard overlap and input-concept coverage.
The valid-response filter accepts either per-instance `cot_valid` values or a
model-level `valid_response_rate` in `[0, 1]`. Actual aggregate rates for all
three prompting modes are provided in
`analysis/medical_concept/examples/model_valid_response_rates.csv`; attach one
with `--valid-response-rates` and `--valid-response-rate-column`.

### Lexical patterns

```bash
python -m analysis.lexical_pattern.run \
  --input analysis/lexical_pattern/examples/traces.csv \
  --output-dir analysis/lexical_pattern/output \
  --min-count 1
```

This comparison is intended for classification tasks. It removes stopwords and
tokens copied from the input, then reports normalized frequencies and
informative log-odds for ER-correct versus ER-incorrect traces. Add
`--scattertext-html` in a compatible analysis environment for an optional
interactive Scattertext explorer.

Module-specific schemas and output descriptions are available in
`analysis/overall_performance/README.md`, `analysis/subgroup/README.md`,
`analysis/length/README.md`, `analysis/medical_concept/README.md`, and
`analysis/lexical_pattern/README.md`.

## Directory Guide

- `inference/`: local/provider inference and task-specific evaluation.
  - `main.py`: primary runtime entry point.
  - `configs/`: runtime YAML and local-only config templates.
  - `dataset/`: data loading, prompt setup, answer parsing, and task registries.
  - `dataset_example/`: synthetic public tasks and smoke-test configs.
  - `model/`: model loading, generation loops, and provider helpers.
  - `metric/`: classification, extraction, and generation metrics.
  - `prompt/`: paired prompt formulations and structured metadata.
  - `evaluation/`: evaluation runner and performance aggregation.
  - `util/`: configuration, logging, I/O, and preprocessing helpers.
- `analysis/`: maintained secondary analysis packages.
- `experiment/`: reproducible experiment preparation and orchestration.
- `scripts/`: inference launchers, delayed wrappers, and maintenance utilities.
- `tests/`: lightweight runtime regression tests.
- `fig/`: public figures.
- `log/`: runtime logs.
- `result/`: default inference result directory.
- `performance/`: default evaluation output directory.

## File Guide

`inference/`:

- `main.py`: inference entry point. Runtime parsing and validation live in
  `inference/util/runtime.py`.

`inference/configs/`:

- `inference.yaml`: default inference YAML used by `inference.main`.
- `API.key.example.yaml`: provider credential template.
- `dict_model_path.example.json`: local checkpoint mapping template.

`scripts/`:

- `scripts/run.sh`: single-model launcher.
- `scripts/run_multiple_model.sh`: sequential multi-model launcher.
- `scripts/run_timing.sh`: delayed single-model launcher.
- `scripts/run_multiple_model_timing.sh`: delayed multi-model launcher.
- `scripts/build_analysis_examples.py`: aggregate example-table generator.

The timing scripts are wrappers, not duplicate inference implementations. After
the delay, they invoke the corresponding runner in `scripts/`. Both primary
runners support `--dry-run` to print commands without launching inference.

`inference/util/`:

- `runtime.py`: YAML loading, duplicate-key detection, CLI/YAML merge, config
  validation, GPU parsing, dataloader selection, task logging.
- `local_config.py`: validated loaders for local-only files such as
  `inference/configs/API.key.yaml` and `inference/configs/dict_model_path.json`.
- `tool.py`: JSON/JSONL helpers, logger setup, confidence intervals, list/dict
  utilities.
- `preprocess.py`: punctuation normalization and simple text cleanup.

`inference/dataset/`:

- `dataset.py`: `GeneralDataset`, `GeneralTask`, and `GeneralEvaluation`.
- `process.py`: chat formatting, token counting, truncation, provider-specific
  message formats.
- `config.py`: prompt templates, Direct/CoT transforms, invalid-output helpers,
  model ordering.
- `classification.py`: classification task adapters.
- `extraction.py`: extraction task adapters.
- `generation.py`: generation task adapters.
- `task.py`: task registry.

`inference/model/`:

- `init.py`: seed setup, model path resolution, token budget setup, tokenizer and
  model loading, decoding parameter builders.
- `inference.py`: HF/vLLM generation loops and result saving.
- `azure.py`: Azure OpenAI query, batch, result parsing, and cost helpers.
- `azure_utils.py`: Azure request/response/cost helpers used by `azure.py`.
- `provider_common.py`: shared CoT/example helpers for provider batch code.
- `gcp.py`: Gemini batch and result parsing helpers.
- `deepseek.py`: DeepSeek batch and result parsing helpers.

`inference/metric/`:

- `classification.py`: accuracy, F1, ordered and multi-label metrics.
- `extraction.py`: subject/event extraction and QA matching metrics.
- `generation.py`: BLEU, ROUGE, METEOR, and BERTScore.

`inference/evaluation/`:

- `runner.py`: evaluation CLI and high-level orchestration.
- `config.yaml`: default evaluation config.
- `common.py`: CLI parsing, JSON I/O, seed setup, task args adapter.
- `task_registry.py`: task registry and metric-printer loading.
- `performance.py`: performance JSON merge/load/print helpers.
- `result_utils.py`: result-file discovery and inventory helpers.
- `README.md`: command examples and module guide.

Every maintained code folder includes a `README.md` file. Large
data/result/log folders are intentionally documented from the top level because
their contents are generated or local-only.

## Performance Notes

- vLLM throughput is affected most by `batch_size`, `max_token_output`,
  `max_model_len`, and `max_num_seqs`.
- Very large `max_token_output` values reserve KV cache even when outputs are
  short; lower this first when memory pressure is high.
- `save_every_n_batches` reduces work lost after crashes but adds JSON write I/O.
- `save_input: true` produces larger JSON files. Keep it enabled when checking
  prompt quality; disable it for very large production runs if disk I/O becomes
  the bottleneck.
- Prompt formatting is cached per `GeneralDataset` instance, but each experiment
  gets a fresh dataset copy to avoid prompt-state contamination.

## Lightweight Tests

Run:

```bash
pytest -q
```

`tests/test_runtime.py` guards strict prompt mode parsing, GPU parsing,
duplicate-key YAML rejection, CLI/YAML merge priority, runtime validation,
local-only config validation, model-path mapping validation, default evaluation
config path, and documentation naming. `tests/test_provider_helpers.py` covers
provider inference/prompt/order helpers and Azure request/response helpers.
`tests/test_cot_analyses.py` exercises all five analysis modules, including the
actual aggregate score examples and synthetic instance-level fixtures.
`pytest.ini` sets the repository import path and prevents pytest from walking
large data, result, provider-output, and generated analysis folders.
