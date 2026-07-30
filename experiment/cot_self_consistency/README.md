# CoT Self-Consistency Experiment

Self-consistency generates multiple Direct predictions or ER traces, extracts
their final labels, and chooses the majority label. This implementation keeps
single-sample greedy inference, multi-sample inference, majority aggregation,
and evaluation in separate directories so sampled and greedy runs cannot be
silently averaged together.

Use self-consistency only for classification-style tasks with a well-defined
label vote. Do not apply this majority-vote implementation to free-text
generation or structured extraction.

## 1. Run the Single-Sample Baseline

```bash
python -m inference.main \
  --model_name Llama-3.1-8B-Instruct \
  --model_file inference/configs/dict_model_path.json \
  --gpus 0 \
  --config experiment/cot_self_consistency/inference_greedy.example.yaml
```

## 2. Generate Five Samples

```bash
python -m inference.main \
  --model_name Llama-3.1-8B-Instruct \
  --model_file inference/configs/dict_model_path.json \
  --gpus 0 \
  --config experiment/cot_self_consistency/inference_sampling.example.yaml
```

The example uses five samples, temperature 1, and top-p 1. For a production
experiment, use the model developer's recommended sampling configuration when
available and record it. Keep the same parameters for Direct and ER within a
model.

## 3. Aggregate Final Labels

```bash
python -m experiment.cot_self_consistency.aggregate \
  --dataset-dir inference/dataset_example \
  --tasks Example-Classification
```

Each sample is parsed with the registered task-specific answer extractor.
Invalid labels do not vote. A tie selects the earliest sample among tied labels;
if every sample is invalid, the first sample is retained so evaluation still
counts it as invalid. Aggregated rows preserve all original responses in
`pred_samples` and record voting metadata under `self_consistency`.

## 4. Evaluate and Compare

```bash
python -m inference.evaluation.runner \
  --config experiment/cot_self_consistency/evaluation_single.example.yaml

python -m inference.evaluation.runner \
  --config experiment/cot_self_consistency/evaluation_majority.example.yaml

python -m experiment.cot_self_consistency.analyze
```

The study-scale setup uses five samples on classification-style tasks and
macro-averages task scores. Report both Direct and ER results for the greedy and
self-consistency settings, including the ER-minus-Direct difference and the
additional generation cost.
