# Inference Runtime

This package contains the maintained model inference and task evaluation
pipeline.

- `inference/main.py`: local Hugging Face and vLLM entry point.
- `inference/configs/`: runtime configuration and credential/model-path templates.
- `dataset/`: task loading, prompt construction, and answer parsing.
- `inference/dataset_example/`: public synthetic smoke-test tasks.
- `model/`: local and provider-backed model adapters.
- `metric/`: task-specific metrics.
- `inference/evaluation/`: result evaluation and performance aggregation.
- `inference/prompt/`: paired Direct and explicit-reasoning prompt definitions.
- `util/`: shared configuration, I/O, and runtime helpers.

Run local inference from the repository root:

```bash
python -m inference.main \
  --model_name Llama-3.1-8B-Instruct \
  --model_file inference/configs/dict_model_path.json \
  --config inference/configs/inference.yaml
```

Run evaluation separately:

```bash
python -m inference.evaluation.runner
```
