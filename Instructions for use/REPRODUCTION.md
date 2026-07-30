# Reproduction Instructions

This guide records the core settings needed to reproduce the paired
direct-answer and explicit-reasoning (ER) experiments. Run commands from the
repository root.

## Environment

The release was tested on Linux with NVIDIA CUDA GPUs and the following core
software:

| Component | Tested version |
| --- | --- |
| Python | 3.10.19 |
| CUDA runtime | 13.0 |
| PyTorch | 2.11.0 |
| Transformers | 5.7.0 |
| vLLM | 0.20.0 |

Install the pinned Python dependencies:

```bash
pip install -r requirements.txt
```

vLLM is the default local inference engine. Hugging Face `generate()` is also
supported through `--engine hf`. GPU count and memory requirements depend on
the selected model.

## Primary Settings

| Setting | Value |
| --- | --- |
| Random seed | `42` |
| Prompt modes | `direct` and `cot` |
| Main decoding | deterministic; temperature `0`, sampling disabled |
| Comparison | paired on the same test instances |
| Scored output | extracted final answer only |
| Aggregation | macro-average across tasks with equal task weights |
| Confidence intervals | paired bootstrap with `1,000` iterations |

Keep the task instruction, input, final-answer format, model revision, and
decoding settings matched between prompt modes. Record provider model versions
and API versions when using hosted models.

Additional study settings are implemented in the corresponding experiment
folders:

- Prompt robustness uses five paired prompt variants.
- Few-shot prompting uses five task-specific examples selected outside the test
  set.
- Self-consistency uses five sampled outputs and majority voting on supported
  classification tasks. Use the model's recommended sampling configuration
  when available; otherwise use temperature `1` and `top_p=1`.

## Reproduction Sequence

1. Install dependencies and create local configuration files:

   ```bash
   cp inference/configs/API.key.example.yaml inference/configs/API.key.yaml
   cp inference/configs/dict_model_path.example.json inference/configs/dict_model_path.json
   ```

2. Set dataset roots, result roots, tasks, prompt modes, and seed in
   `inference/configs/inference.yaml`.

3. Run inference and evaluation:

   ```bash
   python -m inference.main \
     --model_name MODEL_NAME \
     --engine vllm \
     --config inference/configs/inference.yaml \
     --model_file inference/configs/dict_model_path.json

   python -m inference.evaluation.runner \
     --config inference/evaluation/config.yaml
   ```

4. Run the relevant workflow in `experiment/`, followed by the corresponding
   module in `analysis/`. Each subfolder includes example configuration files
   and its own README.

For a data-independent software check, follow
`inference/dataset_example/README.md` and run `pytest -q`.
