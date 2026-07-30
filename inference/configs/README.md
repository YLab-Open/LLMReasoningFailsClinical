# Runtime Configs

This folder contains runtime configuration templates and local-only config
locations.

## Files

- `inference.yaml`: default local inference config for `inference/main.py`.
- `API.key.example.yaml`: public provider credential template.
- `dict_model_path.example.json`: public local model-path mapping template.

Create local files from the templates:

```bash
cp inference/configs/API.key.example.yaml inference/configs/API.key.yaml
cp inference/configs/dict_model_path.example.json inference/configs/dict_model_path.json
```

`inference/configs/API.key.yaml` and `inference/configs/dict_model_path.json` are ignored by git.
For compatibility, `inference.util.local_config` can still read the former
`configs/` and root-level locations when the new files do not exist.
