import json
import logging
import sys
from types import SimpleNamespace

import torch

from inference.model.inference import run_hf, run_vllm, save_result
from inference.model.init import load_model


LOGGER = logging.getLogger(__name__)


class _TokenBatch:
    def __init__(self, input_ids, attention_mask):
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def to(self, _device):
        return self


class _FakeTokenizer:
    pad_token_id = None
    eos_token_id = 0

    def __call__(self, batch_data, **_kwargs):
        batch_size = len(batch_data)
        input_ids = torch.tensor([[1, 2]] * batch_size)
        attention_mask = torch.ones_like(input_ids)
        return _TokenBatch(input_ids, attention_mask)

    def batch_decode(self, batch_output, skip_special_tokens=True):
        assert skip_special_tokens is True
        return [f"decoded-{int(output[-1])}" for output in batch_output]


class _FakeHFModel:
    device = torch.device("cpu")

    def __init__(self):
        self.generation_config = SimpleNamespace(
            pad_token_id=None,
            do_sample=None,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=None,
        )
        self.generate_kwargs = None
        self.eval_called = False

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        suffix = torch.arange(
            7,
            7 + len(kwargs["inputs"]),
            dtype=kwargs["inputs"].dtype,
        ).unsqueeze(1)
        return torch.cat([kwargs["inputs"], suffix], dim=1)


def test_hf_inference_and_result_save_smoke(tmp_path):
    args = SimpleNamespace(
        decoding_strategy="greedy",
        max_token_all=64,
        max_token_input=48,
        max_token_output=16,
        repetition_penalty=1.0,
    )
    tokenizer = _FakeTokenizer()
    model = _FakeHFModel()

    responses = run_hf(
        args=args,
        logger=LOGGER,
        dataloader=[["prompt one", "prompt two"]],
        model=model,
        tokenizer=tokenizer,
    )

    assert responses == ["decoded-7", "decoded-8"]
    assert model.eval_called
    assert model.generate_kwargs["max_new_tokens"] == 16
    assert model.generate_kwargs["do_sample"] is False
    assert tokenizer.pad_token_id == tokenizer.eos_token_id

    dataset = [
        {"id": "1", "output": "Answer: yes"},
        {"id": "2", "output": "Answer: no"},
    ]
    result_path = tmp_path / "result" / "smoke.result.json"
    saved = save_result(
        logger=LOGGER,
        dataset=dataset,
        list_response=responses,
        path_file_save=result_path,
    )

    assert result_path.exists()
    assert json.loads(result_path.read_text(encoding="utf-8")) == saved
    assert [row["pred"] for row in saved] == responses


def test_vllm_inference_smoke(monkeypatch):
    class FakeSamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.repetition_penalty = None

    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(SamplingParams=FakeSamplingParams),
    )

    class FakeVLLM:
        def __init__(self):
            self.calls = []

        def generate(self, prompts, sampling_params, use_tqdm):
            self.calls.append((prompts, sampling_params, use_tqdm))
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(text=f"generated:{prompt}")]
                )
                for prompt in prompts
            ]

    args = SimpleNamespace(
        decoding_strategy="greedy",
        seed=42,
        max_token_all=64,
        max_token_input=48,
        max_token_output=16,
        model_name="mock-local-model",
        chat_kwargs={},
        repetition_penalty=1.0,
        save_every_n_batches=None,
    )
    model = FakeVLLM()

    responses = run_vllm(
        args=args,
        logger=LOGGER,
        dataset=[{"id": "1"}, {"id": "2"}, {"id": "3"}],
        dataloader=[["prompt one", "prompt two"], ["prompt three"]],
        model=model,
    )

    assert responses == [
        "generated:prompt one",
        "generated:prompt two",
        "generated:prompt three",
    ]
    assert len(model.calls) == 2
    assert model.calls[0][1].kwargs == {
        "seed": 42,
        "temperature": 0.0,
        "max_tokens": 16,
    }


def test_load_model_dispatches_to_hugging_face(monkeypatch):
    tokenizer = object()
    model = object()
    tokenizer_calls = []
    model_calls = []

    monkeypatch.setattr(
        "inference.model.init.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: tokenizer_calls.append((args, kwargs)) or tokenizer,
    )
    monkeypatch.setattr(
        "inference.model.init.AutoModelForCausalLM.from_pretrained",
        lambda *args, **kwargs: model_calls.append((args, kwargs)) or model,
    )

    loaded_tokenizer, loaded_model = load_model(
        SimpleNamespace(
            model_path="/models/mock",
            model_name="mock-model",
            engine="hf",
        )
    )

    assert (loaded_tokenizer, loaded_model) == (tokenizer, model)
    assert tokenizer_calls[0][0] == ("/models/mock",)
    assert model_calls[0][0] == ("/models/mock",)
    assert model_calls[0][1]["device_map"] == "auto"


def test_load_model_dispatches_to_vllm(monkeypatch):
    tokenizer = object()
    llm_calls = []

    class FakeLLM:
        def __init__(self, **kwargs):
            llm_calls.append(kwargs)

    monkeypatch.setattr(
        "inference.model.init.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: tokenizer,
    )
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM))

    loaded_tokenizer, loaded_model = load_model(
        SimpleNamespace(
            model_path="/models/mock",
            model_name="mock-model",
            engine="vllm",
            gpus=[0, 1],
            max_token_all=4096,
            gpu_memory_util=0.9,
        )
    )

    assert loaded_tokenizer is tokenizer
    assert isinstance(loaded_model, FakeLLM)
    assert llm_calls == [
        {
            "model": "/models/mock",
            "tensor_parallel_size": 2,
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.9,
        }
    ]
