import sys

import pytest

pytest.importorskip("tiktoken")
pytest.importorskip("openai")

from inference.model.azure import (
    azure_query_single,
    build_chat_completion_batch_body,
    build_response_batch_body,
    default_query_mode_for_model,
    extract_text_from_chat_completion_body,
    extract_text_from_responses_api_output,
    get_azure_price,
    is_reasoning_model,
)
from inference.model.azure_utils import build_messages, parse_custom_id
from inference.model.deepseek import prepare_deepseek_batch_data
from inference.model.provider_common import apply_cot_instruction_transform, get_example_path


def test_provider_common_builds_example_path():
    assert get_example_path("dataset_raw", "task-a", "direct") == (
        "dataset_raw/example/task-a.example.json"
    )
    assert get_example_path("dataset_raw", "task-a", "cot") == (
        "dataset_raw/example_cot/task-a.example.json"
    )
    with pytest.raises(ValueError):
        get_example_path("dataset_raw", "task-a", "directly")


def test_provider_common_applies_cot_transform():
    dataset = [
        {
            "id": "sample-1",
            "instruction": (
                "Return your answer in the following format. DO NOT GIVE ANY EXPLANATION:"
            ),
        }
    ]

    apply_cot_instruction_transform(dataset, "task-a")

    assert "Analysis:" in dataset[0]["instruction"]
    assert "Result:" in dataset[0]["instruction"]


def test_azure_message_order_with_examples():
    messages = build_messages(
        input_data={"instruction": "Instruction", "input": "Current input"},
        examples=[{"input": "Example input", "output": "Example output"}],
    )

    assert messages == [
        {"role": "system", "content": "Instruction"},
        {"role": "user", "content": "Example input"},
        {"role": "assistant", "content": "Example output"},
        {"role": "user", "content": "Current input"},
    ]


def test_azure_batch_body_token_keys():
    chat_body = build_chat_completion_batch_body(
        model_name="gpt-4o",
        messages=[{"role": "user", "content": "hello"}],
        max_token_output=7,
    )
    response_body = build_response_batch_body(
        model_name="gpt-5",
        messages=[{"role": "user", "content": "hello"}],
        max_token_output=11,
    )

    assert chat_body["max_completion_tokens"] == 7
    assert "max_output_tokens" not in chat_body
    assert response_body["max_output_tokens"] == 11
    assert "max_completion_tokens" not in response_body


def test_azure_result_text_extractors():
    chat_body = {"choices": [{"message": {"content": "chat text"}}]}
    response_body = {
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "response text"}],
            }
        ]
    }

    assert extract_text_from_chat_completion_body(chat_body) == "chat text"
    assert extract_text_from_responses_api_output(response_body) == "response text"


def test_azure_model_detection_and_cost_helpers():
    assert is_reasoning_model("gpt-5")
    assert default_query_mode_for_model("gpt-5") == "response"
    assert default_query_mode_for_model("gpt-4o") == "chat"
    assert get_azure_price("gpt-4o") == (2.5, 10.0)
    assert get_azure_price("gpt-4o-batch", flag_batch=True) == (1.25, 5.0)


def test_parse_custom_id():
    assert parse_custom_id("task|model|direct-5-shot|test|sample-1") == (
        "task",
        "model",
        "direct-5-shot",
        "test",
        "sample-1",
    )
    assert parse_custom_id("bad") is None


class _FakeResponse:
    def __init__(self, body):
        self.body = body

    def model_dump(self):
        return self.body


def test_azure_single_chat_query_dispatch_without_network():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return _FakeResponse(
            {"choices": [{"message": {"content": "chat response"}}]}
        )

    client = type(
        "FakeAzureClient",
        (),
        {
            "chat": type(
                "Chat",
                (),
                {"completions": type("Completions", (), {"create": staticmethod(create)})()},
            )()
        },
    )()

    result = azure_query_single(
        client=client,
        input={"instruction": "Classify.", "input": "Clinical text."},
        model_name="gpt-4o",
        mode="chat",
        max_token_output=32,
    )

    assert result["output"]["text"] == "chat response"
    assert result["params"]["mode"] == "chat"
    assert calls[0]["model"] == "gpt-4o"
    assert calls[0]["max_completion_tokens"] == 32
    assert calls[0]["messages"][-1] == {
        "role": "user",
        "content": "Clinical text.",
    }


def test_azure_single_responses_query_dispatch_without_network():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return _FakeResponse(
            {
                "object": "response",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "reasoning response"}
                        ],
                    }
                ],
            }
        )

    client = type(
        "FakeAzureClient",
        (),
        {
            "responses": type(
                "Responses",
                (),
                {"create": staticmethod(create)},
            )()
        },
    )()

    result = azure_query_single(
        client=client,
        input="Clinical question.",
        model_name="gpt-5",
        mode="response",
        max_token_output=64,
    )

    assert result["output"]["text"] == "reasoning response"
    assert result["params"]["mode"] == "response"
    assert calls[0]["model"] == "gpt-5"
    assert calls[0]["max_output_tokens"] == 64


def test_deepseek_batch_payload_uses_public_tokenizer_fallback(monkeypatch):
    dataset = [
        {
            "id": "sample-1",
            "split": "test",
            "language": "en",
            "instruction": "Classify the clinical text.",
            "input": "Clinical text.",
        }
    ]

    monkeypatch.setitem(sys.modules, "deepseek_tokenizer", None)
    with pytest.warns(RuntimeWarning, match="approximate DeepSeek"):
        payload = prepare_deepseek_batch_data(
            task_name="task-a",
            model_name="deepseek-chat",
            prompt_mode="direct",
            split="test",
            list_dict_data=dataset,
        )

    assert payload == [
        {
            "request": {
                "id": "task-a|deepseek-chat|direct|test|sample-1",
                "contents": [
                    {"role": "system", "text": "Classify the clinical text."},
                    {"role": "user", "text": "Clinical text."},
                ],
            }
        }
    ]
