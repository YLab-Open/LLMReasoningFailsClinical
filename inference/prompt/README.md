# Prompt Variants

This directory records five paired direct-answer and explicit-reasoning (ER)
prompt formulations used for prompt-wording robustness experiments. ER is
implemented with chain-of-thought (CoT)-style instructions in this study.

The wording, capitalization, punctuation, and variant ordering below are
preserved. Prompt 1 is the primary formulation; Prompts 2–5 are robustness
variants.

## What These Strings Represent

Each string is a response-format instruction appended to a task-specific
instruction and clinical input. It is not a complete task prompt by itself.
Direct-answer and ER conditions keep the task, input, and required final-answer
format matched and change whether a rationale is externalized:

```text
Direct system instruction:
{task_instruction}
{direct_answer_instruction}
{final_answer_format}

Explicit-reasoning system instruction:
{task_instruction}
{explicit_reasoning_instruction}
Analysis:
...
Result:
{final_answer_format}

User message in both conditions:
{clinical_input}
```

Only the extracted final answer is used for task scoring. The generated
`Analysis` is retained for secondary reasoning-trace analyses. A direct-answer
prompt does not imply that the model performs no latent internal reasoning.

## Prompt Formulations

### Prompt 1 — primary

Direct-answer:

> Return your answer in the following format. DO NOT GIVE ANY EXPLANATION:

Explicit reasoning:

> Solve it in a step-by-step fashion, return your answer in the following format, PROVIDE DETAILED ANALYSIS BEFORE THE RESULT:

### Prompt 2

Direct-answer:

> Provide only the final answer in the format below. Do not include any reasoning or explanation.

Explicit reasoning:

> Reason through this task step by step like a clinical expert, then return your final answer in the given format:

### Prompt 3

Direct-answer:

> Output your answer strictly using the following format. Explanations are not allowed.

Explicit reasoning:

> Let's use step by step inductive reasoning, given the clinical nature of the task. Return your final answer in the following format:

### Prompt 4

Direct-answer:

> Respond using the exact format specified. Do not add any additional commentary.

Explicit reasoning:

> Determine the answer to the task given the clinical context in a step by step fashion. Give your final answer in the format below:

### Prompt 5

Direct-answer:

> Return the final answer exactly as outlined below without providing any justification or reasoning.

Explicit reasoning:

> Let's break the task into multiple steps and reason step by step as a clinician would. Then, provide your final answer in the specified format:

## Structured Data

`prompt_variants.json` contains the same formulations and shared assembly
metadata in a machine-readable format:

```python
import json
from pathlib import Path

data = json.loads(Path("inference/prompt/prompt_variants.json").read_text())
primary = next(item for item in data["prompt_variants"] if item["is_primary"])
print(primary["explicit_reasoning"])
```

## Runtime Relationship

The runtime names the two conditions `direct` and `cot`. Prompt conversion is
implemented in `inference/dataset/config.py`, using the same variant ordering and exact
wording recorded here. The experiment utilities in
`experiment/prompt_variants/` can create one matched task-data copy per variant.
