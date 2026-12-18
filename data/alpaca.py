"""Alpaca-style instruction data (yahma/alpaca-cleaned): prompt format.

Each example has three fields: instruction, input (may be empty), output.
The model sees

    <BOS>### Instruction:
    {instruction}

    ### Input:            (only when input is not empty)
    {input}

    ### Response:
    {output}<EOS>

Tokenization (and which positions get a loss) is shared by every dataset: data/loader.py.
"""

from datasets import load_dataset

HF_NAME = "yahma/alpaca-cleaned"

PROMPT_WITH_INPUT = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
PROMPT_NO_INPUT = "### Instruction:\n{instruction}\n\n### Response:\n"

# Fixed prompts for the before / after generation samples (samples.json)
SAMPLE_PROMPTS = [
    {"instruction": "Explain what LoRA is in two sentences.", "input": ""},
    {"instruction": "Give three tips for staying focused while studying.", "input": ""},
]


def build_prompt(ex) -> str:
    if ex.get("input"):
        return PROMPT_WITH_INPUT.format(instruction=ex["instruction"], input=ex["input"])
    return PROMPT_NO_INPUT.format(instruction=ex["instruction"])


def load_train():
    return load_dataset(HF_NAME, split="train")
