"""Dataset code, separate from the training code in common.py.

    alpaca.py        yahma/alpaca-cleaned: prompt format
    commonsense.py   8 commonsense reasoning tasks (DoRA paper): prompt, train / test files, answer check
    loader.py        tokenize (shared), split train / eval, drop truncated examples, batch with padding

Each dataset module provides the same names, so the rest of the code does not care which one
is used:
    build_prompt(example) -> str      prompt text up to "### Response:\n"
    load_train() -> datasets.Dataset  examples with instruction / input / output
    SAMPLE_PROMPTS                    prompts for the before / after generation samples
"""

from data import alpaca, commonsense

DATASETS = {"alpaca": alpaca, "commonsense": commonsense}


def get(name: str):
    """--dataset value -> dataset module."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, choose from {sorted(DATASETS)}")
    return DATASETS[name]
