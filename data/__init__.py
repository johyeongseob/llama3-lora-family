"""Dataset code, separate from the training code in common.py.

    commonsense.py   8 commonsense reasoning tasks (DoRA paper): prompt, train / test files, answer check
    loader.py        tokenize (shared), split train / eval, drop truncated examples, batch with padding

A new dataset is one more module with the same names, added to DATASETS; the rest of the code
does not care which one is used:
    build_prompt(example) -> str      prompt text up to "### Response:\n"
    load_train() -> datasets.Dataset  examples with instruction / input / output
    SAMPLE_PROMPTS                    prompts for the before / after generation samples
and, for accuracy on test sets (optional):
    TASKS, load_test(task), extract_answer(task, text)
"""

from data import commonsense

DATASETS = {"commonsense": commonsense}


def get(name: str):
    """--dataset value -> dataset module."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, choose from {sorted(DATASETS)}")
    return DATASETS[name]
