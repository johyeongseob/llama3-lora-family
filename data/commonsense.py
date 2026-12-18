"""Commonsense reasoning (8 tasks), as in the DoRA paper (Table 1) and LLM-Adapters.

Training: commonsense_170k.json = the training sets of the 8 tasks merged (about 170k examples).
Testing:  each task's own test.json, scored by accuracy.

Every example (train and test) has the fields instruction / input / output / answer, e.g.

    instruction: "Please answer the following question with true or false, question: ...
                  Answer format: true/false"
    output:      "the correct answer is true"
    answer:      "true"

The model is trained to write `output`; at test time the first answer word (true / solution2 /
answer3 / ending1 / option2 ...) is picked out of the generated text and compared with `answer`.

Files come from the LLM-Adapters repository, which the DoRA code (NVlabs/DoRA,
commonsense_reasoning/) also uses. datasets.load_dataset("json", ...) downloads them once
into HF_HOME.

Differences from the DoRA code, kept on purpose:
  - The DoRA prompt has stray indentation inside its f-string; here the same text is written
    without it. Train and test use the same prompt in both codebases.
  - Evaluation here is greedy and batched; DoRA uses beam search (4 beams), batch size 1.
"""

import re

from datasets import load_dataset

BASE_URL = "https://raw.githubusercontent.com/AGI-Edgerunners/LLM-Adapters/main"
TRAIN_URL = f"{BASE_URL}/ft-training_set/commonsense_170k.json"

# task -> answer words that can appear in the model output (same patterns as DoRA's extract_answer)
TASKS = {
    "boolq": r"true|false",
    "piqa": r"solution1|solution2",
    "social_i_qa": r"answer1|answer2|answer3|answer4|answer5",
    "hellaswag": r"ending1|ending2|ending3|ending4",
    "winogrande": r"option1|option2",
    "ARC-Easy": r"answer1|answer2|answer3|answer4|answer5",
    "ARC-Challenge": r"answer1|answer2|answer3|answer4|answer5",
    "openbookqa": r"answer1|answer2|answer3|answer4|answer5",
}

PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)

# Fixed prompts for the before / after generation samples (samples.json)
SAMPLE_PROMPTS = [
    {"instruction": "Please answer the following question with true or false, question: is the sun a star?\n\n"
                    "Answer format: true/false", "input": ""},
    {"instruction": "Please choose the correct solution to the question: How do I keep bread fresh?\n\n"
                    "Solution1: Store it in a sealed bag.\n\nSolution2: Leave it open on the counter.\n\n"
                    "Answer format: solution1/solution2", "input": ""},
]


def build_prompt(ex) -> str:
    if ex.get("input"):
        return PROMPT_WITH_INPUT.format(instruction=ex["instruction"], input=ex["input"])
    return PROMPT_NO_INPUT.format(instruction=ex["instruction"])


def load_train():
    return load_dataset("json", data_files=TRAIN_URL, split="train")


def load_test(task: str):
    return load_dataset("json", data_files=f"{BASE_URL}/dataset/{task}/test.json", split="train")


def extract_answer(task: str, text: str) -> str:
    """First answer word in the generated text, or "" if there is none (counted as wrong)."""
    found = re.findall(TASKS[task], text.strip())
    return found[0] if found else ""
