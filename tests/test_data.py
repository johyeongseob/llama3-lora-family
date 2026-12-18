"""Checks for the dataset code in data/ (CPU, no download).

    python -m pytest tests/ -q
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data  # noqa: E402
from data import alpaca, commonsense, loader  # noqa: E402


class CharTokenizer:
    """Stand-in tokenizer: one token per character, so lengths are easy to predict."""
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 100) for c in text]}


def example(output="Paris.", input_=""):
    return {"instruction": "Capital of France?", "input": input_, "output": output}


def test_dataset_registry():
    assert data.get("alpaca") is alpaca
    assert data.get("commonsense") is commonsense
    with pytest.raises(ValueError):
        data.get("nope")


@pytest.mark.parametrize("module", [alpaca, commonsense])
def test_prompt_with_and_without_input(module):
    no_input = module.build_prompt(example())
    assert "### Input:" not in no_input and no_input.endswith("### Response:\n")
    assert "### Input:\nsome context" in module.build_prompt(example(input_="some context"))


def test_loss_only_on_response():
    """BOS and prompt tokens get label -100, response tokens + EOS keep their ids."""
    tok = CharTokenizer()
    ex = example()
    out = loader.tokenize_fn(alpaca.build_prompt, tok, max_len=10_000)(ex)
    n_prompt = 1 + len(alpaca.build_prompt(ex))  # BOS + prompt characters
    assert out["labels"][:n_prompt] == [-100] * n_prompt
    assert out["labels"][n_prompt:] == out["input_ids"][n_prompt:]
    assert out["input_ids"][-1] == tok.eos_token_id
    assert len(out["labels"][n_prompt:]) == len("Paris.") + 1


def test_train_on_inputs_labels_everything():
    out = loader.tokenize_fn(alpaca.build_prompt, CharTokenizer(), max_len=10_000, train_on_inputs=True)(example())
    assert out["labels"] == out["input_ids"]


def test_truncation_can_remove_the_whole_response():
    tok = CharTokenizer()
    short = loader.tokenize_fn(alpaca.build_prompt, tok, max_len=5)(example())
    assert not loader.has_answer(short)  # dropped by build_loaders()
    assert loader.has_answer(loader.tokenize_fn(alpaca.build_prompt, tok, max_len=10_000)(example()))


def test_collate_pads_right_and_masks():
    batch = [{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [5], "labels": [-100]}]
    out = loader.collate(batch, pad_id=0)
    assert out["input_ids"].tolist() == [[5, 6, 7], [5, 0, 0]]
    assert out["labels"].tolist() == [[-100, 6, 7], [-100, -100, -100]]
    assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert out["input_ids"].dtype == torch.long


def test_split_sizes():
    assert loader.split_sizes(1000, 800, 120) == (800, 120)
    assert loader.split_sizes(1000, -1, 120) == (880, 120)  # -1: everything not used for eval
    with pytest.raises(ValueError):
        loader.split_sizes(1000, 950, 120)


def test_commonsense_has_the_8_paper_tasks():
    assert list(commonsense.TASKS) == ["boolq", "piqa", "social_i_qa", "hellaswag", "winogrande",
                                       "ARC-Easy", "ARC-Challenge", "openbookqa"]


@pytest.mark.parametrize("task,text,expected", [
    ("boolq", "the correct answer is true", "true"),
    ("piqa", "the correct answer is solution2", "solution2"),
    ("hellaswag", "the correct answer is ending3 because ending1 is odd", "ending3"),  # first match wins
    ("winogrande", "the correct answer is option1", "option1"),
    ("ARC-Challenge", "the correct answer is answer4", "answer4"),
    ("boolq", "I am not sure", ""),  # no answer word -> counted as wrong
])
def test_commonsense_extract_answer(task, text, expected):
    assert commonsense.extract_answer(task, text) == expected
