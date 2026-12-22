"""Checks for evaluation/ (CPU, no download).

    python -m pytest tests/ -q
"""

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import commonsense  # noqa: E402
from evaluation import eval_accuracy  # noqa: E402
from evaluation.accuracy import eval_task_names  # noqa: E402


def test_eval_task_names():
    assert eval_task_names(commonsense, "all") == list(commonsense.TASKS)
    assert eval_task_names(commonsense, "boolq, piqa") == ["boolq", "piqa"]
    assert eval_task_names(commonsense, "none") == []
    assert eval_task_names(types.SimpleNamespace(), "all") == []  # a dataset without test sets


def test_eval_script_scores_the_base_model_by_default():
    a = eval_accuracy.parse_args([])
    assert a.adapter is None and a.eval_tasks == "all" and a.eval_limit == 0
    assert a.output_dir == os.path.join("outputs", "base-commonsense")


def test_eval_script_puts_adapter_results_next_to_the_adapter():
    a = eval_accuracy.parse_args(["--adapter", "outputs/lora-peft-check/peft_adapter/"])
    assert a.output_dir == os.path.join("outputs", "lora-peft-check", "eval")


def test_eval_script_4bit_base_gets_its_own_folder():
    a = eval_accuracy.parse_args(["--load_in_4bit"])
    assert a.load_in_4bit and a.output_dir == os.path.join("outputs", "base-nf4-commonsense")
    a = eval_accuracy.parse_args(["--load_in_4bit", "--adapter", "outputs/qlora-peft-check/peft_adapter"])
    assert a.output_dir == os.path.join("outputs", "qlora-peft-check", "eval")


def test_eval_script_rejects_unknown_task():
    with pytest.raises(SystemExit):
        eval_accuracy.parse_args(["--eval_tasks", "boolQ"])
