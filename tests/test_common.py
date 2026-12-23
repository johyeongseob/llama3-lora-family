"""Checks for the helpers in common.py (CPU, no download).

    python -m pytest tests/ -q
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402


def test_targets_tag():
    assert common.targets_tag("q_proj,v_proj") == "qv"
    assert common.targets_tag("q_proj,k_proj,v_proj,up_proj,down_proj") == "qkvud"
    assert common.targets_tag("all-linear") == "all"


def test_peft_targets():
    assert common.peft_targets("all-linear") == "all-linear"
    assert common.peft_targets("q_proj, v_proj") == ["q_proj", "v_proj"]


def test_defaults_follow_the_dora_paper_llama3_lora_setting():
    a = common.parse_args("lora-peft", argv=[])
    assert a.dataset == "commonsense"
    assert (a.num_train, a.num_eval, a.max_len, a.train_on_inputs) == (-1, 120, 256, True)
    assert a.targets == "q_proj,k_proj,v_proj,up_proj,down_proj"
    assert (a.r, a.alpha, a.dropout, a.lr) == (32, 64, 0.05, 3e-4)
    assert (a.epochs, a.batch_size * a.grad_accum, a.warmup_steps) == (3, 16, 100)
    assert a.output_dir == os.path.join("outputs", "lora-peft-commonsense-qkvud-r32")


def test_qlora_uses_the_same_defaults_in_its_own_folder():
    a = common.parse_args("qlora-peft", argv=[])
    assert (a.r, a.alpha, a.lr, a.epochs) == (32, 64, 3e-4, 3)
    assert a.output_dir == os.path.join("outputs", "qlora-peft-commonsense-qkvud-r32")


def test_dora_differs_from_lora_only_in_lr_and_folder():
    lora = vars(common.parse_args("lora-peft", argv=[]))
    dora = vars(common.parse_args("dora-peft", argv=[], lr=1e-4))
    assert {k for k in lora if lora[k] != dora[k]} == {"lr", "output_dir"}
    assert dora["lr"] == 1e-4
    assert dora["output_dir"] == os.path.join("outputs", "dora-peft-commonsense-qkvud-r32")


def test_command_line_overrides():
    a = common.parse_args("lora-peft", argv=["--no-train_on_inputs", "--max_len", "512"])
    assert a.train_on_inputs is False and a.max_len == 512


def test_unknown_eval_task_stops_before_training():
    with pytest.raises(SystemExit):
        common.parse_args("lora-peft", argv=["--eval_tasks", "boolQ"])
