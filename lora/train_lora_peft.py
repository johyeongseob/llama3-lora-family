"""LoRA with Hugging Face PEFT.

    h = W0 x + (lora_alpha / r) * B A x   W0 frozen (bf16), A and B trained

What is specific to this method:
    1. load the model in bf16
    2. LoraConfig + get_peft_model(): PEFT freezes the base model and wraps the target layers
       (the same thing lora/lora.py does by hand; tests/test_lora.py checks they match)
    3. save the adapter with save_pretrained() (adapter_model.safetensors + adapter_config.json)
Everything else (data, training loop, measurements) is in common.py.

Run from the repository root:
    CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft --quick   # short check
    CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft           # DoRA paper setting (commonsense)
"""

import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

import common


def save_adapter(model, output_dir):
    path = os.path.join(output_dir, "peft_adapter")
    model.save_pretrained(path)
    return path


def main():
    args = common.parse_args(method_tag="lora-peft")
    common.set_seed(args.seed)

    # 1. Model in bf16 (Llama 3 is gated: accept the license on Hugging Face and log in first)
    tokenizer = common.load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = False
    common.enable_gradient_checkpointing(model, args)

    # 2. LoRA via PEFT
    config = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=common.peft_targets(args.targets),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    # 3. Train, measure, save
    common.run(model, tokenizer, args, method="LoRA (PEFT)", save_adapter=save_adapter)


if __name__ == "__main__":
    main()
