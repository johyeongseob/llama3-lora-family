"""QLoRA with the from-scratch implementation (qlora/qlora_scratch.py), no PEFT and no bitsandbytes.

    h = dequant(W0_nf4) x + (alpha / r) * B A x   W0 frozen in 4-bit, A and B trained (fp32)

What is specific to this method:
    1. load the model in bf16, then quantize_model(): every linear layer except lm_head in NF4 with
       double quantization (the same layers as qlora/train_qlora_peft.py)
    2. inject_lora(): the same adapter as LoRA from scratch, attached to the 4-bit layers
    3. save only A and B (lora_adapter.pt); they belong to the 4-bit base model
Same AdamW as LoRA (not the paper's paged optimizer), so the only difference is the 4-bit base.
Everything else (data, training loop, measurements) is in common.py.

Run from the repository root:
    # DoRA paper LoRA setting (commonsense), with a 4-bit base
    CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_scratch
    # short check first (2,000 examples, 1 epoch, 100 test examples per task)
    CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_scratch \
        --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
        --output_dir outputs/qlora-scratch-check
"""

import os

import torch

import common
from lora.lora_scratch import inject_lora, save_lora
from qlora.qlora_scratch import quantize_model


def save_adapter(model, output_dir):
    path = os.path.join(output_dir, "lora_adapter.pt")
    save_lora(model, path)
    return path


def main():
    args = common.parse_args(method_tag="qlora-scratch")
    common.set_seed(args.seed)

    # 1. Model in bf16, then its linear layers in 4-bit (NF4)
    model, tokenizer = common.load_model(args)
    before = torch.cuda.memory_allocated() / 2**30
    count = quantize_model(model)
    print(f"quantized {count} layers to NF4: {before:.1f}GB -> {torch.cuda.memory_allocated() / 2**30:.1f}GB")

    # 2. LoRA: freeze W0, add B A next to the target layers
    wrapped = inject_lora(model, args.targets, r=args.r, alpha=args.alpha, dropout=args.dropout)
    print(f"wrapped {len(wrapped)} layers, e.g. {wrapped[:2]}")

    # 3. Train, measure, save
    common.run(model, tokenizer, args, method="QLoRA (scratch)", save_adapter=save_adapter)


if __name__ == "__main__":
    main()
