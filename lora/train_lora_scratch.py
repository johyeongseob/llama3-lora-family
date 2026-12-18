"""LoRA with the from-scratch implementation (lora/lora_scratch.py), no PEFT.

    h = W0 x + (alpha / r) * B A x        W0 frozen (bf16), A and B trained (fp32)

What is specific to this method:
    1. load the model in bf16
    2. inject_lora(): freeze everything, wrap the target nn.Linear layers with LoRALinear
    3. save only A and B (lora_adapter.pt)
Everything else (data, training loop, measurements) is in common.py.

Run from the repository root:
    # DoRA paper setting (commonsense)
    CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_scratch
    # short check first (2,000 examples, 1 epoch, 100 test examples per task)
    CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_scratch \
        --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
        --output_dir outputs/lora-scratch-check
"""

import os

import common
from lora.lora_scratch import inject_lora, save_lora


def save_adapter(model, output_dir):
    path = os.path.join(output_dir, "lora_adapter.pt")
    save_lora(model, path)
    return path


def main():
    args = common.parse_args(method_tag="lora-scratch")
    common.set_seed(args.seed)

    # 1. Model in bf16
    model, tokenizer = common.load_model(args)

    # 2. LoRA: freeze W0, add B A next to the target layers
    wrapped = inject_lora(model, args.targets, r=args.r, alpha=args.alpha, dropout=args.dropout)
    print(f"wrapped {len(wrapped)} layers, e.g. {wrapped[:2]}")

    # 3. Train, measure, save
    common.run(model, tokenizer, args, method="LoRA (scratch)", save_adapter=save_adapter)


if __name__ == "__main__":
    main()
