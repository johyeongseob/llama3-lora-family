"""DoRA with the from-scratch implementation (dora/dora_scratch.py), no PEFT.

    V' = W0 + (alpha / r) * B A
    h  = m * V' / ||V'|| x             W0 frozen (bf16); A, B and the magnitude m trained (fp32)

What is specific to this method:
    1. learning rate 1e-4, the official setting for LLaMA3-8B DoRA (as in dora/train_dora_peft.py)
    2. inject_dora(): freeze everything, wrap the target nn.Linear layers with DoRALinear
    3. save only A, B and m (dora_adapter.pt)
Everything else (data, training loop, measurements) is in common.py.

Run from the repository root:
    # DoRA paper setting (commonsense, LLaMA3-8B DoRA: average 85.2)
    CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_scratch
    # short check first (2,000 examples, 1 epoch, 100 test examples per task)
    CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_scratch \
        --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
        --output_dir outputs/dora-scratch-check
"""

import os

import common
from dora.dora_scratch import inject_dora, save_dora


def save_adapter(model, output_dir):
    path = os.path.join(output_dir, "dora_adapter.pt")
    save_dora(model, path)
    return path


def main():
    args = common.parse_args(method_tag="dora-scratch", lr=1e-4)
    common.set_seed(args.seed)

    # 1. Model in bf16
    model, tokenizer = common.load_model(args)

    # 2. DoRA: freeze W0, add B A and the magnitude m to the target layers
    wrapped = inject_dora(model, args.targets, r=args.r, alpha=args.alpha, dropout=args.dropout)
    print(f"wrapped {len(wrapped)} layers, e.g. {wrapped[:2]}")

    # 3. Train, measure, save
    common.run(model, tokenizer, args, method="DoRA (scratch)", save_adapter=save_adapter)


if __name__ == "__main__":
    main()
