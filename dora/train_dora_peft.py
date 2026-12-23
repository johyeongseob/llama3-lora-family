"""DoRA with Hugging Face PEFT (Liu et al., 2024).

    V' = W0 + (lora_alpha / r) * B A
    h  = m * V' / ||V'|| x             W0 frozen (bf16); A, B and the magnitude m trained (fp32)

||V'|| and m have one value per output feature (per row of the PyTorch weight), and m starts at ||W0||,
so training starts from the base model, like LoRA.

What is specific to this method (everything else is the same as lora/train_lora_peft.py):
    1. learning rate 1e-4, the official setting for LLaMA3-8B DoRA
       (NVlabs/DoRA commonsense_reasoning/llama3_8B_DoRA.sh; LoRA uses 3e-4)
    2. LoraConfig(use_dora=True). PEFT computes the same thing as the official code (dora_simple=True):
       ||V'|| is treated as a constant in backward (paper section 4.3), and dropout is applied
       to the input of everything DoRA adds on top of W0 x
    3. init_magnitude(): m recomputed in fp32 (see below)
Each forward builds V' and its norm for every target layer, and with dropout runs W0 a second
time in fp32, so a step is clearly slower than LoRA.

Run from the repository root:
    # DoRA paper setting (commonsense, LLaMA3-8B DoRA: average 85.2)
    CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_peft
    # short check first (2,000 examples, 1 epoch, 100 test examples per task)
    CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_peft \
        --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
        --output_dir outputs/dora-peft-check
"""

import torch
from peft import LoraConfig, get_peft_model

import common


@torch.no_grad()
def init_magnitude(model) -> int:
    """Set every DoRA magnitude to ||W0|| computed in fp32; returns the number of DoRA layers.

    PEFT computes it in the base model's dtype. In bf16 that rounds m by up to ~0.4%, while the
    norm in forward is fp32, so m / ||W0|| would not be 1 and the model would not start as W0.
    Call it right after get_peft_model(), while B = 0. For bf16 / fp32 base weights, not 4-bit.
    """
    count = 0
    for module in model.modules():
        for dora_layer in getattr(module, "lora_magnitude_vector", {}).values():
            weight = module.get_base_layer().weight.float()
            dora_layer.weight.data = torch.linalg.norm(weight, dim=1)
            count += 1
    return count


def main():
    args = common.parse_args(method_tag="dora-peft", lr=1e-4)
    common.set_seed(args.seed)

    # 1. Model in bf16
    model, tokenizer = common.load_model(args)

    # 2. DoRA via PEFT: the LoRA config + use_dora
    config = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=common.peft_targets(args.targets),
        use_dora=True,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    print(f"DoRA layers: {init_magnitude(model)}")
    model.print_trainable_parameters()

    # 3. Train, measure, save
    common.run(model, tokenizer, args, method="DoRA (PEFT)", save_adapter=common.save_peft_adapter)


if __name__ == "__main__":
    main()
