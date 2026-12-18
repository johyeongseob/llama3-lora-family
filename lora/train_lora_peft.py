"""LoRA with Hugging Face PEFT.

    h = W0 x + (lora_alpha / r) * B A x   W0 frozen (bf16), A and B trained

What is specific to this method:
    1. load the model in bf16
    2. LoraConfig + get_peft_model(): PEFT freezes the base model and wraps the target layers
       (the same thing lora/lora_scratch.py does by hand; tests/test_lora.py checks they match)
    3. save the adapter with save_pretrained() (adapter_model.safetensors + adapter_config.json)
Everything else (data, training loop, measurements) is in common.py.

Run from the repository root:
    # DoRA paper setting (commonsense)
    CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft
    # short check first (2,000 examples, 1 epoch, 100 test examples per task)
    CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft \
        --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
        --output_dir outputs/lora-peft-check
"""

from peft import LoraConfig, get_peft_model

import common


def main():
    args = common.parse_args(method_tag="lora-peft")
    common.set_seed(args.seed)

    # 1. Model in bf16
    model, tokenizer = common.load_model(args)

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
    common.run(model, tokenizer, args, method="LoRA (PEFT)", save_adapter=common.save_peft_adapter)


if __name__ == "__main__":
    main()
