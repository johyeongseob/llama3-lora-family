"""QLoRA with Hugging Face PEFT + bitsandbytes (Dettmers et al., 2023).

    h = dequant(W0_nf4) x + (lora_alpha / r) * B A x   W0 frozen in 4-bit, A and B trained (fp32)

What is specific to this method (everything else is the same as lora/train_lora_peft.py):
    1. load the base model in 4-bit: common.nf4_config() = NF4 + double quantization, bf16 compute.
       The linear layers' weights take ~5.5 GB instead of ~16 GB; in every forward / backward
       they are unpacked to bf16 just for the matmul, which makes each step slower.
    2. LoraConfig + get_peft_model(): the same adapter as LoRA, attached to the 4-bit layers
    3. save the adapter with save_pretrained(); it belongs to the 4-bit base model, so evaluate it
       with evaluation/eval_accuracy.py --load_in_4bit
Same AdamW as LoRA (not the paper's paged 8-bit AdamW), so the only difference is the 4-bit base.
prepare_model_for_kbit_training() is not used: it would also cast norms, embeddings and lm_head
to fp32. Its other steps (freeze the base, gradient checkpointing, input grads) are done anyway.

Run from the repository root:
    # DoRA paper LoRA setting (commonsense), with a 4-bit base
    CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_peft
    # short check first (2,000 examples, 1 epoch, 100 test examples per task)
    CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_peft \
        --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
        --output_dir outputs/qlora-peft-check
"""

from peft import LoraConfig, get_peft_model

import common


def main():
    args = common.parse_args(method_tag="qlora-peft")
    common.set_seed(args.seed)

    # 1. Model in 4-bit (NF4)
    model, tokenizer = common.load_model(args, quantization_config=common.nf4_config())

    # 2. LoRA via PEFT, on the 4-bit linear layers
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
    common.run(model, tokenizer, args, method="QLoRA (PEFT)", save_adapter=common.save_peft_adapter)


if __name__ == "__main__":
    main()
