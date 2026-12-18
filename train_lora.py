"""Fine-tune Llama 3 8B with LoRA, using either the from-scratch implementation (lora.py)
or Hugging Face PEFT. Data, hyperparameters and the training loop are identical, so the
two runs can be compared directly.

Example (single L40S 48GB):
    python train_lora.py --impl scratch --targets q_proj,v_proj --output_dir outputs/scratch-qv-r16
    python train_lora.py --impl peft    --targets q_proj,v_proj --output_dir outputs/peft-qv-r16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from lora import count_parameters, inject_lora, save_lora

PROMPT_WITH_INPUT = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
PROMPT_NO_INPUT = "### Instruction:\n{instruction}\n\n### Response:\n"
SAMPLE_PROMPTS = [
    {"instruction": "Explain what LoRA is in two sentences.", "input": ""},
    {"instruction": "Give three tips for staying focused while studying.", "input": ""},
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["scratch", "peft"], default="scratch", help="LoRA implementation")
    p.add_argument("--model", default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--dataset", default="yahma/alpaca-cleaned")
    p.add_argument("--num_train", type=int, default=2000)
    p.add_argument("--num_eval", type=int, default=200)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--targets", default="q_proj,v_proj", help='e.g. "q_proj,v_proj" or "all-linear"')
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default="outputs/scratch-qv-r16")
    p.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_prompt(ex) -> str:
    if ex.get("input"):
        return PROMPT_WITH_INPUT.format(instruction=ex["instruction"], input=ex["input"])
    return PROMPT_NO_INPUT.format(instruction=ex["instruction"])


def tokenize_fn(tokenizer, max_len):
    def fn(ex):
        prompt_ids = tokenizer(build_prompt(ex), add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(ex["output"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        ids = [tokenizer.bos_token_id] + prompt_ids + answer_ids
        labels = [-100] * (1 + len(prompt_ids)) + answer_ids  # loss only on the response
        return {"input_ids": ids[:max_len], "labels": labels[:max_len]}
    return fn


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        labels[i, :L] = torch.tensor(b["labels"])
        mask[i, :L] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        n = (batch["labels"] != -100).sum().item()
        total += loss.item() * n
        count += n
    model.train()
    return total / max(count, 1)


@torch.no_grad()
def generate_samples(model, tokenizer, device, max_new_tokens=128):
    model.eval()
    model.config.use_cache = True
    outs = []
    for ex in SAMPLE_PROMPTS:
        enc = tokenizer(tokenizer.bos_token + build_prompt(ex), return_tensors="pt", add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        outs.append({"instruction": ex["instruction"], "response": tokenizer.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)})
    model.config.use_cache = False
    model.train()
    return outs


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda"

    # 1. Model and tokenizer (Llama 3 is gated: accept the license on Hugging Face and run `huggingface-cli login` first)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
    model.config.use_cache = False

    # 2. LoRA: freeze W0, add B A to the target layers
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if args.impl == "scratch":
        wrapped = inject_lora(model, args.targets, r=args.r, alpha=args.alpha, dropout=args.dropout)
        print(f"[scratch] wrapped {len(wrapped)} layers, e.g. {wrapped[:2]}")
    else:
        from peft import LoraConfig, get_peft_model
        targets = "all-linear" if args.targets == "all-linear" else [t.strip() for t in args.targets.split(",")]
        config = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                            target_modules=targets, task_type="CAUSAL_LM")
        model = get_peft_model(model, config)
        print("[peft]", end=" ")
        model.print_trainable_parameters()
    trainable, total = count_parameters(model)
    print(f"trainable {trainable:,} / total {total:,} ({100 * trainable / total:.3f}%)")

    # 3. Data
    ds = load_dataset(args.dataset, split="train").shuffle(seed=args.seed)
    ds = ds.select(range(args.num_train + args.num_eval))
    ds = ds.map(tokenize_fn(tokenizer, args.max_len), remove_columns=ds.column_names)
    train_ds = ds.select(range(args.num_train))
    eval_ds = ds.select(range(args.num_train, args.num_train + args.num_eval))
    pad = tokenizer.pad_token_id
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate(b, pad))
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, collate_fn=lambda b: collate(b, pad))

    # 4. Optimizer only over B and A
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)

    samples_before = generate_samples(model, tokenizer, device)
    eval_before = evaluate(model, eval_loader, device)
    print(f"eval loss before: {eval_before:.4f}")

    # 5. Train
    torch.cuda.reset_peak_memory_stats()
    model.train()
    start, step, running = time.time(), 0, 0.0
    for epoch in range(args.epochs):
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running += loss.item()
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    mem = torch.cuda.max_memory_allocated() / 2**30
                    print(f"epoch {epoch} step {step}/{steps} loss {running / args.log_every:.4f} lr {scheduler.get_last_lr()[0]:.2e} peak {mem:.1f}GB")
                    running = 0.0
    train_time = time.time() - start
    peak_gb = torch.cuda.max_memory_allocated() / 2**30

    eval_after = evaluate(model, eval_loader, device)
    samples_after = generate_samples(model, tokenizer, device)
    print(f"eval loss after: {eval_after:.4f}")

    # 6. Save only the adapter, plus the numbers for the comparison table
    if args.impl == "scratch":
        adapter_path = os.path.join(args.output_dir, "lora_adapter.pt")
        save_lora(model, adapter_path)
        adapter_bytes = os.path.getsize(adapter_path)
    else:
        adapter_dir = os.path.join(args.output_dir, "peft_adapter")
        model.save_pretrained(adapter_dir)
        adapter_bytes = sum(os.path.getsize(os.path.join(adapter_dir, f)) for f in os.listdir(adapter_dir))
    metrics = {
        "method": "LoRA (from scratch)" if args.impl == "scratch" else "LoRA (PEFT)",
        "impl": args.impl,
        "model": args.model,
        "targets": args.targets,
        "r": args.r,
        "alpha": args.alpha,
        "trainable_params": trainable,
        "trainable_pct": 100 * trainable / total,
        "eval_loss_before": eval_before,
        "eval_loss_after": eval_after,
        "train_time_sec": train_time,
        "peak_memory_gb": peak_gb,
        "adapter_mb": adapter_bytes / 2**20,
        "args": vars(args),
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.output_dir, "samples.json"), "w") as f:
        json.dump({"before": samples_before, "after": samples_after}, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in metrics.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
