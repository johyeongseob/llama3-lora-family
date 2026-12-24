"""Shared training code for every method (LoRA, QLoRA, DoRA).

Each method's script only loads the model and attaches its adapter, then calls run().
Hyperparameters, model loading, the training loop and measurements live here; the dataset code
lives in data/ and the evaluation code in evaluation/. So every method is trained and measured
under exactly the same conditions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup

import data
from data.loader import build_loaders
from evaluation.accuracy import add_eval_args, check_eval_tasks, evaluate_accuracy, load_test_sets
from evaluation.generate import generate_samples
from evaluation.loss import eval_loss


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args(method_tag: str, argv=None, **defaults):
    """Common arguments. Defaults follow the DoRA paper's LLaMA3-8B LoRA setting on commonsense
    reasoning (NVlabs/DoRA commonsense_reasoning: r=32, alpha=64, lr=3e-4, q/k/v/up/down,
    batch 16, 3 epochs, 100 warmup steps, cutoff 256, 120 validation examples, loss on the prompt too).

    method_tag: names the default output folder, e.g. "lora-peft"
    defaults:   per-method overrides, e.g. parse_args("dora-peft", lr=1e-4)
    """
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Meta-Llama-3-8B")
    # data
    p.add_argument("--dataset", default="commonsense", choices=sorted(data.DATASETS))
    p.add_argument("--num_train", type=int, default=-1, help="-1: every example not used for eval")
    p.add_argument("--num_eval", type=int, default=120, help="held out from the training file, for eval loss")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--train_on_inputs", action=argparse.BooleanOptionalAction, default=True,
                   help="loss on the prompt too, as in DoRA / LLM-Adapters (--no-train_on_inputs: response only)")
    # adapter
    p.add_argument("--targets", default="q_proj,k_proj,v_proj,up_proj,down_proj",
                   help='e.g. "q_proj,v_proj" or "all-linear"')
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--alpha", type=float, default=64)
    p.add_argument("--dropout", type=float, default=0.05)
    # optimization
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing")
    add_eval_args(p)
    # bookkeeping
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=1000, help="also save the adapter every N steps (0: only at the end)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=None, help="default: outputs/<method>-<dataset>-<targets>-r<r>")
    p.set_defaults(**defaults)
    args = p.parse_args(argv)
    check_eval_tasks(p, args)  # catch a typo now, not after hours of training
    if args.output_dir is None:
        name = f"{method_tag}-{args.dataset}-{targets_tag(args.targets)}-r{args.r}"
        args.output_dir = os.path.join("outputs", name)
    return args


def targets_tag(targets: str) -> str:
    """"q_proj,v_proj" -> "qv", "all-linear" -> "all"."""
    if targets == "all-linear":
        return "all"
    return "".join(t.strip().replace("_proj", "")[0] for t in targets.split(",") if t.strip())


def peft_targets(targets: str):
    """PEFT takes "all-linear" as a string, otherwise a list of module names."""
    return "all-linear" if targets == "all-linear" else [t.strip() for t in targets.split(",") if t.strip()]


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:  # Llama 3 has no pad token
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def enable_gradient_checkpointing(model, args):
    """Recompute activations in backward instead of storing them: less memory, ~30% slower.

    enable_input_require_grads() is needed because every base weight is frozen: without it
    the checkpointed blocks would see inputs with no grad and the adapters would get none.
    """
    if args.no_grad_ckpt:
        return
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()


def nf4_config() -> BitsAndBytesConfig:
    """QLoRA paper setting: base weights stored as 4-bit NormalFloat, the quantization constants
    quantized again (double quantization), and every matmul done in bf16 after unpacking."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_model(args, quantization_config=None):
    """Tokenizer + base model on the GPU, ready for an adapter (LoRA scratch / PEFT, QLoRA, DoRA).

    quantization_config: None for bf16 weights; nf4_config() for QLoRA (linear layers in 4-bit,
    the rest - embeddings, norms, lm_head - stays bf16).
    Llama 3 is gated: accept the license on Hugging Face and log in first.
    """
    tokenizer = load_tokenizer(args.model)
    # use_kernels=False: transformers 5 otherwise swaps in Triton kernels downloaded from the Hub
    # (RMSNorm, rotary, ...). Plain PyTorch ops keep every method on the same, reproducible code.
    if quantization_config is None:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    else:
        # a 4-bit model cannot be moved with .to(): it is quantized while being placed on the GPU
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, use_kernels=False,
            quantization_config=quantization_config, device_map={"": torch.cuda.current_device()})
    model.config.use_cache = False  # the cache is only for generation; generate() turns it on
    # generation_config.json sets max_length=4096; with our max_new_tokens every generate() call
    # would log "Both max_new_tokens and max_length seem to have been set". Length comes from max_new_tokens.
    model.generation_config.max_length = None
    enable_gradient_checkpointing(model, args)
    return model, tokenizer


def save_peft_adapter(model, output_dir) -> str:
    """For PEFT models: adapter_model.safetensors + adapter_config.json in <output_dir>/peft_adapter."""
    path = os.path.join(output_dir, "peft_adapter")
    model.save_pretrained(path)
    return path


def num_weights(p) -> int:
    """Number of weights in a parameter. 4-bit weights are stored packed, two per byte (bitsandbytes:
    Params4bit; qlora/qlora_scratch.py: uint8), so numel() of the storage would count only half of them."""
    if p.__class__.__name__ == "Params4bit" or p.dtype == torch.uint8:
        return p.numel() * p.element_size() * 2
    return p.numel()


def count_parameters(model) -> tuple[int, int]:
    """(trainable, total), with 4-bit weights counted as weights (same total as the bf16 model)."""
    trainable = sum(num_weights(p) for p in model.parameters() if p.requires_grad)
    total = sum(num_weights(p) for p in model.parameters())
    return trainable, total


# ---------------------------------------------------------------------------
# Train, measure, save
# ---------------------------------------------------------------------------

def run(model, tokenizer, args, method: str, save_adapter):
    """Train the adapter and write metrics.json / samples.json (and accuracy, if the dataset has test sets).

    model:        base model with the adapter already attached (only adapter params require grad)
    method:       label for the comparison table, e.g. "LoRA (PEFT)"
    save_adapter: function(model, output_dir) -> path of the saved adapter (file or folder)
    """
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda"
    dataset = data.get(args.dataset)

    trainable, total = count_parameters(model)
    print(f"[{method}] trainable {trainable:,} / total {total:,} ({100 * trainable / total:.3f}%)")

    train_loader, eval_loader = build_loaders(tokenizer, args)
    test_sets = load_test_sets(dataset, args)
    if test_sets:
        print("test sets: " + ", ".join(f"{t} {len(ds)}" for t, ds in test_sets.items()))

    # Optimizer only over the adapter parameters
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup = min(args.warmup_steps, steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    print(f"optimizer steps {steps} (warmup {warmup}), effective batch {args.batch_size * args.grad_accum}")

    samples_before = generate_samples(model, tokenizer, dataset, device)
    eval_before = eval_loss(model, eval_loader, device)
    print(f"eval loss before: {eval_before:.4f}")

    # Train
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
                    elapsed = time.time() - start
                    eta = elapsed / step * (steps - step)
                    print(f"epoch {epoch} step {step}/{steps} loss {running / args.log_every:.4f} "
                          f"lr {scheduler.get_last_lr()[0]:.2e} peak {mem:.1f}GB "
                          f"elapsed {elapsed / 60:.0f}m eta {eta / 60:.0f}m")
                    running = 0.0
                if args.save_every and step % args.save_every == 0:
                    save_adapter(model, args.output_dir)
                    print(f"saved adapter at step {step}")
    train_time = time.time() - start
    peak_gb = torch.cuda.max_memory_allocated() / 2**30

    eval_after = eval_loss(model, eval_loader, device)
    samples_after = generate_samples(model, tokenizer, dataset, device)
    print(f"eval loss after: {eval_after:.4f}")

    # Save the adapter and the numbers first, so a failure in the accuracy run loses nothing
    adapter_path = save_adapter(model, args.output_dir)
    metrics = {
        "method": method,
        "model": args.model,
        "dataset": args.dataset,
        "targets": args.targets,
        "r": args.r,
        "alpha": args.alpha,
        "trainable_params": trainable,
        "trainable_pct": 100 * trainable / total,
        "eval_loss_before": eval_before,
        "eval_loss_after": eval_after,
        "train_time_sec": train_time,
        "peak_memory_gb": peak_gb,
        "adapter_mb": path_size(adapter_path) / 2**20,
        "args": vars(args),
    }
    write_json(metrics, os.path.join(args.output_dir, "metrics.json"))
    write_json({"before": samples_before, "after": samples_after}, os.path.join(args.output_dir, "samples.json"))

    if test_sets:
        metrics["accuracy"] = evaluate_accuracy(model, tokenizer, dataset, test_sets, args, device)
        write_json(metrics, os.path.join(args.output_dir, "metrics.json"))

    print(json.dumps({k: v for k, v in metrics.items() if k != "args"}, indent=2))
    return metrics


def write_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def path_size(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files)
