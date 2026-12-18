"""Shared training code for every method (LoRA, QLoRA, DoRA).

Each method's script only loads the model and attaches its adapter, then calls run().
Hyperparameters, the training loop, evaluation and measurements live here (the dataset
code lives in data/), so every method is trained and measured under exactly the same conditions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

import data
from data.loader import build_loaders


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
    p.add_argument("--dataset", default="commonsense", choices=sorted(data.DATASETS),
                   help="commonsense: main experiment, alpaca: quick check that training runs")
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
    # accuracy on test sets (datasets that have them, e.g. commonsense)
    p.add_argument("--eval_tasks", default="all", help='"all", "none" or e.g. "boolq,piqa"')
    p.add_argument("--eval_limit", type=int, default=0, help="examples per task (0: whole test set)")
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--eval_max_new_tokens", type=int, default=32)
    # bookkeeping
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=1000, help="also save the adapter every N steps (0: only at the end)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=None, help="default: outputs/<method>-<dataset>-<targets>-r<r>")
    p.set_defaults(**defaults)
    args = p.parse_args(argv)
    # Catch a typo in --eval_tasks now, not after hours of training
    dataset = data.get(args.dataset)
    unknown = [t for t in eval_task_names(dataset, args.eval_tasks) if t not in dataset.TASKS]
    if unknown:
        p.error(f"unknown --eval_tasks {unknown}, choose from {list(dataset.TASKS)}")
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


def eval_task_names(dataset, eval_tasks: str) -> list[str]:
    """Test sets to score: none if the dataset has no test sets (alpaca) or eval_tasks is "none"."""
    if not hasattr(dataset, "TASKS") or eval_tasks == "none":
        return []
    if eval_tasks == "all":
        return list(dataset.TASKS)
    return [t.strip() for t in eval_tasks.split(",") if t.strip()]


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


def load_model(args):
    """Tokenizer + base model in bf16 on the GPU, ready for an adapter (LoRA scratch / PEFT, DoRA).

    Llama 3 is gated: accept the license on Hugging Face and log in first.
    """
    tokenizer = load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = False  # the cache is only for generation; generate() turns it on
    enable_gradient_checkpointing(model, args)
    return model, tokenizer


def save_peft_adapter(model, output_dir) -> str:
    """For PEFT models: adapter_model.safetensors + adapter_config.json in <output_dir>/peft_adapter."""
    path = os.path.join(output_dir, "peft_adapter")
    model.save_pretrained(path)
    return path


def count_parameters(model) -> tuple[int, int]:
    """(trainable, total). For a 4-bit model, total counts packed 4-bit storage, so it looks smaller."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device):
    """Token-weighted mean loss over the tokens that have a label."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        n = (batch["labels"][:, 1:] != -100).sum().item()  # the model shifts labels by one
        total += loss.item() * n
        count += n
    model.train()
    return total / max(count, 1)


@torch.no_grad()
def generate(model, tokenizer, prompts, device, max_new_tokens, batch_size=1):
    """Greedy generation for a list of prompt strings; returns only the new text of each.

    Batches are left-padded so every prompt ends right where generation starts.
    """
    model.eval()
    model.config.use_cache = True
    old_side, tokenizer.padding_side = tokenizer.padding_side, "left"
    outs = []
    for i in range(0, len(prompts), batch_size):
        chunk = [tokenizer.bos_token + p for p in prompts[i:i + batch_size]]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        outs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tokenizer.padding_side = old_side
    model.config.use_cache = False
    model.train()
    return outs


def generate_samples(model, tokenizer, dataset, device, max_new_tokens=128):
    """Answers to the dataset's fixed SAMPLE_PROMPTS, to compare before / after training."""
    prompts = [dataset.build_prompt(ex) for ex in dataset.SAMPLE_PROMPTS]
    responses = generate(model, tokenizer, prompts, device, max_new_tokens)
    return [{"instruction": ex["instruction"], "response": r} for ex, r in zip(dataset.SAMPLE_PROMPTS, responses)]


def load_test_sets(dataset, args) -> dict:
    """{task: test set} for --eval_tasks, cut to --eval_limit. Called before training, so a
    download problem shows up at once instead of after hours of training."""
    test_sets = {}
    for task in eval_task_names(dataset, args.eval_tasks):
        test = dataset.load_test(task)
        if args.eval_limit:
            test = test.select(range(min(args.eval_limit, len(test))))
        test_sets[task] = test
    return test_sets


def evaluate_accuracy(model, tokenizer, dataset, test_sets, args, device):
    """Accuracy on each test set (from load_test_sets). Returns {task: %, "avg": %}.

    Every prediction is written to <output_dir>/predictions/<task>.jsonl for inspection.
    """
    pred_dir = os.path.join(args.output_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    results = {}
    for task, test in test_sets.items():
        start = time.time()
        outputs = generate(model, tokenizer, [dataset.build_prompt(ex) for ex in test], device,
                           args.eval_max_new_tokens, args.eval_batch_size)
        correct = 0
        with open(os.path.join(pred_dir, f"{task}.jsonl"), "w", encoding="utf-8") as f:
            for ex, out in zip(test, outputs):
                pred = dataset.extract_answer(task, out)
                correct += pred == ex["answer"]
                f.write(json.dumps({"answer": ex["answer"], "pred": pred, "output": out}) + "\n")
        results[task] = 100 * correct / len(test)
        print(f"accuracy {task}: {results[task]:.1f}% ({correct}/{len(test)}, {time.time() - start:.0f}s)")
    results["avg"] = sum(results.values()) / len(results)
    print(f"accuracy avg: {results['avg']:.1f}%")
    return results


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
    eval_before = evaluate(model, eval_loader, device)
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

    eval_after = evaluate(model, eval_loader, device)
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
