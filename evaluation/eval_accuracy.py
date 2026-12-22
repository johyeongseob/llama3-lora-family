"""Accuracy on the test sets without training: the base model as it is, or a saved PEFT adapter.

Same prompt, generation and answer check as the evaluation at the end of training (common.run),
so the numbers can be put side by side.

Run from the repository root:
    # base Llama-3-8B, no fine-tuning (about 25-35 minutes for all 22,419 test examples)
    CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy
    # a saved PEFT adapter (LoRA PEFT, DoRA)
    CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy --adapter outputs/lora-peft-check/peft_adapter
    # a QLoRA adapter: attach it to the same 4-bit (NF4) base it was trained on
    CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy --load_in_4bit \
        --adapter outputs/qlora-peft-check/peft_adapter

Writes <output_dir>/metrics.json and <output_dir>/predictions/<task>.jsonl.
"""

import argparse
import os

import common
import data
from evaluation.accuracy import add_eval_args, check_eval_tasks, evaluate_accuracy, load_test_sets


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--dataset", default="commonsense", choices=sorted(data.DATASETS))
    p.add_argument("--adapter", default=None, help="PEFT adapter folder (save_pretrained); none: base model")
    p.add_argument("--load_in_4bit", action="store_true",
                   help="load the base model in 4-bit NF4 (common.nf4_config), as for QLoRA")
    add_eval_args(p)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=None,
                   help="default: outputs/base-<dataset> (base-nf4-<dataset> with --load_in_4bit), "
                        "or <adapter's run folder>/eval")
    args = p.parse_args(argv)
    check_eval_tasks(p, args)
    args.no_grad_ckpt = True  # no training here
    if args.output_dir is None:
        if args.adapter:
            args.output_dir = os.path.join(os.path.dirname(os.path.normpath(args.adapter)), "eval")
        else:
            base = "base-nf4" if args.load_in_4bit else "base"
            args.output_dir = os.path.join("outputs", f"{base}-{args.dataset}")
    return args


def main():
    args = parse_args()
    common.set_seed(args.seed)
    dataset = data.get(args.dataset)
    test_sets = load_test_sets(dataset, args)
    if not test_sets:
        raise SystemExit(f"nothing to evaluate: dataset {args.dataset!r} with --eval_tasks {args.eval_tasks!r}")
    print("test sets: " + ", ".join(f"{t} {len(ds)}" for t, ds in test_sets.items()))

    model, tokenizer = common.load_model(args, common.nf4_config() if args.load_in_4bit else None)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    method = f"adapter {args.adapter}" if args.adapter else "base model (no fine-tuning)"
    if args.load_in_4bit:
        method += ", 4-bit NF4 base"
    print(f"[{method}]")

    os.makedirs(args.output_dir, exist_ok=True)
    accuracy = evaluate_accuracy(model, tokenizer, dataset, test_sets, args, "cuda")
    metrics = {"method": method, "model": args.model, "dataset": args.dataset,
               "accuracy": accuracy, "args": vars(args)}
    common.write_json(metrics, os.path.join(args.output_dir, "metrics.json"))
    print(f"saved to {args.output_dir}")


if __name__ == "__main__":
    main()
