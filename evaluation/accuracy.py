"""Accuracy on each test set (datasets that have them: TASKS, load_test, extract_answer, e.g. commonsense).

The model writes an answer for every test prompt (greedy, evaluation/generate.py), the dataset picks
the answer word out of it, and it is compared with the gold answer.
"""

import json
import os
import time

import data
from evaluation.generate import generate


def add_eval_args(p):
    """Options shared by the training scripts (common.parse_args) and evaluation/eval_accuracy.py."""
    p.add_argument("--eval_tasks", default="all", help='"all", "none" or e.g. "boolq,piqa"')
    p.add_argument("--eval_limit", type=int, default=0, help="examples per task (0: whole test set)")
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--eval_max_new_tokens", type=int, default=32)


def eval_task_names(dataset, eval_tasks: str) -> list[str]:
    """Test sets to score: none if the dataset has no test sets or eval_tasks is "none"."""
    if not hasattr(dataset, "TASKS") or eval_tasks == "none":
        return []
    if eval_tasks == "all":
        return list(dataset.TASKS)
    return [t.strip() for t in eval_tasks.split(",") if t.strip()]


def check_eval_tasks(p, args):
    """Stop with a usage error if --eval_tasks names a task the dataset does not have."""
    dataset = data.get(args.dataset)
    unknown = [t for t in eval_task_names(dataset, args.eval_tasks) if t not in dataset.TASKS]
    if unknown:
        p.error(f"unknown --eval_tasks {unknown}, choose from {list(dataset.TASKS)}")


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
