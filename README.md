# llama3-lora-family

LoRA, QLoRA and DoRA on Llama 3 8B, each implemented from scratch and with Hugging Face PEFT: implementation, memory and accuracy comparison.

| Method | Implementation (from scratch) | Train: from scratch | Train: Hugging Face PEFT |
|---|---|---|---|
| **LoRA** | [`lora_scratch.py`](lora/lora_scratch.py) | [`train_lora_scratch.py`](lora/train_lora_scratch.py) | [`train_lora_peft.py`](lora/train_lora_peft.py) |
| **QLoRA** | [`qlora_scratch.py`](qlora/qlora_scratch.py) | [`train_qlora_scratch.py`](qlora/train_qlora_scratch.py) | [`train_qlora_peft.py`](qlora/train_qlora_peft.py) |
| **DoRA** | [`dora_scratch.py`](dora/dora_scratch.py) | [`train_dora_scratch.py`](dora/train_dora_scratch.py) | [`train_dora_peft.py`](dora/train_dora_peft.py) |

The from-scratch versions use neither PEFT nor bitsandbytes. The PEFT versions use bitsandbytes 4-bit for QLoRA and `use_dora=True` for DoRA.

Tests check that the from-scratch versions match PEFT, bitsandbytes and the papers' equations (`tests/`).

## Structure

```
data/          Dataset: prompts, tokenization, train/eval split, answer extraction
evaluation/    Eval loss, text generation, accuracy per task
lora/          LoRA: from-scratch implementation, training scripts (from scratch, PEFT)
qlora/         QLoRA: from-scratch implementation, training scripts (from scratch, PEFT)
dora/          DoRA: from-scratch implementation, training scripts (from scratch, PEFT)
tests/         Checks against the papers' equations, PEFT and bitsandbytes
docs/          Setup, training settings, notes on the results
assets/        Charts used in the README and docs
model_cards/   Hugging Face model cards
results/       Main experiment results: metrics, samples, and the prediction for every test question
outputs/       Created by training runs (not committed to git)
common.py      Shared by all methods: arguments, model loading, training loop, measurement, saving
```

All methods share the same data, training loop and evaluation code. Only the model loading, the adapter
and the learning rate (DoRA: 1e-4, as in the paper) differ.

## Documentation

- [Setup and running](docs/setup.md): installation, training commands, evaluation, output files
- [Training setup](docs/training.md): dataset, hyperparameters, how LoRA, QLoRA and DoRA work
- [Notes on the results](docs/results.md): how accuracy, training time and memory were measured

## Results

![Average accuracy against peak training memory and training time for LoRA, QLoRA and DoRA](assets/cost_vs_accuracy.png)

### Commonsense (LLaMA3-8B, accuracy %)

![Accuracy on the 8 commonsense tasks for the original model, LoRA, QLoRA and DoRA](assets/accuracy_by_task.png)

| Method | r | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Average |
|---|---|---|---|---|---|---|---|---|---|---|
| Original model (no fine-tuning, this repo)* | - | 52.9 | 51.1 | 36.1 | 26.1 | 15.9 | 53.8 | 43.0 | 31.0 | 38.7 |
| LoRA (DoRA paper) | 32 | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | 80.8 |
| DoRA (DoRA paper) | 32 | 74.6 | 89.3 | 79.9 | 95.5 | 85.6 | 90.5 | 80.4 | 85.8 | 85.2 |
| LoRA (PEFT, this repo) | 32 | 71.3 | 85.6 | 79.9 | 91.8 | 83.1 | 83.9 | 71.4 | 82.6 | 81.2 |
| QLoRA (PEFT, this repo) | 32 | 70.6 | 83.9 | 78.8 | 91.9 | 82.2 | 83.8 | 71.8 | 81.4 | 80.5 |
| DoRA (PEFT, this repo) | 32 | 73.9 | 89.7 | 79.2 | 95.3 | 85.9 | 89.8 | 79.9 | 86.0 | 85.0 |
| LoRA (from scratch, this repo) | 32 | 71.5 | 86.7 | 79.2 | 92.1 | 81.5 | 85.2 | 72.4 | 81.6 | 81.3 |
| QLoRA (from scratch, this repo) | 32 | 70.0 | 85.9 | 79.3 | 91.4 | 83.4 | 84.0 | 70.5 | 81.8 | 80.8 |
| DoRA (from scratch, this repo) | 32 | 76.0 | 89.1 | 80.4 | 95.4 | 85.8 | 91.0 | 80.1 | 86.6 | 85.6 |

| Method | Training time | Peak memory (PyTorch) | VRAM (nvidia-smi) | Adapter | Trainable parameters | Eval loss (before → after) |
|---|---|---|---|---|---|---|
| LoRA (PEFT) | 16.5 h (59,335 s) | 22.6GB | 23.9GB (24,511MiB) | 216MB | 56.6M (0.70%) | 2.99 → 1.05 |
| QLoRA (PEFT) | 17.0 h (61,065 s) | 12.9GB | 14.3GB (14,669MiB) | 216MB | 56.6M (0.70%) | 3.05 → 1.07 |
| DoRA (PEFT) | 28.0 h (100,759 s) | 22.6GB | 24.3GB (24,875MiB) | 219MB | 57.4M (0.71%) | 2.99 → 1.04 |
| LoRA (from scratch) | 15.2 h (54,702 s) | 22.6GB | 24.1GB (24,657MiB) | 216MB | 56.6M (0.70%) | 2.99 → 1.06 |
| QLoRA (from scratch) | 20.8 h (75,038 s) | 12.9GB | - | 216MB | 56.6M (0.70%) | 3.05 → 1.07 |
| DoRA (from scratch) | 28.0 h (100,693 s) | 22.6GB | 24.5GB (25,083MiB) | 219MB | 57.4M (0.71%) | 2.99 → 1.03 |

- The rows from this repo are measured on the full test sets (22,419 questions) with the same prompts and scoring. Each method was trained only once, so small differences do not show that one is better.
- \* The original model never learned the answer format, so its row is for reference only.
- Time and memory are for one L40S 48GB. How everything was measured: [docs/results.md](docs/results.md)

## Trained adapters

The adapter weights are on Hugging Face. They need the base model `meta-llama/Meta-Llama-3-8B`.

| Method | Repository |
|---|---|
| LoRA (PEFT) | [Llama-3-8B-commonsense-lora-r32](https://huggingface.co/johyeongseob/Llama-3-8B-commonsense-lora-r32) |
| QLoRA (PEFT) | [Llama-3-8B-commonsense-qlora-r32](https://huggingface.co/johyeongseob/Llama-3-8B-commonsense-qlora-r32) |
| DoRA (PEFT) | [Llama-3-8B-commonsense-dora-r32](https://huggingface.co/johyeongseob/Llama-3-8B-commonsense-dora-r32) |
| LoRA, QLoRA, DoRA (from scratch) | [Llama-3-8B-commonsense-scratch-r32](https://huggingface.co/johyeongseob/Llama-3-8B-commonsense-scratch-r32) |

## References

- Hu et al., 2021. LoRA: Low-Rank Adaptation of Large Language Models
- Dettmers et al., 2023. QLoRA: Efficient Finetuning of Quantized LLMs
- Liu et al., 2024. DoRA: Weight-Decomposed Low-Rank Adaptation
