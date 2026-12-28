# llama3-lora-family

LoRA, QLoRA and DoRA on Llama 3 8B, each implemented from scratch and with Hugging Face PEFT: implementation, memory and accuracy comparison.

- **LoRA**: implemented from scratch without PEFT (`lora/lora_scratch.py`), and with Hugging Face PEFT (`lora/`)
- **QLoRA**: implemented from scratch without PEFT or bitsandbytes (`qlora/qlora_scratch.py`), and with Hugging Face PEFT + bitsandbytes 4-bit (`qlora/`)
- **DoRA**: implemented from scratch without PEFT (`dora/dora_scratch.py`), and with Hugging Face PEFT `use_dora=True` (`dora/`)

Tests check that the from-scratch versions match PEFT, bitsandbytes and the papers' equations (`tests/`).

## Structure

```
common.py                    Shared by all methods: arguments, model loading, training loop, measurement, saving
data/                        Dataset code (separate from training code, selected with --dataset)
  commonsense.py             8 commonsense reasoning tasks (DoRA paper): prompts, train/test files, answer extraction
  loader.py                  Tokenization (shared), train/eval split, dropping truncated examples, batch padding
evaluation/                  Evaluation code (separate from training code)
  loss.py                    Eval loss (120 validation examples, token-weighted mean)
  generate.py                Greedy batch generation, samples before and after training
  accuracy.py                Accuracy per task: options, test set loading, answer comparison
  eval_accuracy.py           Accuracy only, no training: the base model or a saved PEFT adapter (--load_in_4bit: 4-bit base model)
lora/
  lora_scratch.py            LoRA from scratch: LoRALinear, inject_lora, merge_lora, save/load
  train_lora_scratch.py      common.load_model() → inject_lora()       → common.run()
  train_lora_peft.py         common.load_model() → LoraConfig + PEFT   → common.run()
qlora/
  qlora_scratch.py           QLoRA from scratch: NF4 quantization, double quantization, NF4Linear, quantize_model
  train_qlora_scratch.py     common.load_model() → quantize_model() → inject_lora() → common.run()
  train_qlora_peft.py        common.load_model(nf4_config()) → LoraConfig + PEFT → common.run()
dora/
  dora_scratch.py            DoRA from scratch: DoRALinear (LoRALinear + magnitude vector m), inject_dora, save/load
  train_dora_scratch.py      common.load_model() → inject_dora()       → common.run()
  train_dora_peft.py         common.load_model() → LoraConfig(use_dora=True) + PEFT → common.run()
tests/
  test_lora.py               Checks the from-scratch LoRA on a small random Llama (CPU, no download)
  test_dora.py               Checks that PEFT DoRA matches the paper's equations on a small random Llama (CPU, no download)
  test_dora_scratch.py       Checks that the from-scratch DoRA matches the paper's equations and PEFT's outputs and gradients (CPU, no download)
  test_qlora_scratch.py      Checks that the from-scratch QLoRA matches the paper's NF4 values and bitsandbytes' 4-bit weights (no download)
  test_data.py               Checks data processing (CPU, no download)
  test_common.py             Checks common.py arguments and helpers (per-method defaults, output folders)
  test_evaluation.py         Checks evaluation task names and evaluation script arguments
results/                     Main experiment results: metrics, samples, and the prediction for every test question
outputs/                     Training results (not committed to git)
```

The per-method scripts differ only in how they load the model and attach the adapter.
Everything else comes from `common.py`, `data/` and `evaluation/`, so all methods are compared with
the same data, the same training loop and the same measurements.

## LoRA in brief

```
h = W0 x + (alpha / r) * B A x
W0: d x k (frozen), A: r x k (Kaiming init), B: d x r (zero init)
```

- BA = 0 at the start, so the output is identical to the original model
- Each layer has r * (d + k) trainable parameters
- After training, merging W = W0 + (alpha / r) BA makes the inference cost the same as the original model

## Setup (server)

1. Get access to `meta-llama/Meta-Llama-3-8B` on Hugging Face and log in
2. Download the model (`original/` holds Meta's original format and is excluded; about 16GB)
   ```bash
   hf download meta-llama/Meta-Llama-3-8B --exclude "original/*"
   ```
3. Install the packages (install PyTorch first, matching your GPU's CUDA version)
   ```bash
   pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
   pip install --no-cache-dir -r requirements.txt
   ```
4. Check the implementations
   ```bash
   python -m pytest tests/ -q
   ```

## Dataset (`--dataset`)

| Value | Data | Evaluation |
|---|---|---|
| `commonsense` (default, main experiments) | The DoRA paper's 8 commonsense reasoning tasks (LLM-Adapters `commonsense_170k.json`, about 170k examples) | eval loss + **accuracy on 8 test sets** |

The data files are downloaded automatically under `HF_HOME` on the first run (commonsense comes from the LLM-Adapters GitHub repository).
Examples whose response tokens are entirely cut off by `max_len` are dropped.

## Running (one L40S 48GB, from the repository root)

Run the scripts as `python -m folder.file`, so that `common.py`, `data/` and `lora/` can all be found.

The defaults are the DoRA paper's LLaMA3-8B LoRA settings, so running without options reproduces the paper's setup.

```bash
# 1) Quick check: 2,000 training examples x 1 epoch, 100 test examples per task (tens of minutes)
#    Always pass a separate --output_dir. Without it, results go to the same folder as 2)
CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/lora-peft-check

# 2) Paper settings (LLaMA3-8B LoRA: average 80.8). 170k examples x 3 epochs, about 17 hours
CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft

# 3) QLoRA: same settings, only the base weights are 4-bit (NF4). Quick check first, then the main run
CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_peft \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/qlora-peft-check
CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_peft

# 4) DoRA: the paper's LLaMA3-8B DoRA settings (average 85.2). Quick check first, then the main run
CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_peft \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/dora-peft-check
CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_peft

# 5) DoRA from scratch: same settings as 4), with dora/dora_scratch.py instead of PEFT
CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_scratch \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/dora-scratch-check
CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_scratch

# 6) QLoRA from scratch: same settings as 3), with qlora/qlora_scratch.py instead of PEFT and bitsandbytes
CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_scratch \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/qlora-scratch-check
CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_scratch

# 7) LoRA from scratch: same settings as 2), with lora/lora_scratch.py instead of PEFT
CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_scratch \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/lora-scratch-check
CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_scratch
```

### Training setup (main experiments, defaults)

| Item | Value |
|---|---|
| Model | Meta-Llama-3-8B (base), bf16, gradient checkpointing |
| Training data | `commonsense_170k.json`, the 8 commonsense tasks combined: 170,300 examples (shuffled with seed 42) |
| Validation data | 120 examples held out from the same file (for eval loss) |
| Test data | All 22,419 examples of the 8 test sets (for accuracy) |
| Epochs / batch | 3 epochs / batch size 16 (grad_accum 1) → 31,932 steps |
| Max length | 256 tokens, prompt included in the loss |
| LoRA | q, k, v, up, down / r 32, alpha 64, dropout 0.05 → 56.6M trainable parameters (0.70%) |
| Optimizer | AdamW, lr 3e-4, weight decay 0, grad clip 1.0 |
| LR schedule | Linear decay after 100 warmup steps |
| Saving | The adapter is overwritten every 1,000 steps; the final adapter is used |
| Measured (one L40S) | About 1.87 s per step, 22.6GB peak memory, about 16.5 hours of training + 10-15 minutes of evaluation |

The defaults follow the LLaMA3-8B settings of the official DoRA code (`NVlabs/DoRA`, `commonsense_reasoning/`).
They can be changed with options (e.g. `--targets q_proj,v_proj --r 16`).

| Item | DoRA code | Defaults in this repository |
|---|---|---|
| Target layers | q, k, v, up, down | `--targets q_proj,k_proj,v_proj,up_proj,down_proj` |
| r, alpha, lr (LoRA) | 32, 64, 3e-4 | `--r 32 --alpha 64 --lr 3e-4` |
| Batch size, epochs, warmup | 16, 3, 100 steps | `--batch_size 16 --grad_accum 1 --epochs 3 --warmup_steps 100` |
| Max length, dropout | 256, 0.05 | `--max_len 256 --dropout 0.05` |
| Loss | Prompt included (`train_on_inputs=True`) | Same (`--no-train_on_inputs` for the response only) |
| Validation set | 120 examples from the training file | `--num_eval 120` |
| Training data | Everything except the 120 validation examples | `--num_train -1` |
| Precision | fp16 | bf16 |
| Checkpoint | Every 80 steps, the one with the best validation loss is used | The last adapter is used (`--save_every 1000` only saves intermediate copies) |
| Prompt | Same wording, including the indentation inside the f-string | Same wording, no indentation |
| Accuracy evaluation | Beam search with 4 beams, batch size 1 | Greedy, batch size 16 (much faster) |

### How QLoRA differs from LoRA (`qlora/train_qlora_peft.py`)

| Item | LoRA | QLoRA |
|---|---|---|
| Base weights | bf16 (about 16GB) | NF4 4-bit + double quantization (about 5.5GB for the linear layers) |
| Computation | bf16 | The 4-bit weights are dequantized to bf16 at every step (slower as a result) |
| Adapter, optimizer, data, hyperparameters | | All the same as LoRA (AdamW, not paged 8-bit) |

`prepare_model_for_kbit_training()` is not used. It would also cast the norms, embeddings and lm_head to fp32,
which would add differences from LoRA other than the 4-bit weights.

### How DoRA differs from LoRA (`dora/train_dora_peft.py`)

```
V' = W0 + (alpha / r) * B A
h  = m * V' / ||V'|| x        m: magnitude vector with one value per output, initialized to ||W0||
```

| Item | LoRA | DoRA |
|---|---|---|
| Trained | A, B | A, B (direction) + m (magnitude) |
| Trainable parameters | 56.6M | 57.4M (m adds 0.8M) |
| lr | 3e-4 | 1e-4 (official DoRA script `llama3_8B_DoRA.sh`) |
| Computation | W0 x + LoRA | Recomputes the norm of V' every time, and computes W0 a second time because of dropout (slower as a result) |
| Data, epochs, batch size, r, alpha, dropout, target layers | | All the same as LoRA |

- PEFT computes the same thing as the official code's default (`dora_simple=True`): ||V'|| is treated as a constant in backpropagation (Section 4.3 of the paper)
- PEFT computes the initial m in the base model's precision (bf16), which is off by up to about 0.4%.
  `init_magnitude()` recomputes it in fp32, so that training starts from the same state as the original model
- The differences in the "DoRA code / Defaults in this repository" table above (bf16, last adapter, greedy evaluation, etc.) also apply to the DoRA experiments

### Evaluation without fine-tuning (`evaluation/eval_accuracy.py`)

Measures accuracy only, with the same prompts, generation and scoring as the evaluation at the end of training.

```bash
# Original Llama-3-8B (no fine-tuning). All 22,419 test examples, 25-35 minutes
CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy
# A saved PEFT adapter (results go to the eval/ folder next to the adapter)
CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy --adapter outputs/lora-peft-check/peft_adapter
# A QLoRA adapter is attached to the same 4-bit base model as in training
CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy --load_in_4bit --adapter outputs/qlora-peft-check/peft_adapter
```

The original model never learned the answer format (`answer1`, `ending2`, etc.), so some of its errors come from not following the format.
These numbers are not the standard zero-shot scores that compare the probability of each choice (lm-eval-harness, etc.).

### Output files

Results are saved to `outputs/<method>-<dataset>-<target layers>-r<r>/` (e.g. `outputs/lora-peft-commonsense-qkvud-r32/`). Use `--output_dir` to change this.

- Adapter weights only: `lora_adapter.pt` for the from-scratch versions, `peft_adapter/` for PEFT (tens to hundreds of MB)
- `metrics.json`: number of trainable parameters, eval loss before and after training, training time, peak GPU memory, adapter size,
  and accuracy per task for commonsense (`accuracy`)
- `samples.json`: generated samples before and after training
- `predictions/<task>.jsonl`: predictions and answers for the commonsense test sets

## Results

### Commonsense (LLaMA3-8B, accuracy %)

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

All numbers are measured on the full test sets (22,419 questions). The rows from this repo use the same prompts, greedy generation and the same scoring.
For all three methods, the from-scratch average is within 0.6 percentage points of PEFT, i.e. on the same level. Each method was trained only once, so differences this small do not show that one is better.

\* The original model row is for reference only and is not in the paper. The original model never learned the answer format, so it often
gives an empty answer (WinoGrande 69%, PIQA 18%, OBQA 23%) or always picks the first choice (HellaSwag `ending1` 99%,
SIQA `answer1` 96%). These numbers are not the standard zero-shot scores that compare the probability of each choice.

| Method | Training time | Peak memory (PyTorch) | VRAM (nvidia-smi) | Adapter | Trainable parameters | Eval loss (before → after) |
|---|---|---|---|---|---|---|
| LoRA (PEFT) | 16.5 h (59,335 s) | 22.6GB | 23.9GB (24,511MiB) | 216MB | 56.6M (0.70%) | 2.99 → 1.05 |
| QLoRA (PEFT) | 17.0 h (61,065 s) | 12.9GB | 14.3GB (14,669MiB) | 216MB | 56.6M (0.70%) | 3.05 → 1.07 |
| DoRA (PEFT) | 28.0 h (100,759 s) | 22.6GB | 24.3GB (24,875MiB) | 219MB | 57.4M (0.71%) | 2.99 → 1.04 |
| LoRA (from scratch) | 15.2 h (54,702 s) | 22.6GB | 24.1GB (24,657MiB) | 216MB | 56.6M (0.70%) | 2.99 → 1.06 |
| QLoRA (from scratch) | 20.8 h (75,038 s) | 12.9GB | - | 216MB | 56.6M (0.70%) | 3.05 → 1.07 |
| DoRA (from scratch) | 28.0 h (100,693 s) | 22.6GB | 24.5GB (25,083MiB) | 219MB | 57.4M (0.71%) | 2.99 → 1.03 |

Measured on one L40S 48GB over 31,932 steps. Accuracy evaluation time (about 14-18 minutes, about 48 minutes for the from-scratch QLoRA) is not included in the training time.
- The DoRA (PEFT) training time was measured with the fast layers in `train_dora_peft.py` (`use_fast_layers()`). The equations are the same as PEFT's; only duplicate computation was removed
- The from-scratch QLoRA trains about 23% slower than PEFT. This is probably because it dequantizes the 4-bit weights with basic PyTorch operations instead of bitsandbytes' dedicated CUDA code (time per operation was not measured)
- Peak memory (PyTorch): the maximum memory actually allocated to tensors during training (`peak_memory_gb` in `metrics.json`, 1GB = 2^30 bytes)
- VRAM (nvidia-smi): the GPU usage shown by `nvidia-smi` during training. It is higher than the value above because it includes
  PyTorch's reserved cache and CUDA's own usage. Use this value to judge how much memory another GPU needs for the same training
  (it was not recorded for the from-scratch QLoRA main run; a short check run used 15,055MiB)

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
