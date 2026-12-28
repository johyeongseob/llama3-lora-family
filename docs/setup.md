# Setup and running

## Setup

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

## Evaluation without fine-tuning (`evaluation/eval_accuracy.py`)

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

## Output files

Results are saved to `outputs/<method>-<dataset>-<target layers>-r<r>/` (e.g. `outputs/lora-peft-commonsense-qkvud-r32/`). Use `--output_dir` to change this.

- Adapter weights only: `lora_adapter.pt` for the from-scratch versions, `peft_adapter/` for PEFT (tens to hundreds of MB)
- `metrics.json`: number of trainable parameters, eval loss before and after training, training time, peak GPU memory, adapter size,
  and accuracy per task for commonsense (`accuracy`)
- `samples.json`: generated samples before and after training
- `predictions/<task>.jsonl`: predictions and answers for the commonsense test sets
