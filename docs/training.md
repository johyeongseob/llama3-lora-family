# Training setup

## Dataset (`--dataset`)

| Value | Data | Evaluation |
|---|---|---|
| `commonsense` (default, main experiments) | The DoRA paper's 8 commonsense reasoning tasks (LLM-Adapters `commonsense_170k.json`, about 170k examples) | eval loss + **accuracy on 8 test sets** |

The data files are downloaded automatically under `HF_HOME` on the first run (commonsense comes from the LLM-Adapters GitHub repository).
Examples whose response tokens are entirely cut off by `max_len` are dropped.

## Settings (main experiments, defaults)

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

## LoRA in brief

```
h = W0 x + (alpha / r) * B A x
W0: d x k (frozen), A: r x k (Kaiming init), B: d x r (zero init)
```

- BA = 0 at the start, so the output is identical to the original model
- Each layer has r * (d + k) trainable parameters
- After training, merging W = W0 + (alpha / r) BA makes the inference cost the same as the original model

## How QLoRA differs from LoRA (`qlora/train_qlora_peft.py`)

| Item | LoRA | QLoRA |
|---|---|---|
| Base weights | bf16 (about 16GB) | NF4 4-bit + double quantization (about 5.5GB for the linear layers) |
| Computation | bf16 | The 4-bit weights are dequantized to bf16 at every step (slower as a result) |
| Adapter, optimizer, data, hyperparameters | | All the same as LoRA (AdamW, not paged 8-bit) |

`prepare_model_for_kbit_training()` is not used. It would also cast the norms, embeddings and lm_head to fp32,
which would add differences from LoRA other than the 4-bit weights.

## How DoRA differs from LoRA (`dora/train_dora_peft.py`)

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
