# Notes on the results

The result tables are in the [README](../README.md#results). The raw results are in [results/](../results/).

## Accuracy

All numbers are measured on the full test sets (22,419 questions). The rows from this repo use the same prompts, greedy generation and the same scoring.
For all three methods, the from-scratch average is within 0.6 percentage points of PEFT, i.e. on the same level. Each method was trained only once, so differences this small do not show that one is better.

The training loss tells the same story: averaged over every 500 steps, the from-scratch and PEFT curves are at most 0.0013 apart.

![Training loss of the from-scratch and PEFT versions of LoRA, QLoRA and DoRA](../assets/loss_scratch_vs_peft.png)

\* The original model row is for reference only and is not in the paper. The original model never learned the answer format, so it often
gives an empty answer (WinoGrande 69%, PIQA 18%, OBQA 23%) or always picks the first choice (HellaSwag `ending1` 99%,
SIQA `answer1` 96%). These numbers are not the standard zero-shot scores that compare the probability of each choice.

## Time and memory

Measured on one L40S 48GB over 31,932 steps. Accuracy evaluation time (about 14-18 minutes, about 48 minutes for the from-scratch QLoRA) is not included in the training time.

- The DoRA (PEFT) training time was measured with the fast layers in `train_dora_peft.py` (`use_fast_layers()`). The equations are the same as PEFT's; only duplicate computation was removed
- The from-scratch QLoRA trains about 23% slower than PEFT. This is probably because it dequantizes the 4-bit weights with basic PyTorch operations instead of bitsandbytes' dedicated CUDA code (time per operation was not measured)
- Peak memory: the maximum memory actually allocated to tensors during training (`peak_memory_gb` in `metrics.json`, 1GB = 2^30 bytes)
- VRAM (nvidia-smi): the GPU usage shown by `nvidia-smi` during training. It is higher than the value above because it includes
  PyTorch's reserved cache and CUDA's own usage. Use this value to judge how much memory another GPU needs for the same training
  (the from-scratch QLoRA value, 15,055MiB, is from a short check run with the same settings; it was not recorded during the main run)

| Method | VRAM (nvidia-smi) |
|---|---|
| LoRA (PEFT) | 23.9GB (24,511MiB) |
| QLoRA (PEFT) | 14.3GB (14,669MiB) |
| DoRA (PEFT) | 24.3GB (24,875MiB) |
| LoRA (from scratch) | 24.1GB (24,657MiB) |
| QLoRA (from scratch) | 14.7GB (15,055MiB) |
| DoRA (from scratch) | 24.5GB (25,083MiB) |
