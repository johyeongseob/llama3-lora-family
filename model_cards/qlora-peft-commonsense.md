---
base_model: meta-llama/Meta-Llama-3-8B
library_name: peft
pipeline_tag: text-generation
license: llama3
language:
- en
metrics:
- accuracy
tags:
- base_model:adapter:meta-llama/Meta-Llama-3-8B
- lora
- qlora
- peft
- bitsandbytes
- 4-bit
- commonsense-reasoning
---

# Llama-3-8B commonsense QLoRA (r=32)

A QLoRA adapter for [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) (base, not Instruct),
trained on the 8-task commonsense reasoning set used in the DoRA paper (Liu et al., 2024) and LLM-Adapters
(Hu et al., 2023). The setup is the same as our [LoRA adapter](https://huggingface.co/johyeongseob/Llama-3-8B-commonsense-lora-r32),
except that the frozen base model is stored in 4-bit (NF4): **80.5** average accuracy (LoRA: 81.2) with 14.3 GB of GPU
memory during training (LoRA: 23.9 GB, both as shown by nvidia-smi).

**Load the base model in 4-bit NF4, as in the code below.** The adapter was trained and evaluated on the 4-bit base;
it has not been evaluated on the bf16 base.

Built with Meta Llama 3. This is a study project: LoRA (from scratch and with PEFT), QLoRA and DoRA trained
and measured under the same conditions. Code: https://github.com/johyeongseob/llama3-lora-family

## Results (accuracy %, full test sets, 22,419 examples)

| Model | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3-8B, no fine-tuning* | 52.9 | 51.1 | 36.1 | 26.1 | 15.9 | 53.8 | 43.0 | 31.0 | 38.7 |
| LoRA r=32 (DoRA paper, Table 1) | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | 80.8 |
| LoRA r=32 (ours, bf16 base) | 71.3 | 85.6 | 79.9 | 91.8 | 83.1 | 83.9 | 71.4 | 82.6 | 81.2 |
| **This adapter (4-bit base)** | **70.6** | **83.9** | **78.8** | **91.9** | **82.2** | **83.8** | **71.8** | **81.4** | **80.5** |

One training run (seed 42) per method, so small gaps between LoRA and QLoRA can be noise.

Evaluation: the prompt below, greedy decoding (batch 16, up to 32 new tokens); the first answer word
in the output (`true`, `solution2`, `answer3`, `ending1`, `option2`, ...) is compared with the gold answer.

\* Same prompt and decoding. The base model has not learned the answer format, so many outputs are empty
or always pick the first option; this is not a standard zero-shot (log-likelihood) score.

## Training

| | |
|---|---|
| Data | `commonsense_170k.json` from [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters): training sets of BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OBQA; 170,300 for training, 120 held out for eval loss (shuffled, seed 42) |
| Base model | frozen, 4-bit NF4 with double quantization, bf16 compute (bitsandbytes); embeddings, norms and lm_head in bf16 |
| LoRA | q, k, v, up, down projections; r 32, alpha 64, dropout 0.05; 56.6M trainable params (0.70%) |
| Adapter size | 227 MB (`adapter_model.safetensors`, 56.6M params in fp32); the base model is downloaded separately |
| Optimization | AdamW (not paged 8-bit), lr 3e-4, weight decay 0, warmup 100 steps then linear decay, grad clip 1.0 |
| Schedule | 3 epochs, batch 16, max length 256 tokens, loss on prompt and response (31,932 steps) |
| Precision | adapter fp32, gradient checkpointing |
| Checkpoint | the adapter after the last step (no checkpoint selection) |
| Hardware | 1x NVIDIA L40S 48GB: 17.0 h, peak memory 12.9 GB (PyTorch), 14.3 GB (nvidia-smi) |
| Eval loss | 3.05 -> 1.07 |
| Software | transformers 5.27.1, peft 0.22.0, torch 2.11.0, bitsandbytes 0.51.0 |

Differences from the DoRA code (LoRA setting): 4-bit base with bf16 compute instead of fp16, last adapter instead of the best eval-loss checkpoint,
greedy decoding instead of beam search (4 beams).

## How to use

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base = "meta-llama/Meta-Llama-3-8B"
tokenizer = AutoTokenizer.from_pretrained(base)
nf4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, quantization_config=nf4, device_map="cuda")
model = PeftModel.from_pretrained(model, "johyeongseob/Llama-3-8B-commonsense-qlora-r32")

instruction = ("Please answer the following question with true or false, question: is the sun a star?\n\n"
               "Answer format: true/false")
prompt = ("Below is an instruction that describes a task. "
          "Write a response that appropriately completes the request.\n\n"
          f"### Instruction:\n{instruction}\n\n### Response:\n")
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
# expected format: the correct answer is true
```

Access to `meta-llama/Meta-Llama-3-8B` (gated) and `bitsandbytes` are needed.

## Limitations

The adapter answers multiple-choice commonsense questions in the fixed format above
(`the correct answer is ...`). It does not improve general chat or open-ended answers, and was only
evaluated on these 8 benchmarks.

## License and citations

Use is subject to the [Meta Llama 3 Community License](https://llama.meta.com/llama3/license).
The training data combines public benchmarks, each under its own license.

- Hu et al., 2021. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685
- Dettmers et al., 2023. QLoRA: Efficient Finetuning of Quantized LLMs. arXiv:2305.14314
- Liu et al., 2024. DoRA: Weight-Decomposed Low-Rank Adaptation. arXiv:2402.09353
- Hu et al., 2023. LLM-Adapters: An Adapter Family for Parameter-Efficient Fine-Tuning of Large Language Models. arXiv:2304.01933
