"""Greedy generation: used for the before / after samples and for the accuracy on test sets."""

import torch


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
