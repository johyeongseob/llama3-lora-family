"""Eval loss on the held-out examples (data/loader.py: the num_eval examples cut from the training file)."""

import torch


@torch.no_grad()
def eval_loss(model, loader, device):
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
