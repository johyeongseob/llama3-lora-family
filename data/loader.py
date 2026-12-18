"""Turn a dataset module (data/alpaca.py, data/commonsense.py) into train / eval DataLoaders."""

import torch
from torch.utils.data import DataLoader

import data


def tokenize_fn(build_prompt, tokenizer, max_len, train_on_inputs=False):
    """Returns a function for datasets.map(): example -> input_ids, labels.

        input_ids: <BOS> prompt response <EOS>
        labels:    -100 on <BOS> and the prompt, so the loss covers only the response
                   (train_on_inputs=True: loss on the prompt too, as in the DoRA / LLM-Adapters code)
    """
    def fn(ex):
        prompt_ids = tokenizer(build_prompt(ex), add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(ex["output"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        ids = [tokenizer.bos_token_id] + prompt_ids + answer_ids
        if train_on_inputs:
            labels = list(ids)
        else:
            labels = [-100] * (1 + len(prompt_ids)) + answer_ids
        return {"input_ids": ids[:max_len], "labels": labels[:max_len]}
    return fn


def has_answer(ex) -> bool:
    """False when truncation removed every token that has a loss (the loss would be NaN)."""
    return any(label != -100 for label in ex["labels"])


def collate(batch, pad_id):
    """Right-pad a list of examples to the longest one in the batch."""
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        labels[i, :L] = torch.tensor(b["labels"])
        mask[i, :L] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def split_sizes(total: int, num_train: int, num_eval: int) -> tuple[int, int]:
    """num_train = -1 means every example not used for eval."""
    if num_train < 0:
        num_train = total - num_eval
    if num_train + num_eval > total:
        raise ValueError(f"num_train {num_train} + num_eval {num_eval} > {total} examples")
    return num_train, num_eval


def build_loaders(tokenizer, args):
    """Shuffle with args.seed, take num_train + num_eval examples, tokenize, batch.

    Uses args.dataset, seed, num_train, num_eval, max_len, train_on_inputs, batch_size.
    """
    dataset = data.get(args.dataset)
    ds = dataset.load_train().shuffle(seed=args.seed)
    num_train, num_eval = split_sizes(len(ds), args.num_train, args.num_eval)
    ds = ds.select(range(num_train + num_eval))
    fn = tokenize_fn(dataset.build_prompt, tokenizer, args.max_len, args.train_on_inputs)
    ds = ds.map(fn, remove_columns=ds.column_names)
    train_ds = ds.select(range(num_train)).filter(has_answer)
    eval_ds = ds.select(range(num_train, num_train + num_eval)).filter(has_answer)
    print(f"data: {args.dataset} train {len(train_ds)} / eval {len(eval_ds)} "
          f"(examples with no loss token after truncation are dropped)")

    pad = tokenizer.pad_token_id
    # Own random generator for the shuffle: loading the model and initializing the adapter use the
    # global one by different amounts per method, which would otherwise change the batch order.
    order = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=order,
                              collate_fn=lambda b: collate(b, pad))
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, collate_fn=lambda b: collate(b, pad))
    return train_loader, eval_loader
