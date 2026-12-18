"""Evaluation code, separate from the training code in common.py.

    loss.py           eval loss on the held-out examples (token-weighted mean)
    generate.py       greedy batched generation, fixed before / after samples
    accuracy.py       accuracy on each test set: options, test set loading, answer check
    eval_accuracy.py  script: accuracy without training (base model, or a saved PEFT adapter)

common.run() uses loss / generate / accuracy during training; eval_accuracy.py uses accuracy on its own.
"""
