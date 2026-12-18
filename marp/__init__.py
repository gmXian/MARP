"""MARP — task-generalized meta-attack for promotion in CLIP text-to-image retrieval.

This package holds the method itself: the training loop, the augmentation
policies, the query-set ranking losses, and the evaluation entrypoint. The
generator and backbone it wraps live in `core/`; the attack-task bank it trains
on is built by `taskbank/`.
"""
