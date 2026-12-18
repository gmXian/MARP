"""Shared building blocks used by both the task builder and the MARP method.

    clip_backbone.py      frozen OpenAI CLIP encoder (vendored weights)
    generator.py          MARP's perturbation generator
    condition_encoder.py  query-set-conditioned latent encoder
    metrics.py            retrieval rank / hit metrics
    preprocess.py         deterministic CLIP image transform
    utils.py              task-directory IO helpers
    cache_builder.py      CLI entrypoint: build a split's feature cache

Modules are imported by their full path (e.g. `from core.metrics import ...`)
rather than re-exported here, so that importing this package stays cheap.
"""
