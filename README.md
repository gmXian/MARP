# MARP

Code for **MARP: Task-Generalized Meta-Attack for Promotion in CLIP-Based Text-to-Image Retrieval**, accepted at ICLR 2027.

Repository: [github.com/gmXian/MARP](https://github.com/gmXian/MARP)

MARP trains a task-conditioned perturbation generator for text-to-image retrieval promotion. Given a target image and a set of text queries, the trained generator produces a bounded perturbation in one forward pass.

## What this repository contains

This release provides the Flickr30K reference pipeline: validation of the supplied captions, construction of TopK-32 attack tasks, CLIP feature caching, MARP training, and evaluation. It does not currently include the MSCOCO pipeline, other baselines, ablations, or figure and table generation scripts.

| Step | Script | Purpose |
|---|---|---|
| 1 | `scripts/01_prepare_annotations.sh` | Check the supplied Flickr30K annotations |
| 2 | `scripts/02_build_tasks.sh` | Construct target image and query set tasks |
| 3 | `scripts/03_build_cache.sh` | Cache CLIP image and text features |
| 4 | `scripts/04_train_marp.sh` | Train the MARP generator |
| 5 | `scripts/05_evaluate_marp.sh` | Evaluate it on the Flickr30K test tasks |

## Setup

```bash
git clone https://github.com/gmXian/MARP.git
cd MARP
cp env.sh.example env.sh
pip install -r requirements.txt
```

Edit `env.sh` before running the scripts:

- Set `FLICKR_IMAGE_ROOT` to the directory containing `flickr30k-images/`. Obtain the images from the [Flickr30K release](https://shannon.cs.illinois.edu/DenotationGraph/). The caption annotations are included in `data_annotation/`.
- Set `MARP_WORK_ROOT` to a directory with space for the task bank, feature caches, checkpoints, and evaluation results. The training task bank contains 145,000 small task directories and requires tens of GB.
- Set `PYTHON` or `DEVICE` if the defaults (`python3` and `cuda:0`) do not match your environment.

The CLIP ViT-B/32 weights are downloaded on first use. `env.sh.example` also sets `HF_ENDPOINT` to a Hugging Face mirror for the tokenizer download; change or remove this setting as needed.

## Run the Flickr30K pipeline

Run the steps in order from the repository root:

```bash
bash scripts/01_prepare_annotations.sh
bash scripts/02_build_tasks.sh
bash scripts/03_build_cache.sh
bash scripts/04_train_marp.sh
bash scripts/05_evaluate_marp.sh
```

Generated files are written under `MARP_WORK_ROOT`. Training is configured for 100 epochs and can resume from a saved checkpoint. Its runtime depends on the GPU and storage used.

The training script uses the reported Flickr30K configuration: OpenAI CLIP ViT-B/32, TopK-32 queries, an $\ell_\infty$ budget of $16/255$, batch size 32, AdamW with learning rate $10^{-4}$, and the `original-transfer-multiview` augmentation mode. See `scripts/04_train_marp.sh` for the full command.

To evaluate an existing checkpoint after preparing the tasks and caches, set `CHECKPOINT` to its path:

```bash
CHECKPOINT=/path/to/best.pt bash scripts/05_evaluate_marp.sh
```

The paper's Flickr30K MARP result is **44.66% HR@1, 67.91% HR@5, 76.20% HR@10, and 20.45 mean rank**. The corresponding values are recorded in `expected_results/flickr_marp_summary.json`. A pretrained MARP checkpoint is not included in this directory; the evaluation command above requires a checkpoint produced by training or supplied separately.
