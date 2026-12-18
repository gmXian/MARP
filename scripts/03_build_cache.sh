#!/bin/bash
# =============================================================================
# Step 3 — Build the CLIP feature caches consumed by training and evaluation.
#
# Writes one cache per split:
#   ${MARP_WORK_ROOT}/flickr_{split}_tasks/_cache_clip/<split>/openai_vitb32/
#     image_feats.pt   float32 [num_images, 512], L2-normalized
#     text_feats.pt    float32 [num_texts,  512], L2-normalized
#     feature_cache_meta.json
#
# `image_feats.pt` doubles as the retrieval "image bank" that training and
# evaluation rank the attacked image against, and `text_feats.pt` supplies the
# query embeddings (--query-embed-source feature_cache).
#
# Images are encoded under the deterministic evaluation transform
# (resize 256 bicubic -> center crop 224 -> ToTensor, normalization applied
# inside the encoder), so a cache is only valid for the CLIP model that made it.
#
# Runtime: ~1-2 h for train, minutes for val/test on one GPU.
# =============================================================================
set -euo pipefail

ENV_FILE="$(dirname "${BASH_SOURCE[0]}")/../env.sh"
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "ERROR: ${ENV_FILE} not found. Run:  cp env.sh.example env.sh  and edit it." >&2
  exit 1
fi
# shellcheck source=/dev/null
source "${ENV_FILE}"

cd "${MARP_CODE_ROOT}"

build_cache() {
  local split="$1" out_dir="$2"
  echo "======================================================================"
  echo " Encoding ${split} features -> ${out_dir}"
  echo "======================================================================"
  "${PYTHON}" core/cache_builder.py \
    --config configs/Retrieval_flickr.yaml \
    --split "${split}" \
    --clip-model "${CLIP_MODEL}" \
    --image-root "${FLICKR_IMAGE_ROOT}" \
    --image-batch-size 128 \
    --text-batch-size 256 \
    --device "${DEVICE}" \
    --output-dir "${out_dir}"
}

build_cache train "${FLICKR_TRAIN_CACHE}"
build_cache val   "${FLICKR_VAL_CACHE}"
build_cache test  "${FLICKR_TEST_CACHE}"

echo
echo "Step 3 complete. Next:  bash scripts/04_train_marp.sh"
