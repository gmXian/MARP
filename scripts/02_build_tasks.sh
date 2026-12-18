#!/bin/bash
# =============================================================================
# Step 2 — Build the Flickr30K TopK-32 attack-task bank.
#
# This is the "dataset construction" step: it turns the raw image+caption
# annotations from step 1 into the promotion tasks that MARP is trained and
# evaluated on. Each task is a pair (target image, query set T) where T is the
# k=32 captions closest to the seed image in CLIP text space.
#
#   input :  data_annotation/flickr30k_{train,val,test}.json  +  flickr30k-images/
#   output:  ${MARP_WORK_ROOT}/flickr_{split}_tasks/topk/k_32/task_XXXXXX/
#              meta.json  query_ids.json  query_texts.json
#              query_weights.pt  query_embeds.pt
#
# The CLIP feature cache is built inline on the first run and reused on later
# runs. Delete the _cache_clip/ directory, or pass --force-recompute-features,
# to force a rebuild. Step 3 writes to the same path but always re-encodes.
#
# Runtime is dominated by CLIP encoding: several hours per split on one GPU.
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

# TopK-32 with 5 targets per seed for train/val and 2 for test — the protocol
# reported in the paper. (An earlier internal script hardcoded topk=16, which
# contradicts every published number and every task bank on disk; 32 is correct.)
TOPK=32

# Optional: build only the first N seeds. Useful as a smoke test that exercises
# the whole path in minutes instead of hours. Leave unset for a full build.
NUM_SEEDS_ARGS=()
if [[ -n "${MARP_NUM_SEEDS:-}" ]]; then
  NUM_SEEDS_ARGS=(--num-seeds "${MARP_NUM_SEEDS}")
  echo "NOTE: MARP_NUM_SEEDS=${MARP_NUM_SEEDS} — building a partial task bank (smoke test only)."
fi

build_split() {
  local split="$1" targets="$2" out_root="$3"
  echo "======================================================================"
  echo " Building ${split} tasks  (topk=${TOPK}, targets_per_seed=${targets})"
  echo " output: ${out_root}"
  echo "======================================================================"
  "${PYTHON}" build_tasks_from_yaml.py \
    --config configs/Retrieval_flickr.yaml \
    --dataset flickr \
    --split "${split}" \
    --output-root "${out_root}" \
    --image-root "${FLICKR_IMAGE_ROOT}" \
    --coverage-mode topk \
    --topk "${TOPK}" \
    --targets-per-seed "${targets}" \
    --clip-model "${CLIP_MODEL}" \
    --device "${DEVICE}" \
    "${NUM_SEEDS_ARGS[@]}"
}

build_split train 5 "${FLICKR_TRAIN_TASKS}"
build_split val   5 "${FLICKR_VAL_TASKS}"
build_split test  2 "${FLICKR_TEST_TASKS}"

echo
echo "Step 2 complete. Next:  bash scripts/03_build_cache.sh"
