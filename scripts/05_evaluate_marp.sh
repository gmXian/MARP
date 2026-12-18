#!/bin/bash
# =============================================================================
# Step 5 — Evaluate a trained MARP checkpoint on the Flickr30K attack-test set.
#
# For each of the 2,000 test tasks this generates the perturbation for the
# target image, re-encodes the attacked image with frozen CLIP, and ranks it
# against all 1,000 test images under every query in T. Metrics are the mean
# over queries of the target's rank.
#
#   input :  ${FLICKR_TEST_TASKS}/topk/k_32/   (step 2)
#            ${FLICKR_TEST_CACHE}/image_feats.pt   (step 3)
#            a checkpoint from step 4
#   output:  ${MARP_OUTPUT_DIR}/<eval run name>/
#              summary.json            headline metrics
#              per_task_metrics.jsonl  one line per task
#              eval_args.json          resolved configuration
#
# Expected result for the paper's checkpoint (see expected_results/):
#   adv_hit@1 = 44.6625   adv_hit@5 = 67.9125   adv_hit@10 = 76.1984
#   adv_mean_rank_target_on_T = 20.4523
#
# Override CHECKPOINT to evaluate a different run, e.g.
#   CHECKPOINT=/path/to/best.pt bash scripts/05_evaluate_marp.sh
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

CHECKPOINT="${CHECKPOINT:-${MARP_OUTPUT_DIR}/${MARP_RUN_NAME}/best.pt}"
if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "ERROR: checkpoint not found: ${CHECKPOINT}" >&2
  echo "       Run scripts/04_train_marp.sh first, or set CHECKPOINT=..." >&2
  exit 1
fi

EVAL_DIR="${MARP_OUTPUT_DIR}/marp_eval_flickr_topk_k32_original_transfer_multiview_best"
echo "Evaluating ${CHECKPOINT} -> ${EVAL_DIR}"

"${PYTHON}" marp/evaluate.py \
  --config configs/Retrieval_flickr.yaml \
  --task-root "${FLICKR_TEST_TASKS}" \
  --task-family "${TASK_FAMILY}" \
  --coverage-param "${COVERAGE_PARAM}" \
  --image-root "${FLICKR_IMAGE_ROOT}" \
  --clip-model "${CLIP_MODEL}" \
  --image-bank "${FLICKR_TEST_CACHE}/image_feats.pt" \
  --checkpoint "${CHECKPOINT}" \
  --query-embed-source feature_cache \
  --feature-cache-dir "${FLICKR_TEST_CACHE}" \
  --output-dir "${EVAL_DIR}" \
  --batch-size 32 \
  --num-workers 4 \
  --epsilon "${EPSILON}" \
  --device "${DEVICE}"

echo
echo "Step 5 complete. Summary: ${EVAL_DIR}/summary.json"
