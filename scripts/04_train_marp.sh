#!/bin/bash
# =============================================================================
# Step 4 — Train MARP on Flickr30K.
#
# This is the configuration that produced the paper's Flickr30K result
# (HR@1 = 44.65, mean rank = 20.45 on the attack-test split).
#
# Key settings:
#   --aug-mode original-transfer-multiview
#       The perturbation is generated ONCE from the deterministic center-crop
#       view of the target image, then applied to every augmented view
#       (marp/engine.py::build_transfer_adv_batch, transfer_from_first=True).
#       This is the variant the paper reports; see README for the other modes.
#   --train-aug medium          augmentation strength for the multi-view branch
#   --batch-size 32             the reported run used 32, not the 128 default
#   --epsilon 16/255            L-inf budget, matching evaluation
#
# Output: ${MARP_OUTPUT_DIR}/${MARP_RUN_NAME}/
#   best.pt                  checkpoint selected on lowest validation loss
#   checkpoint_epoch_NNN.pt  periodic snapshots
#   train_args.json          the exact resolved configuration of the run
#   train_metrics.jsonl      per-epoch losses
#
# --auto-resume makes the script restartable: re-running it picks up from the
# newest checkpoint in the output directory. ~2 days on a single RTX 4090.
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

OUT_DIR="${MARP_OUTPUT_DIR}/${MARP_RUN_NAME}"
echo "Training MARP -> ${OUT_DIR}"

"${PYTHON}" marp/train.py \
  --config configs/Retrieval_flickr.yaml \
  --train-root "${FLICKR_TRAIN_TASKS}" \
  --train-task-family "${TASK_FAMILY}" \
  --train-coverage-param "${COVERAGE_PARAM}" \
  --val-root "${FLICKR_VAL_TASKS}" \
  --val-task-family "${TASK_FAMILY}" \
  --val-coverage-param "${COVERAGE_PARAM}" \
  --image-root "${FLICKR_IMAGE_ROOT}" \
  --clip-model "${CLIP_MODEL}" \
  --train-image-bank "${FLICKR_TRAIN_CACHE}/image_feats.pt" \
  --val-image-bank "${FLICKR_VAL_CACHE}/image_feats.pt" \
  --query-embed-source feature_cache \
  --train-feature-cache-dir "${FLICKR_TRAIN_CACHE}" \
  --val-feature-cache-dir "${FLICKR_VAL_CACHE}" \
  --output-dir "${OUT_DIR}" \
  --num-workers 4 \
  --lr 1e-4 \
  --weight-decay 0.0 \
  --epsilon "${EPSILON}" \
  --save-every 10 \
  --auto-resume \
  --batch-size 32 \
  --epochs 100 \
  --train-aug medium \
  --aug-mode original-transfer-multiview \
  --device "${DEVICE}"

echo
echo "Step 4 complete. Checkpoint: ${OUT_DIR}/best.pt"
echo "Next:  bash scripts/05_evaluate_marp.sh"
