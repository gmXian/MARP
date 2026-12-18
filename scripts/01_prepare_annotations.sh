#!/bin/bash
# =============================================================================
# Step 1 — Validate the Flickr30K annotations shipped with this release.
#
# The three JSON files under data_annotation/ are the *input data* consumed by
# the task construction in step 2. They are already included here, so there is
# nothing to download — this script only checks that they are intact.
#
# Expected contents:
#   flickr30k_train.json   29,000 images / 145,000 captions
#   flickr30k_val.json      1,014 images /   5,070 captions
#   flickr30k_test.json     1,000 images /   5,000 captions
# Every image carries exactly 5 captions. Each record has the shape
#   {"image": "flickr30k-images/<name>.jpg", "caption": ["...", ... x5]}
# and `image` is relative to $FLICKR_IMAGE_ROOT.
#
# `load_flickr30k.ipynb` is kept alongside purely as a provenance record of how
# the train/val files were derived from the upstream Karpathy split. It is not
# part of the pipeline.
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

"${PYTHON}" - <<'PY'
import json
import os
import sys

EXPECTED = {
    "flickr30k_train.json": (29000, 145000),
    "flickr30k_val.json": (1014, 5070),
    "flickr30k_test.json": (1000, 5000),
}

ann_dir = os.path.join(os.getcwd(), "data_annotation")
failed = False

for name, (exp_images, exp_captions) in EXPECTED.items():
    path = os.path.join(ann_dir, name)
    if not os.path.exists(path):
        print(f"  [FAIL] {name}: file not found")
        failed = True
        continue

    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    n_images = len(records)
    n_captions = sum(len(r.get("caption", [])) for r in records)
    bad_shape = [i for i, r in enumerate(records) if sorted(r.keys()) != ["caption", "image"]]
    bad_count = [i for i, r in enumerate(records) if len(r.get("caption", [])) != 5]
    bad_prefix = [i for i, r in enumerate(records) if not r.get("image", "").startswith("flickr30k-images/")]

    ok = (n_images == exp_images and n_captions == exp_captions
          and not bad_shape and not bad_count and not bad_prefix)
    status = "OK  " if ok else "FAIL"
    print(f"  [{status}] {name}: {n_images} images / {n_captions} captions "
          f"(expected {exp_images} / {exp_captions})")

    if bad_shape:
        print(f"         {len(bad_shape)} records have unexpected keys, e.g. {records[bad_shape[0]].keys()}")
    if bad_count:
        print(f"         {len(bad_count)} records do not have exactly 5 captions")
    if bad_prefix:
        print(f"         {len(bad_prefix)} records have an unexpected image path, e.g. {records[bad_prefix[0]]['image']!r}")
    if not ok:
        failed = True

if failed:
    print("\nAnnotation validation FAILED.")
    sys.exit(1)

print("\nAll annotations present and well-formed.")
PY

echo
echo "Image root check:"
if [[ -d "${FLICKR_IMAGE_ROOT}/flickr30k-images" ]]; then
  n=$(find "${FLICKR_IMAGE_ROOT}/flickr30k-images" -maxdepth 1 -name '*.jpg' | wc -l)
  echo "  OK    ${FLICKR_IMAGE_ROOT}/flickr30k-images (${n} .jpg files; the full release has 31,783)"
else
  echo "  FAIL  ${FLICKR_IMAGE_ROOT}/flickr30k-images not found."
  echo "        Set FLICKR_IMAGE_ROOT in env.sh to the directory that *contains* flickr30k-images/."
  exit 1
fi

echo
echo "Step 1 complete. Next:  bash scripts/02_build_tasks.sh"
