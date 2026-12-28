#!/usr/bin/env bash
set -euo pipefail

# Host launcher for the date fine-tune: add date sentences to the pilot data,
# then continue the best predictor. Same isolation as run_vi_pilot.sh.
HOST_DATA_ROOT="${HOST_DATA_ROOT:-/data/docker-data/openbot-personal}"
IMAGE="${PILOT_IMAGE:-chotu-tts-samples:local}"
REPO_HOST="$HOST_DATA_ROOT/Source/chotu-tts-vi"
TEACHER_HOST="$HOST_DATA_ROOT/OpenBot/Shared/chotu-tts-vi/bambu-breeze-53ef1c1"
PILOT_HOST="$HOST_DATA_ROOT/OpenBot/Shared/chotu-tts-vi/pilot"
if [[ "${SMOKE:-0}" == 1 ]]; then
  RUN_NAME="${RUN_NAME:-dates-smoke}"; COUNT=4; HOLDOUT=4; S1_MORE=20; S2_MORE=20; WARMUP=5
else
  RUN_NAME="${RUN_NAME:-dates}"; COUNT="${DATE_SENTENCES:-600}"; HOLDOUT=20
  S1_MORE="${STAGE1_STEPS:-5000}"; S2_MORE="${STAGE2_STEPS:-30000}"; WARMUP=500
fi
CONTAINER_NAME="${CONTAINER_NAME:-chotu-vi-$RUN_NAME}"

export PATH="/data/.local/bin:$PATH"
if [[ "${DETACH:-0}" == 1 ]]; then RUN_MODE=(-d); else RUN_MODE=(--rm -i); fi
docker run "${RUN_MODE[@]}" --name "$CONTAINER_NAME" --network none --cap-drop ALL \
  --security-opt no-new-privileges --user 1000:1000 --cpus 16 \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=2g --pids-limit 256 \
  -v "$REPO_HOST:/repo:ro" -v "$TEACHER_HOST:/teacher:ro" \
  -v "$PILOT_HOST:/pilot:rw" -w /repo \
  -e COUNT="$COUNT" -e HOLDOUT="$HOLDOUT" -e S1_MORE="$S1_MORE" -e S2_MORE="$S2_MORE" \
  -e WARMUP="$WARMUP" -e PYTHONPATH=/repo/src:/repo -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e RUN_DIR="/pilot/$RUN_NAME" \
  --entrypoint bash "$IMAGE" -lc '
set -euo pipefail
VOICES=vi_nu6_nam,vi_nam8_nam
BASE=/pilot/run/probe_crop/stage2/checkpoints/v03_s2_step55000.pt
BASE_STEP=55000
mkdir -p $RUN_DIR
python3 scripts/make_vi_date_sentences.py --out $RUN_DIR/date_train.csv \
  --holdout-out $RUN_DIR/date_holdout.csv --count $COUNT --holdout-count $HOLDOUT
for part in train holdout; do
  python3 data/generate_vi_dataset.py --input $RUN_DIR/date_$part.csv --out-dir $RUN_DIR/$part \
    --teacher-dir /teacher --target-hours 0 --voices $VOICES --workers 4 --threads-per-worker 4
  # Reuse the pilot energy normalization so old and new features share one scale.
  mkdir -p $RUN_DIR/features_$part
  [[ -f $RUN_DIR/features_$part/features_meta.json ]] ||
    cp /pilot/run/features/features_meta.json $RUN_DIR/features_$part/
  python3 data/extract_features.py --manifest $RUN_DIR/$part/manifest.jsonl \
    --out-dir $RUN_DIR/features_$part --workers 16 --compress --resume --voices $VOICES
done
# Pilot clips whose text the date rule rewrites were voiced the old way: leave them out.
python3 - <<PY
import json, os, sys
sys.path.insert(0, "/repo/data")
from vi_dates import say_dates
run = os.environ["RUN_DIR"]
old = [l for l in open("/pilot/run/features/manifest_with_feats.jsonl", encoding="utf-8") if l.strip()]
kept = [l for l in old if say_dates(json.loads(l)["text"]) == json.loads(l)["text"]]
new = [l for l in open(run + "/features_train/manifest_with_feats.jsonl", encoding="utf-8") if l.strip()]
open(run + "/manifest.jsonl", "w", encoding="utf-8").writelines(kept + new)
print(f"pilot={len(kept)} dropped={len(old) - len(kept)} dates={len(new)}")
PY
# Durations come from the duration head, which stage 2 freezes: tune it first.
S1_END=$((BASE_STEP + S1_MORE)); S2_END=$((S1_END + S2_MORE))
S1_CK=$RUN_DIR/stage1/checkpoints/v03_s1_latest.pt
S2_CK=$RUN_DIR/stage2/checkpoints/v03_s2_latest.pt
if [[ -f $S1_CK ]]; then S1_FROM=$S1_CK; else S1_FROM=$BASE; fi
python3 training/train.py --manifest $RUN_DIR/manifest.jsonl --out-dir $RUN_DIR/stage1 \
  --stage 1 --stage1-scope head --steps $S1_END --batch-size 16 --lr 1e-4 \
  --threads 16 --save-every 1000 --resume $S1_FROM
if [[ -f $S2_CK ]]; then S2_FROM=$S2_CK; else S2_FROM=$S1_CK; fi
python3 training/train.py --manifest $RUN_DIR/manifest.jsonl --out-dir $RUN_DIR/stage2 \
  --stage 2 --steps $S2_END --batch-size 8 --crop-frames 400 --lr 3e-4 \
  --warmup-steps $WARMUP --threads 16 --save-every 1000 --resume $S2_FROM
# Old general holdout and new date holdout, before and after.
for set in general:/pilot/run/diagnose/features dates:$RUN_DIR/features_holdout; do
  python3 scripts/eval_vi_finetune.py --manifest ${set#*:}/manifest_with_feats.jsonl \
    --checkpoint before=$BASE --checkpoint after=$S2_CK --release /pilot/chotu_tts_v0_3.pt \
    --out-dir $RUN_DIR/eval_${set%%:*} --voices $VOICES
done
echo "[dates finetune] done"
'
