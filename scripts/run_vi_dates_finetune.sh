#!/usr/bin/env bash
set -euo pipefail

# Host launcher for the date fine-tune: add date sentences to the pilot data,
# then continue the pilot predictor. Run after run_vi_pilot.sh; same isolation.
# BASE_CKPT (a path inside the container) picks another predictor to continue.
source "$(dirname "${BASH_SOURCE[0]}")/vi_env.sh"
if [[ "${SMOKE:-0}" == 1 ]]; then
  RUN_NAME="${RUN_NAME:-dates-smoke}"; PILOT_RUN="${PILOT_RUN:-smoke}"
  COUNT=4; HOLDOUT=4; S1_MORE=20; S2_MORE=20; WARMUP=5
else
  RUN_NAME="${RUN_NAME:-dates}"; PILOT_RUN="${PILOT_RUN:-run}"
  COUNT="${DATE_SENTENCES:-600}"; HOLDOUT=20
  S1_MORE="${STAGE1_STEPS:-5000}"; S2_MORE="${STAGE2_STEPS:-30000}"; WARMUP=500
fi
BASE="${BASE_CKPT:-/pilot/$PILOT_RUN/stage2/checkpoints/v03_s2_latest.pt}"
require_file "$TEACHER_DIR/onnx/bambu_synth.onnx" "run scripts/fetch_vi_assets.sh"
require_file "$PILOT_DIR/$PILOT_RUN/features/features_meta.json" "run scripts/run_vi_pilot.sh first"
CONTAINER_NAME="${CONTAINER_NAME:-chotu-vi-$RUN_NAME}"

if [[ "${DETACH:-0}" == 1 ]]; then RUN_MODE=(-d); else RUN_MODE=(--rm -i); fi
docker run "${RUN_MODE[@]}" --name "$CONTAINER_NAME" --network none --cap-drop ALL \
  --security-opt no-new-privileges --user "$RUN_USER" --cpus "$CPUS" \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=2g --pids-limit 256 \
  -v "$HOST_REPO_DIR:/repo:ro" -v "$HOST_DATA_DIR/$TEACHER_NAME:/teacher:ro" \
  -v "$HOST_DATA_DIR/pilot:/pilot:rw" -w /repo \
  -e COUNT="$COUNT" -e HOLDOUT="$HOLDOUT" -e S1_MORE="$S1_MORE" -e S2_MORE="$S2_MORE" \
  -e WARMUP="$WARMUP" -e BASE="$BASE" -e PILOT_RUN="/pilot/$PILOT_RUN" -e PYTHONPATH=/repo/src:/repo -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e RUN_DIR="/pilot/$RUN_NAME" \
  --entrypoint bash "$IMAGE" -lc '
set -euo pipefail
VOICES=vi_nu6_nam,vi_nam8_nam
BASE_STEP=$(python3 -c "import sys, torch; print(torch.load(sys.argv[1], map_location=\"cpu\", weights_only=False)[\"step\"])" $BASE)
mkdir -p $RUN_DIR
python3 scripts/make_vi_date_sentences.py --out $RUN_DIR/date_train.csv \
  --holdout-out $RUN_DIR/date_holdout.csv --count $COUNT --holdout-count $HOLDOUT
for part in train holdout; do
  python3 data/generate_vi_dataset.py --input $RUN_DIR/date_$part.csv --out-dir $RUN_DIR/$part \
    --teacher-dir /teacher --target-hours 0 --voices $VOICES --workers 4 --threads-per-worker 4
  # Reuse the pilot energy normalization so old and new features share one scale.
  mkdir -p $RUN_DIR/features_$part
  [[ -f $RUN_DIR/features_$part/features_meta.json ]] ||
    cp $PILOT_RUN/features/features_meta.json $RUN_DIR/features_$part/
  python3 data/extract_features.py --manifest $RUN_DIR/$part/manifest.jsonl \
    --out-dir $RUN_DIR/features_$part --workers 16 --compress --resume --voices $VOICES
done
# Features of the general holdout from the pilot run, for the before/after check.
mkdir -p $RUN_DIR/features_general
cp $PILOT_RUN/features/features_meta.json $RUN_DIR/features_general/
python3 data/extract_features.py --manifest $PILOT_RUN/holdout/manifest.jsonl \
  --out-dir $RUN_DIR/features_general --workers 16 --compress --resume --voices $VOICES
# Pilot clips whose text the date rule rewrites were voiced the old way: leave them out.
python3 - <<PY
import json, os, sys
sys.path.insert(0, "/repo/data")
from vi_dates import say_dates
run, pilot = os.environ["RUN_DIR"], os.environ["PILOT_RUN"]
old = [l for l in open(pilot + "/features/manifest_with_feats.jsonl", encoding="utf-8") if l.strip()]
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
for set in general:$RUN_DIR/features_general dates:$RUN_DIR/features_holdout; do
  python3 scripts/eval_vi_finetune.py --manifest ${set#*:}/manifest_with_feats.jsonl \
    --checkpoint before=$BASE --checkpoint after=$S2_CK --release /pilot/chotu_tts_v0_3.pt \
    --out-dir $RUN_DIR/eval_${set%%:*} --voices $VOICES
done
echo "[dates finetune] done"
'
