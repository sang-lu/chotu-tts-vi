#!/usr/bin/env bash
set -euo pipefail

# Host launcher: VieNeu preset voices as teacher, then continue a predictor on
# that data only (the two speaker slots take the new voices). Text lists:
# <pilot>/vieneu/input/{train,extra,holdout}.csv. Same isolation as
# run_vi_pilot.sh. SKIP_SYNTH=1 reuses audio that already exists.
# Stages: duration head, decoder, then the whole predictor (text encoder too).
HOST_DATA_ROOT="${HOST_DATA_ROOT:-/data/docker-data/openbot-personal}"
IMAGE="${PILOT_IMAGE:-chotu-tts-samples:local}"
VIENEU_IMAGE="${VIENEU_IMAGE:-chotu-tts-vieneu:local}"
SHARED_HOST="$HOST_DATA_ROOT/OpenBot/Shared/chotu-tts-vi"
REPO_HOST="$HOST_DATA_ROOT/Source/chotu-tts-vi"
S1_MORE="${STAGE1_STEPS:-5000}"; S2_MORE="${STAGE2_STEPS:-40000}"; S3_MORE="${STAGE3_STEPS:-40000}"
# Predictor to continue from (path inside the container) and its step count.
BASE="${BASE_CKPT:-/pilot/vieneu/stage2/checkpoints/v03_s2_step125000.pt}"
BASE_STEP="${BASE_STEP:-125000}"
RUN_NAME="${RUN_NAME:-big}"
CONTAINER_NAME="${CONTAINER_NAME:-chotu-vi-vieneu}"

export PATH="/data/.local/bin:$PATH"
ISOLATION=(--network none --cap-drop ALL --security-opt no-new-privileges --user 1000:1000
  --cpus 16 --read-only --pids-limit 512
  -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1
  -e OPENBLAS_NUM_THREADS=1 -v "$REPO_HOST:/repo:ro" -v "$SHARED_HOST/pilot:/pilot:rw")

if [[ "${SKIP_SYNTH:-0}" != 1 ]]; then
  docker run --rm "${ISOLATION[@]}" --tmpfs /tmp -e HOME=/tmp -e HF_HOME=/cache -e OMP_NUM_THREADS=2 \
    -v "$SHARED_HOST/vieneu-cache:/cache:ro" "$VIENEU_IMAGE" sh -c '
    python /repo/data/generate_vieneu_dataset.py synth --input /pilot/vieneu/input/train.csv \
      --input /pilot/vieneu/input/extra.csv --out-dir /pilot/vieneu/train \
      --workers 8 --threads-per-worker 2 || exit 1
    python /repo/data/generate_vieneu_dataset.py synth --input /pilot/vieneu/input/holdout.csv \
      --out-dir /pilot/vieneu/holdout --workers 8 --threads-per-worker 2'
fi

if [[ "${DETACH:-0}" == 1 ]]; then RUN_MODE=(-d); else RUN_MODE=(--rm -i); fi
docker run "${RUN_MODE[@]}" --name "$CONTAINER_NAME" "${ISOLATION[@]}" \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=2g -w /repo \
  -v "$SHARED_HOST/bambu-breeze-53ef1c1:/teacher:ro" \
  -e S1_MORE="$S1_MORE" -e S2_MORE="$S2_MORE" -e S3_MORE="$S3_MORE" \
  -e BASE="$BASE" -e BASE_STEP="$BASE_STEP" -e RUN_NAME="$RUN_NAME" \
  -e PYTHONPATH=/repo/src:/repo -e OMP_NUM_THREADS=1 \
  -e TRANSFORMERS_OFFLINE=1 --entrypoint bash "$IMAGE" -lc '
set -euo pipefail
DATA_DIR=/pilot/vieneu
RUN_DIR=$DATA_DIR/$RUN_NAME
VOICES=vieneu_thuc_doan,vieneu_adam
for part in train holdout; do
  python3 data/generate_vieneu_dataset.py align --out-dir $DATA_DIR/$part --teacher-dir /teacher
  FEATS=$DATA_DIR/features2_$part
  # Keep the energy normalization of the base checkpoint and release vocoder.
  mkdir -p $FEATS
  [[ -f $FEATS/features_meta.json ]] || cp /pilot/run/features/features_meta.json $FEATS/
  # The per-frame F0 estimator doubles the pitch of the low male voice.
  python3 data/extract_features.py --manifest $DATA_DIR/$part/manifest.jsonl \
    --out-dir $FEATS --workers 16 --compress --resume --voices $VOICES --f0-tracker viterbi
done
MANIFEST=$DATA_DIR/features2_train/manifest_with_feats.jsonl
S1_END=$((BASE_STEP + S1_MORE)); S2_END=$((S1_END + S2_MORE)); S3_END=$((S2_END + S3_MORE))
# Resume each stage from its own checkpoint, else from the previous stage.
from() { if [[ -f $1 ]]; then echo $1; else echo $2; fi; }
S1_CK=$RUN_DIR/stage1/checkpoints/v03_s1_latest.pt
S2_CK=$RUN_DIR/stage2/checkpoints/v03_s2_latest.pt
S3_CK=$RUN_DIR/stage3/checkpoints/v03_s3_latest.pt
# Durations come from the duration head, which stage 2 freezes: tune it first.
python3 training/train.py --manifest $MANIFEST --out-dir $RUN_DIR/stage1 \
  --stage 1 --stage1-scope head --steps $S1_END --batch-size 16 --lr 1e-4 \
  --threads 16 --save-every 1000 --resume $(from $S1_CK $BASE)
python3 training/train.py --manifest $MANIFEST --out-dir $RUN_DIR/stage2 \
  --stage 2 --steps $S2_END --batch-size 8 --crop-frames 400 --lr 3e-4 \
  --warmup-steps 500 --threads 16 --save-every 1000 --resume $(from $S2_CK $S1_CK)
python3 training/train.py --manifest $MANIFEST --out-dir $RUN_DIR/stage3 \
  --stage 3 --steps $S3_END --batch-size 8 --crop-frames 400 --lr 1e-4 \
  --warmup-steps 500 --threads 16 --save-every 1000 --resume $(from $S3_CK $S2_CK)
python3 scripts/eval_vi_finetune.py --manifest $DATA_DIR/features2_holdout/manifest_with_feats.jsonl \
  --checkpoint before=$BASE --checkpoint decoder=$S2_CK --checkpoint full=$S3_CK \
  --release /pilot/chotu_tts_v0_3.pt --out-dir $RUN_DIR/eval --voices $VOICES
echo "[vieneu finetune] done"
'
