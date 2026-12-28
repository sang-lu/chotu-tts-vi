#!/usr/bin/env bash
set -euo pipefail

# Host launcher. The image has the Python stack; the container has no network,
# capabilities, host secrets, or Docker socket. /data on OpenBot maps to this
# host root on the Docker daemon.
HOST_DATA_ROOT="${HOST_DATA_ROOT:-/data/docker-data/openbot-personal}"
IMAGE="${PILOT_IMAGE:-chotu-tts-samples:local}"
REPO_HOST="$HOST_DATA_ROOT/Source/chotu-tts-vi"
TEACHER_HOST="$HOST_DATA_ROOT/OpenBot/Shared/chotu-tts-vi/bambu-breeze-53ef1c1"
PILOT_HOST="$HOST_DATA_ROOT/OpenBot/Shared/chotu-tts-vi/pilot"
# The same files as seen by this shell: /data inside OpenBot, HOST_DATA_ROOT on the host.
LOCAL_DATA_ROOT="${LOCAL_DATA_ROOT:-/data}"
[[ -d "$LOCAL_DATA_ROOT/Source/chotu-tts-vi" ]] || LOCAL_DATA_ROOT="$HOST_DATA_ROOT"
PILOT_LOCAL="$LOCAL_DATA_ROOT/OpenBot/Shared/chotu-tts-vi/pilot"
# Smoke and real runs never share outputs, so smoke checkpoints are never resumed.
if [[ "${SMOKE:-0}" == 1 ]]; then RUN_NAME="${RUN_NAME:-smoke}"; else RUN_NAME="${RUN_NAME:-run}"; fi
CONTAINER_NAME="${CONTAINER_NAME:-chotu-vi-pilot-$RUN_NAME}"
VOICES="vi_nu6_nam,vi_nam8_nam"

if [[ ! -d "$LOCAL_DATA_ROOT/Source/chotu-tts-vi" || ! -d "$LOCAL_DATA_ROOT/OpenBot/Shared/chotu-tts-vi/bambu-breeze-53ef1c1" ]]; then
  echo "Expected repo and pinned Bambu snapshot below HOST_DATA_ROOT=$HOST_DATA_ROOT" >&2
  exit 2
fi
mkdir -p "$PILOT_LOCAL/input" "$PILOT_LOCAL/$RUN_NAME"
if [[ ! -f "$PILOT_LOCAL/chotu_tts_v0_3.pt" ]]; then
  echo "Missing v0.3 release checkpoint: $PILOT_LOCAL/chotu_tts_v0_3.pt" >&2
  echo "Place the official chotu_tts_v0_3.pt there before running (Apache-2.0)." >&2
  exit 2
fi

if [[ "${SMOKE:-0}" == 1 ]]; then
  TEXT_IN=/repo/data/vi_pilot_smoke.csv
  TARGET_HOURS=0
  GEN_LIMIT="${GEN_LIMIT:-4}"
  HOLDOUT_LIMIT="${HOLDOUT_LIMIT:-2}"
  S1="${STAGE1_STEPS:-20}"
  S2="${STAGE2_STEPS:-40}"
  S3="${STAGE3_STEPS:-20}"
else
  TEXT_IN=/pilot/input/vi_sentences.tsv
  TARGET_HOURS="${HOURS_PER_VOICE:-5}"
  GEN_LIMIT="${GEN_LIMIT:-0}"
  HOLDOUT_LIMIT="${HOLDOUT_LIMIT:-20}"
  S1="${STAGE1_STEPS:-10000}"
  S2="${STAGE2_STEPS:-40000}"
  S3="${STAGE3_STEPS:-20000}"
fi

if [[ "${SMOKE:-0}" != 1 && ! -f "$PILOT_LOCAL/input/vi_sentences.tsv" ]]; then
  echo "Build $PILOT_LOCAL/input/vi_sentences.tsv with scripts/prepare_vi_sentences.py" >&2
  exit 2
fi

export PATH="/data/.local/bin:$PATH"
# DETACH=1 keeps the container running in the background; follow it with "docker logs -f".
if [[ "${DETACH:-0}" == 1 ]]; then RUN_MODE=(-d); else RUN_MODE=(--rm -i); fi
docker run "${RUN_MODE[@]}" --name "$CONTAINER_NAME" --network none --cap-drop ALL \
  --security-opt no-new-privileges --user 1000:1000 --cpus 16 \
  --read-only --tmpfs /tmp:rw,nosuid,nodev,noexec,size=2g --pids-limit 256 \
  -v "$REPO_HOST:/repo:ro" -v "$TEACHER_HOST:/teacher:ro" \
  -v "$PILOT_HOST:/pilot:rw" -w /repo \
  -e VOICES="$VOICES" -e TEXT_IN="$TEXT_IN" -e TARGET_HOURS="$TARGET_HOURS" \
  -e GEN_LIMIT="$GEN_LIMIT" -e HOLDOUT_LIMIT="$HOLDOUT_LIMIT" \
  -e S1="$S1" -e S2="$S2" -e S3="$S3" -e SMOKE="${SMOKE:-0}" \
  -e PYTHONPATH=/repo/src:/repo -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e RUN_DIR="/pilot/$RUN_NAME" \
  --entrypoint bash "$IMAGE" -lc '
set -euo pipefail
python3 data/generate_vi_dataset.py --input "$TEXT_IN" --out-dir $RUN_DIR/train \
  --supplemental-input /repo/data/vi_pilot_smoke.csv \
  --exclude-input /repo/data/vi_pilot_holdout.csv \
  --teacher-dir /teacher --target-hours "$TARGET_HOURS" --voices "$VOICES" \
  --workers 4 --threads-per-worker 4 ${GEN_LIMIT:+--limit "$GEN_LIMIT"}
python3 data/generate_vi_dataset.py --input /repo/data/vi_pilot_holdout.csv \
  --out-dir $RUN_DIR/holdout --teacher-dir /teacher --target-hours 0 \
  --voices "$VOICES" --workers 4 --threads-per-worker 4 --limit "$HOLDOUT_LIMIT"
python3 data/extract_features.py --manifest $RUN_DIR/train/manifest.jsonl \
  --out-dir $RUN_DIR/features --workers 16 --compress --resume --voices "$VOICES"
# Stage 2 crops must cover whole sentences (upstream default 96 frames is 1.2 s).
# Stage 3 keeps the predictor frozen: joint GAN training destroyed its pitch output.
S1_CK=$RUN_DIR/stage1/checkpoints/v03_s1_latest.pt
S2_CK=$RUN_DIR/stage2/checkpoints/v03_s2_latest.pt
S3_CK=$RUN_DIR/stage3/checkpoints/v03_s3_latest.pt
SAMPLE_LIMIT=$((HOLDOUT_LIMIT * 2))
if [[ -f "$S1_CK" ]]; then
  python3 training/train.py --manifest $RUN_DIR/features/manifest_with_feats.jsonl \
    --out-dir $RUN_DIR/stage1 --stage 1 --steps "$S1" --batch-size 16 \
    --threads 16 --save-every 1000 --resume "$S1_CK"
else
  python3 training/train.py --manifest $RUN_DIR/features/manifest_with_feats.jsonl \
    --out-dir $RUN_DIR/stage1 --stage 1 --steps "$S1" --batch-size 16 \
    --threads 16 --save-every 1000
fi
if [[ -f "$S2_CK" ]]; then S2_BASE="$S2_CK"; else S2_BASE="$S1_CK"; fi
python3 training/train.py --manifest $RUN_DIR/features/manifest_with_feats.jsonl \
  --out-dir $RUN_DIR/stage2 --stage 2 --steps "$S2" --batch-size 8 \
  --crop-frames 400 --lr 5e-4 --threads 16 --save-every 1000 --resume "$S2_BASE"
if [[ -f "$S3_CK" ]]; then
  python3 training/train_vocoder.py --manifest $RUN_DIR/features/manifest_with_feats.jsonl \
    --out-dir $RUN_DIR/stage3 --steps "$S3" --batch-size 4 --disc-size small \
    --freeze-pred-steps "$S3" --threads 16 --save-every 1000 --resume "$S3_CK"
else
  python3 training/train_vocoder.py --manifest $RUN_DIR/features/manifest_with_feats.jsonl \
    --out-dir $RUN_DIR/stage3 --steps "$S3" --batch-size 4 --disc-size small \
    --freeze-pred-steps "$S3" --threads 16 --save-every 1000 --init-ckpt /pilot/chotu_tts_v0_3.pt \
    --init-predictor "$S2_CK"
fi
python3 scripts/sample_vi_pilot.py --manifest $RUN_DIR/holdout/manifest.jsonl \
  --checkpoint "$S3_CK" --out-dir $RUN_DIR/samples --voices "$VOICES" \
  --threads 16 --limit "$SAMPLE_LIMIT"
'
