#!/usr/bin/env bash
set -euo pipefail

# Host launcher: VieNeu preset voices as teacher, then continue a predictor on
# that data only (the two speaker slots take the new voices), fine-tune the
# vocoder and export one model file. Run after run_vi_dates_finetune.sh.
# Stages: duration head, decoder, the whole predictor (text encoder too), then
# the vocoder. Same isolation as run_vi_pilot.sh.
# SKIP_SYNTH=1 reuses audio that already exists. Sentence lists in
# pilot/vieneu/input/{train,extra,holdout}.csv are built once if missing.
source "$(dirname "${BASH_SOURCE[0]}")/vi_env.sh"
if [[ "${SMOKE:-0}" == 1 ]]; then
  DATA_NAME=vieneu-smoke; PILOT_RUN="${PILOT_RUN:-smoke}"; DATES_RUN="${DATES_RUN:-dates-smoke}"
  GENERAL=4; EXTRA=2; SYNTH_LIMIT=8; WARMUP=5
  S1_MORE=20; S2_MORE=20; S3_MORE=20; VOC_STEPS=20
else
  DATA_NAME=vieneu; PILOT_RUN="${PILOT_RUN:-run}"; DATES_RUN="${DATES_RUN:-dates}"
  GENERAL=4000; EXTRA=11000; SYNTH_LIMIT=0; WARMUP=500
  S1_MORE="${STAGE1_STEPS:-5000}"; S2_MORE="${STAGE2_STEPS:-40000}"
  S3_MORE="${STAGE3_STEPS:-40000}"; VOC_STEPS="${VOCODER_STEPS:-20000}"
fi
# Predictor to continue from (path inside the container).
BASE="${BASE_CKPT:-/pilot/$DATES_RUN/stage2/checkpoints/v03_s2_latest.pt}"
RUN_NAME="${RUN_NAME:-big}"
CONTAINER_NAME="${CONTAINER_NAME:-chotu-vi-$DATA_NAME}"

require_file "$TEACHER_DIR/weights/asr_aligner.pth" "run scripts/fetch_vi_assets.sh"
require_file "$PILOT_DIR/chotu_tts_v0_3.pt" "run scripts/fetch_vi_assets.sh"
require_file "$PILOT_DIR/$PILOT_RUN/features/features_meta.json" "run scripts/run_vi_pilot.sh first"

ISOLATION=(--network none --cap-drop ALL --security-opt no-new-privileges --user "$RUN_USER"
  --cpus "$CPUS" --read-only --pids-limit 512
  -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1
  -e OPENBLAS_NUM_THREADS=1 -v "$HOST_REPO_DIR:/repo:ro" -v "$HOST_DATA_DIR/pilot:/pilot:rw")

if [[ "${SKIP_SYNTH:-0}" != 1 ]]; then
  if [[ ! -f "$PILOT_DIR/$DATA_NAME/input/train.csv" ]]; then
    require_file "$PILOT_DIR/$DATES_RUN/date_train.csv" "run scripts/run_vi_dates_finetune.sh first"
    docker run --rm "${ISOLATION[@]}" --tmpfs /tmp "$IMAGE" \
      python3 /repo/scripts/make_vi_vieneu_lists.py --sentences /pilot/input/vi_sentences.tsv \
      --dates "/pilot/$DATES_RUN/date_train.csv" --date-holdout "/pilot/$DATES_RUN/date_holdout.csv" \
      --holdout /repo/data/vi_pilot_holdout.csv --out-dir "/pilot/$DATA_NAME/input" \
      --general "$GENERAL" --extra "$EXTRA"
  fi
  [[ -d "$VI_DATA_DIR/vieneu-cache/hub" ]] ||
    { echo "Missing VieNeu model, run scripts/fetch_vi_assets.sh" >&2; exit 2; }
  docker run --rm "${ISOLATION[@]}" --tmpfs /tmp -e HOME=/tmp -e HF_HOME=/cache -e OMP_NUM_THREADS=2 \
    -e LISTS="/pilot/$DATA_NAME" -e LIMIT="$SYNTH_LIMIT" \
    -v "$HOST_DATA_DIR/vieneu-cache:/cache:ro" "$VIENEU_IMAGE" sh -c '
    python /repo/data/generate_vieneu_dataset.py synth --input $LISTS/input/train.csv \
      --input $LISTS/input/extra.csv --out-dir $LISTS/train --limit $LIMIT \
      --workers 8 --threads-per-worker 2 || exit 1
    python /repo/data/generate_vieneu_dataset.py synth --input $LISTS/input/holdout.csv \
      --out-dir $LISTS/holdout --limit $LIMIT --workers 8 --threads-per-worker 2'
fi

if [[ "${DETACH:-0}" == 1 ]]; then RUN_MODE=(-d); else RUN_MODE=(--rm -i); fi
docker run "${RUN_MODE[@]}" --name "$CONTAINER_NAME" "${ISOLATION[@]}" \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=2g -w /repo \
  -v "$HOST_DATA_DIR/$TEACHER_NAME:/teacher:ro" \
  -e S1_MORE="$S1_MORE" -e S2_MORE="$S2_MORE" -e S3_MORE="$S3_MORE" \
  -e VOC_STEPS="$VOC_STEPS" -e WARMUP="$WARMUP" -e BASE="$BASE" \
  -e DATA_DIR="/pilot/$DATA_NAME" -e PILOT_RUN="/pilot/$PILOT_RUN" -e RUN_NAME="$RUN_NAME" \
  -e PYTHONPATH=/repo/src:/repo -e OMP_NUM_THREADS=1 \
  -e TRANSFORMERS_OFFLINE=1 --entrypoint bash "$IMAGE" -lc '
set -euo pipefail
RUN_DIR=$DATA_DIR/$RUN_NAME
VOICES=vieneu_thuc_doan,vieneu_adam
BASE_STEP=$(python3 -c "import sys, torch; print(torch.load(sys.argv[1], map_location=\"cpu\", weights_only=False)[\"step\"])" $BASE)
for part in train holdout; do
  python3 data/generate_vieneu_dataset.py align --out-dir $DATA_DIR/$part --teacher-dir /teacher
  FEATS=$DATA_DIR/features2_$part
  # Keep the energy normalization of the base checkpoint and release vocoder.
  mkdir -p $FEATS
  [[ -f $FEATS/features_meta.json ]] || cp $PILOT_RUN/features/features_meta.json $FEATS/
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
V_CK=$RUN_DIR/vocoder/checkpoints/v03_s3_latest.pt
# Durations come from the duration head, which stage 2 freezes: tune it first.
python3 training/train.py --manifest $MANIFEST --out-dir $RUN_DIR/stage1 \
  --stage 1 --stage1-scope head --steps $S1_END --batch-size 16 --lr 1e-4 \
  --threads 16 --save-every 1000 --resume $(from $S1_CK $BASE)
python3 training/train.py --manifest $MANIFEST --out-dir $RUN_DIR/stage2 \
  --stage 2 --steps $S2_END --batch-size 8 --crop-frames 400 --lr 3e-4 \
  --warmup-steps $WARMUP --threads 16 --save-every 1000 --resume $(from $S2_CK $S1_CK)
python3 training/train.py --manifest $MANIFEST --out-dir $RUN_DIR/stage3 \
  --stage 3 --steps $S3_END --batch-size 8 --crop-frames 400 --lr 1e-4 \
  --warmup-steps $WARMUP --threads 16 --save-every 1000 --resume $(from $S3_CK $S2_CK)
# Vocoder: fine-tune the release vocoder on teacher features, predictor frozen.
if [[ -f $V_CK ]]; then
  VOC_FROM=(--resume $V_CK)
else
  VOC_FROM=(--init-ckpt /pilot/chotu_tts_v0_3.pt --init-predictor $S3_CK)
fi
python3 training/train_vocoder.py --manifest $MANIFEST --out-dir $RUN_DIR/vocoder \
  --steps $VOC_STEPS --batch-size 4 --disc-size small --freeze-pred-steps $VOC_STEPS \
  --threads 16 --save-every 1000 "${VOC_FROM[@]}"
python3 scripts/export_vi_model.py --predictor $S3_CK --vocoder $V_CK \
  --out $RUN_DIR/chotu_vi_vieneu.pt
python3 scripts/eval_vi_finetune.py --manifest $DATA_DIR/features2_holdout/manifest_with_feats.jsonl \
  --checkpoint before=$BASE --checkpoint decoder=$S2_CK --checkpoint full=$S3_CK \
  --release /pilot/chotu_tts_v0_3.pt --out-dir $RUN_DIR/eval --voices $VOICES
echo "[vieneu finetune] done"
'
