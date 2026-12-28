#!/usr/bin/env bash
set -euo pipefail

# Speak Vietnamese text with a trained model, in an isolated container.
# Usage: scripts/run_vi_speak.sh "Xin chào" [thuc-doan|adam] [name.wav]
# The model is read from VI_DATA_DIR/$MODEL_REL, audio goes to VI_DATA_DIR/out/.
source "$(dirname "${BASH_SOURCE[0]}")/vi_env.sh"
TEXT="${1:?Usage: run_vi_speak.sh \"text\" [thuc-doan|adam] [name.wav]}"
VOICE="${2:-thuc-doan}"
NAME="$(basename "${3:-$VOICE.wav}")"
MODEL_REL="${MODEL_REL:-model/chotu_vi_vieneu.pt}"
require_file "$VI_DATA_DIR/$MODEL_REL" "copy a trained model there or set MODEL_REL"
require_file "$TEACHER_DIR/code/may_kokoro/tokens.py" "run scripts/fetch_vi_assets.sh"
mkdir -p "$VI_DATA_DIR/out"

docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --user "$RUN_USER" \
  --read-only --tmpfs /tmp -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
  -e PYTHONPATH=/bambu:/bambu/src:/repo/src:/repo:/repo/data:/repo/scripts \
  -v "$HOST_REPO_DIR:/repo:ro" -v "$HOST_DATA_DIR/$TEACHER_NAME/code:/bambu:ro" \
  -v "$HOST_DATA_DIR/$MODEL_REL:/model.pt:ro" -v "$HOST_DATA_DIR/out:/out:rw" "$IMAGE" \
  python3 /repo/scripts/speak_vi.py --model /model.pt --voice "$VOICE" --out "/out/$NAME" "$TEXT"
echo "Saved on this machine: $VI_DATA_DIR/out/$NAME"
