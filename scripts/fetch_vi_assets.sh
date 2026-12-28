#!/usr/bin/env bash
set -euo pipefail

# Download everything the Vietnamese scripts need into VI_DATA_DIR. This is the
# only step that needs network access. SKIP_VIENEU=1 leaves out the VieNeu
# model, which only run_vi_vieneu_finetune.sh uses.
source "$(dirname "${BASH_SOURCE[0]}")/vi_env.sh"
mkdir -p "$TEACHER_DIR" "$PILOT_DIR/input" "$VI_DATA_DIR/vieneu-cache"
CONTAINER=(--rm -i --cap-drop ALL --security-opt no-new-privileges --user "$RUN_USER"
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1)

docker run "${CONTAINER[@]}" --tmpfs /tmp -e HF_HOME=/tmp/hf \
  -v "$HOST_DATA_DIR:/data:rw" -v "$HOST_REPO_DIR:/repo:ro" "$IMAGE" python3 - <<'PY'
import hashlib
import subprocess
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

data = Path("/data")
snapshot_download(
    "Achilles822/bambu-breeze",
    revision="53ef1c1b81d01ba277741dbb8bfc3ab4ab722548",
    local_dir=data / "bambu-breeze-53ef1c1",
    allow_patterns=["README.md", "VOICES.md", "code/*", "voices/*", "onnx/bambu_bert.onnx",
                    "onnx/bambu_synth.onnx", "weights/asr_aligner.pth"],
)
hf_hub_download("KingNish/Chotu-TTS-v0.3", "chotu_tts_v0_3.pt",
                revision="662392cb74844d8e829ca5a0a444a9cab77346ee", local_dir=data / "pilot")

sources = data / "pilot/input"
common_voice = sources / "common_voice_vi_sentence-collector.txt"
tatoeba = sources / "tatoeba_vie_sentences.tsv.bz2"
for url, path in (
    ("https://raw.githubusercontent.com/common-voice/common-voice/"
     "154dda177b3c45db8423b4f970bd131490b224b1/server/data/vi/sentence-collector.txt", common_voice),
    ("https://downloads.tatoeba.org/exports/per_language/vie/vie_sentences.tsv.bz2", tatoeba),
):
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "chotu-tts-vi"})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    print(f"{path.name}: sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
if not (sources / "vi_sentences.tsv").exists():
    subprocess.run(["python3", "/repo/scripts/prepare_vi_sentences.py", "--common-voice", common_voice,
                    "--tatoeba", tatoeba, "--out", sources / "vi_sentences.tsv"], check=True)
PY

if [[ "${SKIP_VIENEU:-0}" != 1 ]]; then
  docker run "${CONTAINER[@]}" --tmpfs /tmp -e HF_HOME=/cache \
    -v "$HOST_DATA_DIR/vieneu-cache:/cache:rw" "$VIENEU_IMAGE" \
    python -c 'from vieneu import Vieneu; Vieneu()'
fi
echo "[fetch] done: $VI_DATA_DIR"
