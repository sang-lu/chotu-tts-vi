# Paths and container settings shared by the Vietnamese launchers. Source this file.
#
# Everything that is downloaded or produced lives in VI_DATA_DIR:
#   bambu-breeze-53ef1c1/  Bambu Breeze teacher and Vietnamese text frontend
#   vieneu-cache/          VieNeu-TTS model cache
#   pilot/                 release checkpoint, sentence lists, training runs
#   model/                 the model that run_vi_speak.sh loads
#   out/                   audio written by run_vi_speak.sh
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VI_DATA_DIR="${VI_DATA_DIR:-$REPO_DIR/.local/vi}"
# The same two folders as the Docker daemon sees them. Set these only when this
# shell itself runs inside a container that talks to the host's daemon.
HOST_REPO_DIR="${HOST_REPO_DIR:-$REPO_DIR}"
HOST_DATA_DIR="${HOST_DATA_DIR:-$VI_DATA_DIR}"

TEACHER_NAME=bambu-breeze-53ef1c1
TEACHER_DIR="$VI_DATA_DIR/$TEACHER_NAME"
PILOT_DIR="$VI_DATA_DIR/pilot"
IMAGE="${PILOT_IMAGE:-chotu-tts-samples:local}"
VIENEU_IMAGE="${VIENEU_IMAGE:-chotu-tts-vieneu:local}"
# Containers run as the current user so that outputs stay editable.
RUN_USER="${RUN_USER:-$(id -u):$(id -g)}"
if [[ -z "${CPUS:-}" ]]; then
  CPUS="$(nproc)"
  if ((CPUS > 16)); then CPUS=16; fi
fi

# Stop early: Docker would silently create a missing mount source as root.
require_file() {
  [[ -f "$1" ]] || { echo "Missing $1${2:+ ($2)}" >&2; exit 2; }
}
