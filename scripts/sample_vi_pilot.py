"""Render paired teacher/student holdout samples from a stage-3 checkpoint."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--voices", required=True, help="Ordered comma-separated voice IDs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    voices = [v.strip() for v in args.voices.split(",") if v.strip()]
    rows = [json.loads(line) for line in Path(args.manifest).read_text(encoding="utf-8").splitlines() if line]
    if args.limit:
        rows = rows[:args.limit]
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    pred = ChotuV03Predictor(ck.get("predictor_config") or ck.get("model_config") or {})
    voc = ChotuV03Vocoder(ck.get("vocoder_config") or {})
    pred.load_state_dict(ck["predictor_state_dict"] if "predictor_state_dict" in ck else ck["model_state_dict"])
    voc.load_state_dict(ck["vocoder_state_dict"])
    pred.eval()
    voc.eval()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = Path(args.manifest).resolve().parent
    with torch.inference_mode():
        for row in rows:
            voice = row["voice"]
            if voice not in voices:
                raise ValueError(f"{row.get('id')}: unknown voice {voice!r}; expected {voices}")
            ids = np.asarray(row["ids"], dtype=np.int64)
            if ids.ndim != 1 or len(ids) < 3 or np.any(ids < 0) or np.any(ids >= 179):
                raise ValueError(f"{row.get('id')}: invalid stored teacher ids")
            sid = torch.tensor([voices.index(voice)], dtype=torch.long)
            token_ids = torch.as_tensor(ids[None, :], dtype=torch.long)
            _, lf0, voi, mcep, bap, lat, energy = pred.infer_single(token_ids, sid)
            dec_spk = pred.get_dec_spk(sid)
            audio = voc(lf0, voi, mcep, bap, lat, energy, dec_spk).squeeze(0).cpu().numpy()
            audio = np.nan_to_num(audio).astype(np.float32)
            stem = f"{row['id']}_{voice}"
            student_path = out_dir / f"{stem}_student.wav"
            sf.write(student_path, np.clip(audio, -1.0, 1.0), 24000, subtype="PCM_16")
            teacher_path = Path(row["audio_path"])
            if not teacher_path.is_absolute():
                teacher_path = manifest_dir / teacher_path
            if not teacher_path.is_file():
                raise FileNotFoundError(f"{row['id']}: teacher audio not found: {teacher_path}")
            teacher_out = out_dir / f"{stem}_teacher.wav"
            shutil.copy2(teacher_path, teacher_out)
            print(json.dumps({"id": row["id"], "voice": voice, "text": row["text"],
                              "teacher_audio": str(teacher_out), "student_audio": str(student_path),
                              "student_samples": int(len(audio))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
