"""Compare predictor checkpoints against the teacher on held-out sentences.

Frame errors use the teacher durations, so they are time-aligned. Audio uses the
predicted durations and the untouched v0.3 release vocoder, which is what the
current weights do on text alone. Each label gets <out>/<label>/ with
{id}_{voice}_student.wav for eval_vi_pilot_asr.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from diagnose_vi_pilot import RELEASE_SPEAKER, load_predictor, load_vocoder, predict


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="manifest_with_feats.jsonl of a holdout set")
    ap.add_argument("--checkpoint", action="append", required=True, help="label=path, repeatable")
    ap.add_argument("--release", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--voices", required=True, help="Ordered comma-separated voice IDs")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    voices = args.voices.split(",")
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    release = load(args.release)
    release_pred, vocoder = load_predictor(release), load_vocoder(release)
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    summary = {}
    with torch.inference_mode():
        for item in args.checkpoint:
            label, path = item.split("=", 1)
            model = load_predictor(load(path))
            out = args.out_dir / label
            out.mkdir(parents=True, exist_ok=True)
            stats: dict[str, list] = {}
            for row in rows:
                voice = row["voice"]
                sid = torch.tensor([voices.index(voice)])
                with np.load(row["feat_path"]) as z:
                    ids = torch.from_numpy(z["ids"]).long()[None]
                    durs = torch.from_numpy(z["durs"]).long()
                    lf0, voiced, mcep = z["log_f0"], z["voicing"] > 0.5, z["mcep"]
                aligned = predict(model, ids, sid, durs)
                pred_lf0 = aligned["lf0"][0].numpy()
                _, log_dur = model.encode_phonemes(ids, sid)
                _, *free = model.infer_single(ids, sid)
                free_lf0, free_voi, free_mcep, free_bap, free_lat, free_energy = free
                spk = release_pred.get_dec_spk(
                    torch.tensor([release["voices"].index(RELEASE_SPEAKER[voice])]))
                audio = vocoder(free_lf0, free_voi, free_mcep, free_bap, torch.zeros_like(free_lat),
                                free_energy, spk)[0]
                audio = np.nan_to_num(audio.numpy()).astype(np.float32)
                sf.write(out / f"{row['id']}_{voice}_student.wav", np.clip(audio, -1, 1), 24000,
                         subtype="PCM_16")
                stats.setdefault(voice, []).append((
                    float(np.median(np.abs(pred_lf0 - lf0)[voiced]) * 1200 / np.log(2)),
                    float(np.abs(aligned["mcep"][0].numpy() - mcep).mean()),
                    float(np.std(pred_lf0[voiced]) / np.std(lf0[voiced])),
                    # Predicted length of the whole sentence relative to the teacher's.
                    abs(free_lf0.shape[1] / int(durs.sum()) - 1.0),
                ))
            summary[label] = {
                voice: dict(zip(("f0_error_cents", "mcep_l1", "pitch_spread_ratio", "length_error"),
                                np.round(np.mean(values, axis=0), 4).tolist()))
                for voice, values in stats.items()
            }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
