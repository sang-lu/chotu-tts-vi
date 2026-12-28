"""Split the pilot model into predictor and vocoder to find where audio quality is lost.

All variants use the teacher durations, so outputs are time-aligned with the teacher:

    gt_release    teacher features      -> release vocoder (untouched v0.3 weights)
    gt_ours       teacher features      -> fine-tuned vocoder
    pred_release  stage-2 predictions   -> release vocoder
    pred_ours     stage-3 predictions   -> fine-tuned vocoder

Each variant is written as <out>/<variant>/{id}_{voice}_student.wav so that
eval_vi_pilot_asr.py can score it. Frame metrics against the teacher features are
written to <out>/metrics.json.

Follow-up variants (no retraining needed):

    pred2_ours      stage-2 predictions, teacher durations     -> fine-tuned vocoder
    s2pitch_ours    stage-3 predictions + stage-2 pitch/voicing -> fine-tuned vocoder
    rescue_release  stage-2 predictions, predicted durations   -> release vocoder
    rescue_ours     stage-2 predictions, predicted durations   -> fine-tuned vocoder

The rescue variants are what the current weights can do on text alone.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from chotu_tts.models.v03 import ChotuV03Predictor, ChotuV03Vocoder

HOP = 300
# Release voices whose decoder speaker vector conditions the release vocoder.
RELEASE_SPEAKER = {"vi_nu6_nam": "af_heart", "vi_nam8_nam": "am_adam",
                   "vieneu_thuc_doan": "af_heart", "vieneu_adam": "am_adam"}
VARIANTS = ("gt_release", "gt_ours", "pred_release", "pred_ours",
            "pred2_ours", "s2pitch_ours", "rescue_release", "rescue_ours")


def load_predictor(ck: dict) -> ChotuV03Predictor:
    pred = ChotuV03Predictor(ck.get("predictor_config") or ck.get("model_config") or {})
    for key in ("predictor_state_dict", "pred_state_dict", "model_state_dict"):
        if key in ck:
            pred.load_state_dict(ck[key])
            return pred.eval()
    raise KeyError(f"No predictor weights in checkpoint: {list(ck)}")


def load_vocoder(ck: dict) -> ChotuV03Vocoder:
    voc = ChotuV03Vocoder(ck.get("vocoder_config") or {})
    voc.load_state_dict(ck["vocoder_state_dict"])
    return voc.eval()


def predict(pred: ChotuV03Predictor, ids: torch.Tensor, sid: torch.Tensor, durs: torch.Tensor):
    enc, _ = pred.encode_phonemes(ids, sid)
    exp_enc, pos = pred.build_expansion_single(enc, durs)
    lf0, voi, mcep, bap, latent, energy = pred.decode_frames(exp_enc, pos, sid)
    return {"lf0": lf0, "voi": voi, "mcep": mcep, "bap": bap, "latent": latent, "energy": energy}


def frame_db(wav: np.ndarray, frames: int) -> np.ndarray:
    wav = np.pad(wav, (0, max(0, frames * HOP + HOP - len(wav))))
    return np.array([10 * np.log10(np.mean(wav[i * HOP:i * HOP + 2 * HOP] ** 2) + 1e-8) for i in range(frames)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="manifest_with_feats.jsonl of the holdout set")
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--stage3", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--voices", required=True, help="Ordered comma-separated voice IDs")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    voices = args.voices.split(",")

    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    rel_ck, s2_ck, s3_ck = load(args.release), load(args.stage2), load(args.stage3)
    rel_pred, s2_pred, s3_pred = load_predictor(rel_ck), load_predictor(s2_ck), load_predictor(s3_ck)
    rel_voc, s3_voc = load_vocoder(rel_ck), load_vocoder(s3_ck)
    for name in VARIANTS:
        (args.out_dir / name).mkdir(parents=True, exist_ok=True)

    stats: dict[str, dict[str, list]] = {}
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    with torch.inference_mode():
        for row in rows:
            voice = row["voice"]
            sid = torch.tensor([voices.index(voice)])
            with np.load(row["feat_path"]) as z:
                feats = {k: np.asarray(z[k]) for k in z.files}
            ids = torch.from_numpy(feats["ids"]).long()[None]
            durs = torch.from_numpy(feats["durs"]).long()
            gt = {
                "lf0": torch.from_numpy(feats["log_f0"]).float()[None],
                "voi": torch.from_numpy(feats["voicing"]).float()[None],
                "mcep": torch.from_numpy(feats["mcep"]).float()[None],
                "bap": torch.from_numpy(feats["bap"]).float()[None],
                "energy": torch.from_numpy(feats["energy"]).float()[None],
            }
            p2 = predict(s2_pred, ids, sid, durs)
            p3 = predict(s3_pred, ids, sid, durs)
            rel_sid = torch.tensor([rel_ck["voices"].index(RELEASE_SPEAKER[voice])])
            rel_spk = rel_pred.get_dec_spk(rel_sid)
            our_spk = s3_pred.get_dec_spk(sid)
            zero = torch.zeros_like(p3["latent"])
            inputs = {
                "gt_release": (rel_voc, {**gt, "latent": zero}, rel_spk),
                # The fine-tuned vocoder learned to read the predictor latent, so keep it.
                "gt_ours": (s3_voc, {**gt, "latent": p3["latent"]}, our_spk),
                "pred_release": (rel_voc, {**p2, "latent": zero}, rel_spk),
                "pred_ours": (s3_voc, p3, our_spk),
                "pred2_ours": (s3_voc, {**p2, "latent": p3["latent"]}, our_spk),
                "s2pitch_ours": (s3_voc, {**p3, "lf0": p2["lf0"], "voi": p2["voi"]}, our_spk),
            }
            # Predicted durations: the outputs are not time-aligned with the teacher.
            _, *free = s2_pred.infer_single(ids, sid)
            free = dict(zip(("lf0", "voi", "mcep", "bap", "latent", "energy"), free))
            rescue = {
                "rescue_release": (rel_voc, {**free, "latent": torch.zeros_like(free["latent"])}, rel_spk),
                "rescue_ours": (s3_voc, free, our_spk),
            }

            frames = int(durs.sum())
            teacher, sr = sf.read(row["audio_path"], dtype="float32")
            assert sr == 24000
            teacher_db = frame_db(teacher, frames)
            speech = teacher_db > teacher_db.max() - 30
            voiced = feats["voicing"] > 0.5
            stem = f"{row['id']}_{voice}"
            for name, (voc, f, spk) in {**inputs, **rescue}.items():
                audio = voc(f["lf0"], f["voi"], f["mcep"], f["bap"], f["latent"], f["energy"], spk)[0]
                audio = np.nan_to_num(audio.numpy()).astype(np.float32)
                sf.write(args.out_dir / name / f"{stem}_student.wav", audio, 24000, subtype="PCM_16")
                shutil.copy2(row["audio_path"], args.out_dir / name / f"{stem}_teacher.wav")
                if name in rescue:
                    continue
                # Level-matched loudness holes: speech frames far quieter than the teacher.
                diff = frame_db(audio, frames) - teacher_db
                diff -= np.median(diff[speech])
                s = stats.setdefault(voice, {}).setdefault(name, [])
                s.append((int((diff[speech] < -10).sum()), int(speech.sum())))
            for name, p in (("stage2", p2), ("stage3", p3)):
                lf0, voi, mcep = (p[k][0].numpy() for k in ("lf0", "voi", "mcep"))
                cents = np.abs(lf0 - feats["log_f0"]) * 1200 / np.log(2)
                s = stats[voice].setdefault(f"features_{name}", [])
                s.append({
                    "voicing_wrong": float(np.mean((voi > 0.5) != voiced)),
                    "f0_error_cents": float(np.median(cents[voiced])),
                    "mcep_l1": float(np.abs(mcep - feats["mcep"])[speech].mean()),
                    # Frame-to-frame spectral change: lower than the teacher means over-smoothing.
                    "mcep_delta_ratio": float(np.abs(np.diff(mcep[speech], axis=0)).mean()
                                              / np.abs(np.diff(feats["mcep"][speech], axis=0)).mean()),
                    "latent_rms": float(p["latent"].pow(2).mean().sqrt()),
                })

    summary = {}
    for voice, by_name in stats.items():
        for name, values in by_name.items():
            if name.startswith("features_"):
                result = {k: round(float(np.mean([v[k] for v in values])), 4) for k in values[0]}
            else:
                holes, total = map(sum, zip(*values))
                result = {"loudness_hole_frames": round(holes / total, 4)}
            summary.setdefault(voice, {})[name] = result
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
