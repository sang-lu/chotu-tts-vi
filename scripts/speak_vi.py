"""Speak Vietnamese text with the exported VieNeu-voice model.

Usage: speak_vi.py --model chotu_vi_vieneu.pt --voice thuc-doan|adam --out out.wav "Xin chào"

The text frontend is the `may_kokoro` package shipped with Bambu Breeze: put its
`code/` and `code/src/` folders on PYTHONPATH, together with this repo's `src/`,
`data/` and `scripts/`.
"""
import argparse
import re

import numpy as np
import soundfile as sf
import torch

from diagnose_vi_pilot import load_predictor, load_vocoder
from may_kokoro.tokens import encode_ids
from vi_dates import say_dates

VOICES = {"thuc-doan": 0, "adam": 1}
SAMPLE_RATE = 24000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("text")
    ap.add_argument("--model", required=True)
    ap.add_argument("--voice", choices=sorted(VOICES), default="thuc-doan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    ck = torch.load(args.model, map_location="cpu", weights_only=True)
    model, voc = load_predictor(ck), load_vocoder(ck)
    sid = VOICES[args.voice]
    spk = ck["dec_spk"][sid : sid + 1]
    gap = np.zeros(int(SAMPLE_RATE * 0.3), np.float32)
    parts = []
    with torch.inference_mode():
        # One sentence at a time: the model was trained on short clips.
        for sentence in filter(None, (s.strip() for s in re.split(r"(?<=[.!?…])\s+", args.text))):
            ids = encode_ids(say_dates(sentence), "vi")
            _, lf0, voi, mcep, bap, latent, energy = model.infer_single(
                torch.tensor([[0, *ids, 0]]), torch.tensor([sid])
            )
            wav = voc(lf0, voi, mcep, bap, torch.zeros_like(latent), energy, spk)[0]
            parts += [np.nan_to_num(wav.numpy()).astype(np.float32), gap]
    if not parts:
        raise SystemExit("No text to speak")
    audio = np.concatenate(parts[:-1])
    audio *= 0.08 / (np.sqrt(np.mean(audio**2)) + 1e-9)
    peak = np.abs(audio).max()
    if peak > 0.98:
        audio *= 0.98 / peak
    sf.write(args.out, audio, SAMPLE_RATE, subtype="PCM_16")
    print(f"{args.out}: {len(audio) / SAMPLE_RATE:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
