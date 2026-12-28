"""Combine a trained predictor and a fine-tuned vocoder into one model file.

The result is what speak_vi.py loads. The decoder speaker vectors are taken
from the predictor stored in the vocoder checkpoint, because the vocoder was
trained with them.
"""
from __future__ import annotations

import argparse

import torch

from diagnose_vi_pilot import load_predictor

VOICES = ("vieneu_thuc_doan", "vieneu_adam")  # speaker 0 and 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictor", required=True, help="train.py checkpoint")
    ap.add_argument("--vocoder", required=True, help="train_vocoder.py checkpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    full, voc = load(args.predictor), load(args.vocoder)
    spk = load_predictor(voc).get_dec_spk(torch.arange(len(VOICES))).detach().clone()
    torch.save(
        {
            "predictor_config": full.get("predictor_config") or full.get("model_config") or {},
            "vocoder_config": voc.get("vocoder_config") or {},
            "pred_state_dict": load_predictor(full).state_dict(),
            "vocoder_state_dict": voc["vocoder_state_dict"],
            "voices": list(VOICES),
            "dec_spk": spk,
        },
        args.out,
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
