"""Transcribe teacher/student holdout pairs with Whisper and report syllable error rates.

A Vietnamese space-separated token is one syllable. The "no tone" rate strips the
five tone marks, so its gap to the full rate shows errors that are tone only.
Whisper guesses words from context, so tone errors are likely under-counted.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

TONES = dict.fromkeys(map(ord, "\u0300\u0301\u0303\u0309\u0323"))


def syllables(text: str, tones: bool) -> list[str]:
    text = unicodedata.normalize("NFD", text.lower())
    if not tones:
        text = text.translate(TONES)
    return re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", text)).split()


def edits(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def main() -> None:
    from faster_whisper import WhisperModel

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="Holdout manifest.jsonl")
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--model", required=True, help="Local CTranslate2 Whisper directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kinds", default="teacher,student", help="Comma-separated file kinds to score")
    args = ap.parse_args()

    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=16)
    results, totals = [], {}
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for kind in args.kinds.split(","):
            wav = args.samples / f"{row['id']}_{row['voice']}_{kind}.wav"
            segments, _ = model.transcribe(str(wav), language="vi", beam_size=5,
                                           condition_on_previous_text=False)
            heard = " ".join(s.text.strip() for s in segments)
            item = {"id": row["id"], "voice": row["voice"], "kind": kind,
                    "text": row["text"], "heard": heard}
            total = totals.setdefault((row["voice"], kind), [0, 0, 0])
            for n, tones in enumerate((True, False)):
                item["errors" if tones else "errors_no_tone"] = count = edits(
                    syllables(row["text"], tones), syllables(heard, tones))
                total[n] += count
            total[2] += len(syllables(row["text"], True))
            results.append(item)
    summary = [{"voice": v, "kind": k, "syllables": n, "error_rate": round(e / n, 4),
                "error_rate_no_tone": round(t / n, 4)}
               for (v, k), (e, t, n) in sorted(totals.items())]
    args.out.write_text(json.dumps({"summary": summary, "items": results},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
