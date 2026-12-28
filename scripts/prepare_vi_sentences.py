"""Merge openly licensed Vietnamese sentence dumps into one pilot input TSV.

Sources: Common Voice sentence-collector.txt (one sentence per line) and the
Tatoeba per-language export (id, lang, sentence; optionally bz2-compressed).
"""
from __future__ import annotations

import argparse
import bz2
import random
import re
import unicodedata
from pathlib import Path

DROP = dict.fromkeys(map(ord, '\u200b\u200c\u200d\ufeff"\u201c\u201d\u00ab\u00bb'))


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(DROP)
    text = " ".join(text.split())
    return re.sub(r"^[-\u2013\u2014\s]+", "", text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--common-voice", type=Path, required=True)
    ap.add_argument("--tatoeba", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    opener = bz2.open if args.tatoeba.suffix == ".bz2" else open
    with opener(args.tatoeba, "rt", encoding="utf-8") as handle:
        tatoeba = [line.rstrip("\n").split("\t", 2)[2] for line in handle if line.strip()]
    common_voice = args.common_voice.read_text(encoding="utf-8").splitlines()

    sentences = dict.fromkeys(clean(line) for line in common_voice + tatoeba)
    kept = [s for s in sentences if 2 <= len(s.split()) <= 30]
    random.Random(args.seed).shuffle(kept)
    args.out.write_text("text\n" + "".join(f"{s}\n" for s in kept), encoding="utf-8")
    print(f"common_voice={len(common_voice)} tatoeba={len(tatoeba)} kept={len(kept)}")


if __name__ == "__main__":
    main()
