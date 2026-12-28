"""Build the sentence lists for the VieNeu teacher: train, extra and holdout.

train   = the first --general pilot sentences plus the date training sentences
extra   = --extra other pilot sentences, shuffled with seed 1
holdout = the pilot holdout plus the date holdout, never used for training
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def read(path: Path, delimiter: str = ",") -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=delimiter))
    return list(dict.fromkeys(r[0].strip() for r in rows[1:] if r and r[0].strip()))


def write(path: Path, texts: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text"])
        writer.writerows([t] for t in texts)
    print(f"{path.name}: {len(texts)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sentences", type=Path, required=True, help="vi_sentences.tsv")
    ap.add_argument("--dates", type=Path, required=True, help="date_train.csv")
    ap.add_argument("--date-holdout", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True, help="data/vi_pilot_holdout.csv")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--general", type=int, default=4000)
    ap.add_argument("--extra", type=int, default=11000)
    args = ap.parse_args()

    holdout = list(dict.fromkeys(read(args.holdout) + read(args.date_holdout)))
    sentences = read(args.sentences, "\t")
    held = set(holdout)
    train = [t for t in sentences if t not in held][: args.general]
    train += [t for t in read(args.dates) if t not in held]
    used = held | set(train)
    pool = [t for t in sentences if t not in used]
    random.Random(1).shuffle(pool)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write(args.out_dir / "train.csv", train)
    write(args.out_dir / "extra.csv", pool[: args.extra])
    write(args.out_dir / "holdout.csv", holdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
