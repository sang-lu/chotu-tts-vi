"""Generate a resumable Vietnamese manifest with VieNeu-TTS v3 Turbo preset voices as teacher.

VieNeu reports no phoneme timing and needs a different environment from training, so the work is split:

* ``synth`` (VieNeu environment): speak every sentence, save 24 kHz audio and ``synth.jsonl``.
* ``align`` (training environment): add Kokoro ids and durations, write ``manifest.jsonl`` in the
  same format as ``generate_vi_dataset.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np

VOICES = {"vieneu_thuc_doan": "Thục Đoan", "vieneu_adam": "Adam"}
SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 600
TEACHER = "VieNeu-TTS v3 Turbo"
TEACHER_REVISION = "b5daee790bf7f94da74232259b4d8388dd2b80a7"
# Fixed gain per voice (never per clip, so loud and soft sentences stay different).
TARGET_RMS_DB = -23.0
_WORKER = {}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _speech_bounds(wave: np.ndarray) -> tuple[int, int]:
    hop = SAMPLE_RATE // 100
    count = len(wave) // hop
    energy = 10 * np.log10((wave[: count * hop].reshape(count, hop) ** 2).mean(1) + 1e-10)
    active = np.where(energy > energy.max() - 40)[0]
    return int(active[0]) * hop, int(active[-1] + 1) * hop


def trim_and_pad(wave: np.ndarray, keep_seconds: float = 0.3) -> np.ndarray:
    """Limit edge silence and pad the end to a whole number of 25 ms frames."""
    start, end = _speech_bounds(wave)
    keep = int(keep_seconds * SAMPLE_RATE)
    wave = wave[max(0, start - keep): end + keep]
    return np.pad(wave, (0, -len(wave) % SAMPLES_PER_FRAME))


def _speech_rms_db(wave: np.ndarray) -> float:
    start, end = _speech_bounds(wave)
    return float(10 * np.log10((wave[start:end] ** 2).mean() + 1e-10))


def _init_synth(out_dir: str, threads: int, gains: dict[str, float]):
    from vieneu import Vieneu
    _WORKER.update(tts=Vieneu(threads=threads), out_dir=Path(out_dir), gains=gains)


def _speak(voice: str, text: str) -> np.ndarray:
    import soxr
    np.random.seed(zlib.crc32(f"{voice}|{text}".encode()))
    audio = np.asarray(_WORKER["tts"].infer(text, voice=VOICES[voice]), dtype=np.float32).reshape(-1)
    return np.asarray(soxr.resample(audio, 48000, SAMPLE_RATE), dtype=np.float32)


def _synth_one(task: tuple[str, str, str]) -> dict:
    import soundfile as sf
    from vi_dates import say_dates
    sample_id, text, voice = task
    spoken = say_dates(text)
    try:
        wave = trim_and_pad(_speak(voice, spoken) * _WORKER["gains"][voice])
    except Exception as exc:  # one bad sentence must not stop a long run
        return {"_rejected": True, "id": sample_id, "text": text, "voice": voice, "reason": repr(exc)}
    peak = float(np.abs(wave).max())
    if peak > 0.99:
        wave = wave * (0.99 / peak)
    audio_rel = f"wavs/{sample_id}.wav"
    sf.write(str(_WORKER["out_dir"] / audio_rel), wave, SAMPLE_RATE, subtype="PCM_16")
    return {"id": sample_id, "text": text, "spoken": spoken, "voice": voice, "audio_path": audio_rel,
            "sample_rate": SAMPLE_RATE, "audio_num_samples": len(wave),
            "teacher": TEACHER, "teacher_revision": TEACHER_REVISION}


def _measure_gains(voices: list[str], texts: list[str], threads: int, path: Path) -> dict[str, float]:
    gains = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [v for v in voices if v not in gains]
    if missing:
        _init_synth(str(path.parent), threads, {})
        for voice in missing:
            levels = [_speech_rms_db(_speak(voice, text)) for text in texts[:8]]
            gains[voice] = float(10 ** ((TARGET_RMS_DB - float(np.median(levels))) / 20))
        _WORKER.clear()
        path.write_text(json.dumps(gains), encoding="utf-8")
    return gains


def synth(args) -> int:
    from generate_vi_dataset import read_texts

    texts = list(dict.fromkeys(t for path in args.input for t in read_texts(Path(path))))
    if args.exclude_input:
        excluded = {t for path in args.exclude_input for t in read_texts(Path(path))}
        texts = [t for t in texts if t not in excluded]
    if args.limit:
        texts = texts[: args.limit]
    voices = args.voices.split(",")
    if not texts or any(v not in VOICES for v in voices):
        raise SystemExit(f"Need input text and voices out of: {', '.join(VOICES)}")
    out_dir = Path(args.out_dir).resolve()
    (out_dir / "wavs").mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "synth.jsonl"
    done = {(r["voice"], r["text"]) for r in _read_jsonl(index_path)}
    tasks = [(f"{voice}_{i:06d}", text, voice)
             for i, text in enumerate(texts) for voice in voices if (voice, text) not in done]
    if not tasks:
        print("[resume] all requested voice/text rows already exist")
        return 0
    gains = _measure_gains(voices, texts, args.threads_per_worker, out_dir / "gains.json")
    started, seconds, rejected = time.time(), 0.0, 0
    context = get_context("spawn")
    with context.Pool(args.workers, initializer=_init_synth,
                      initargs=(str(out_dir), args.threads_per_worker, gains)) as pool, \
            index_path.open("a", encoding="utf-8") as index:
        for n, row in enumerate(pool.imap_unordered(_synth_one, tasks), 1):
            if row.get("_rejected"):
                rejected += 1
                with (out_dir / "rejected.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue
            seconds += row["audio_num_samples"] / SAMPLE_RATE
            index.write(json.dumps(row, ensure_ascii=False) + "\n")
            index.flush()
            if n % 100 == 0 or n == len(tasks):
                elapsed = time.time() - started
                print(f"[synth] {n}/{len(tasks)} audio_h={seconds / 3600:.2f} elapsed_s={elapsed:.0f} "
                      f"compute_s_per_audio_s={elapsed / max(seconds, 1):.2f} rejected={rejected}", flush=True)
    return 0


def align(args) -> int:
    import soundfile as sf
    from vi_align import Aligner

    teacher_dir = Path(args.teacher_dir)
    sys.path.insert(0, str(teacher_dir / "code"))
    sys.path.insert(0, str(teacher_dir / "code/src"))
    from audio_tools import PAUSES
    from may_kokoro.tokens import encode_ids

    out_dir = Path(args.out_dir).resolve()
    rows = _read_jsonl(out_dir / "synth.jsonl")
    aligner = Aligner(teacher_dir, threads=args.threads)
    kept, rejected = [], []
    for row in rows:
        try:
            ids = [0, *encode_ids(row["spoken"], "vi"), 0]
            wave, _ = sf.read(str(out_dir / row["audio_path"]), dtype="float32")
            durations = aligner.durations(wave, ids)
            # A spoken token lasting over 1.2 s means the audio does not match the text.
            longest = max((int(d) for d, i in zip(durations, ids) if i not in PAUSES), default=0)
            if longest > 48:
                raise ValueError(f"token lasts {longest} frames")
        except ValueError as exc:
            rejected.append({**row, "reason": str(exc)})
            continue
        kept.append({**row, "ids": ids, "pred_dur": durations.tolist()})
    for name, items in (("manifest.jsonl", kept), ("rejected_align.jsonl", rejected)):
        (out_dir / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
                                    encoding="utf-8")
    hours = sum(r["audio_num_samples"] for r in kept) / SAMPLE_RATE / 3600
    print(json.dumps({"kept": len(kept), "rejected": len(rejected), "audio_hours": round(hours, 2)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    s = commands.add_parser("synth")
    s.add_argument("--input", action="append", required=True, help="Text CSV/TSV; repeatable, in order")
    s.add_argument("--exclude-input", action="append", default=None)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--voices", default=",".join(VOICES))
    s.add_argument("--limit", type=int, default=0, help="First N sentences (0 = all)")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--threads-per-worker", type=int, default=4)
    s.set_defaults(run=synth)
    a = commands.add_parser("align")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--teacher-dir", required=True, help="Bambu Breeze folder (ids and aligner)")
    a.add_argument("--threads", type=int, default=8)
    a.set_defaults(run=align)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
