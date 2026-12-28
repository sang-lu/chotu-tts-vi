"""Generate a resumable Vietnamese Bambu-teacher manifest with exact IDs and frames."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

VOICES = ("vi_nu6_nam", "vi_nam8_nam")
SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 600
_WORKER = {}


def read_texts(path: Path) -> list[str]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=delimiter))
    if not rows:
        return []
    header = [x.strip().lower() for x in rows[0]]
    text_col = next((i for i, x in enumerate(header) if x in {"text", "sentence", "prompt"}), None)
    start = 1 if text_col is not None else 0
    text_col = text_col if text_col is not None else 0
    return [row[text_col].strip() for row in rows[start:] if len(row) > text_col and row[text_col].strip()]


def _init_worker(teacher_dir: str, threads: int, out_dir: str):
    global _WORKER
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import onnxruntime as ort
    import sys
    sys.path.insert(0, str(Path(teacher_dir) / "code"))
    sys.path.insert(0, str(Path(teacher_dir) / "code/src"))
    from may_kokoro.tokens import encode_ids
    from audio_tools import clean_edges
    from vi_dates import say_dates
    root = Path(teacher_dir)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    _WORKER = {
        "encode_ids": encode_ids,
        "say_dates": say_dates,
        "clean_edges": clean_edges,
        "bert": ort.InferenceSession(str(root / "onnx/bambu_bert.onnx"), options,
                                     providers=["CPUExecutionProvider"]),
        "synth": ort.InferenceSession(str(root / "onnx/bambu_synth.onnx"), options,
                                      providers=["CPUExecutionProvider"]),
        "voices": {voice: np.load(root / f"voices/{voice}.npy", allow_pickle=False).astype(np.float32)
                   for voice in VOICES},
        "out_dir": Path(out_dir),
    }


def _make_one(task: tuple[str, str, str]) -> dict:
    sample_id, text, voice = task
    import soundfile as sf
    try:
        ids = _WORKER["encode_ids"](_WORKER["say_dates"](text), "vi")
    except ValueError as exc:
        return {"_rejected": True, "id": sample_id, "text": text, "voice": voice,
                "reason": str(exc)}
    x = np.asarray([[0, *ids, 0]], dtype=np.int64)
    bd = _WORKER["bert"].run(None, {"input_ids": x})[0]
    style = _WORKER["voices"][voice].reshape(1, 256)
    outputs = _WORKER["synth"].run(None, {
        "input_ids": x, "bd": bd, "style": style,
        "speed": np.asarray([1.0], dtype=np.float32),
    })
    if len(outputs) < 2:
        raise RuntimeError("bambu_synth.onnx does not expose per-token frame counts")
    raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
    frames = np.asarray(outputs[1]).reshape(-1)[:len(ids) + 2]
    if len(frames) != len(ids) + 2:
        raise ValueError(f"{sample_id}: frame count {len(frames)} != ids+2 ({len(ids)+2})")
    rounded = np.rint(frames).astype(np.int64)
    if np.any(rounded < 1) or not np.allclose(frames, rounded):
        raise ValueError(f"{sample_id}: invalid Bambu frame values {frames.tolist()}")
    if int(rounded.sum()) * SAMPLES_PER_FRAME != len(raw):
        raise ValueError(f"{sample_id}: frame/audio mismatch {int(rounded.sum())}*600 != {len(raw)}")
    clean = _WORKER["clean_edges"](raw, rounded, ids, SAMPLES_PER_FRAME)
    if len(clean) != len(raw):
        raise ValueError(f"{sample_id}: clean_edges changed audio length")
    audio_rel = f"wavs/{sample_id}.wav"
    sf.write(str(_WORKER["out_dir"] / audio_rel), clean, SAMPLE_RATE, subtype="PCM_16")
    return {
        "id": sample_id, "text": text, "voice": voice, "audio_path": audio_rel,
        "sample_rate": SAMPLE_RATE, "audio_num_samples": len(clean),
        "ids": [0, *ids, 0], "pred_dur": rounded.tolist(),
        "teacher": "Bambu Breeze", "teacher_revision": "53ef1c1",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="CC0 Vietnamese text CSV/TSV")
    ap.add_argument("--supplemental-input", default=None,
                    help="Optional additional licensed text CSV/TSV, appended once by exact text")
    ap.add_argument("--exclude-input", default=None,
                    help="Optional text CSV/TSV kept out of training, such as the holdout set")
    ap.add_argument("--out-dir", required=True)
    data_dir = os.environ.get("VI_DATA_DIR") or Path(__file__).resolve().parents[1] / ".local/vi"
    ap.add_argument("--teacher-dir", default=str(Path(data_dir) / "bambu-breeze-53ef1c1"))
    ap.add_argument("--target-hours", type=float, default=5.0, help="Target audio per voice")
    ap.add_argument("--voices", default=",".join(VOICES))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Smoke-test cap (0 = until target-hours)")
    args = ap.parse_args(argv)
    texts = read_texts(Path(args.input))
    if args.supplemental_input:
        texts.extend(read_texts(Path(args.supplemental_input)))
    texts = list(dict.fromkeys(texts))
    if args.exclude_input:
        excluded = set(read_texts(Path(args.exclude_input)))
        texts = [text for text in texts if text not in excluded]
    voices = [x.strip() for x in args.voices.split(",") if x.strip()]
    if not texts or not voices:
        raise SystemExit("Input text and at least one voice are required")
    if any(v not in VOICES for v in voices):
        raise SystemExit(f"Unknown Bambu voice; supported: {', '.join(VOICES)}")
    if args.target_hours < 0 or args.workers < 1 or args.threads_per_worker < 1:
        raise SystemExit("target-hours must be nonnegative and worker counts positive")
    out_dir = Path(args.out_dir).resolve()
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    existing = []
    if manifest_path.exists():
        existing = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line]
    used = {(r["voice"], r["text"]) for r in existing}
    samples_by_voice = {voice: sum(int(r.get("audio_num_samples", 0)) for r in existing if r["voice"] == voice)
                        for voice in voices}
    target_samples = int(args.target_hours * 3600 * SAMPLE_RATE)
    pending_by_voice = {}
    for voice in voices:
        pending = [(i, text) for i, text in enumerate(texts) if (voice, text) not in used]
        if args.limit:
            pending = pending[:args.limit]
        pending_by_voice[voice] = pending
    if not any(pending_by_voice.values()):
        print("[resume] all requested voice/text rows already exist")
        return 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(args.teacher_dir, args.threads_per_worker, str(out_dir))) as pool:
        completed = []
        rejected = []
        for voice in voices:
            queue = iter(pending_by_voice[voice])
            futures = {}
            def submit_next() -> bool:
                if args.target_hours and samples_by_voice[voice] >= target_samples:
                    return False
                try:
                    i, text = next(queue)
                except StopIteration:
                    return False
                sid = f"{voice}_{i:06d}"
                futures[pool.submit(_make_one, (sid, text, voice))] = None
                return True
            while len(futures) < args.workers and submit_next():
                pass
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    del futures[future]
                    row = future.result()
                    if row.get("_rejected"):
                        rejected.append(row)
                        submit_next()
                        continue
                    completed.append(row)
                    samples_by_voice[voice] += row["audio_num_samples"]
                    with manifest_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                    submit_next()
    if rejected:
        reject_path = out_dir / "rejected.jsonl"
        with reject_path.open("a", encoding="utf-8") as handle:
            for row in rejected:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"added": len(completed), "rejected": len(rejected),
                      "rejected_file": str(out_dir / "rejected.jsonl") if rejected else None,
                      "samples_by_voice": samples_by_voice,
                      "hours_by_voice": {v: n / SAMPLE_RATE / 3600 for v, n in samples_by_voice.items()},
                      "target_hours": args.target_hours, "manifest": str(manifest_path)}, ensure_ascii=False))
    if args.target_hours and any(samples_by_voice[v] < target_samples for v in voices):
        print("[incomplete] input exhausted before the per-voice target; add more licensed text and rerun to resume")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
