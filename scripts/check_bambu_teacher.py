#!/usr/bin/env python3
"""Verify Bambu Breeze token IDs and timing against the Chotu v0.3 table.

Run from any directory with:
  python3 scripts/check_bambu_teacher.py

The host process only packages the pinned local teacher files and this script.
All third-party Python code and ONNX inference run in the existing CPU image,
with networking disabled and a read-only container filesystem.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

REPO = Path(__file__).resolve().parents[1]
DEFAULT_TEACHER = Path(os.environ.get("VI_DATA_DIR") or REPO / ".local/vi") / "bambu-breeze-53ef1c1"
IMAGE = os.environ.get("PILOT_IMAGE", "chotu-tts-samples:local")
VOICES = ("vi_nu6_nam", "vi_nam8_nam")
TEST_TEXT = "Ma, má, mà, mả, mã, mạ. Đường về ngày 26/12/2026, lúc 8h30, dài 12 km."

# The 114 currently-used Chotu v0.3 entries, captured as a tiny baseline so
# this check does not depend on a training checkpoint or a network download.
CHOTU_VOCAB = {
    "k": 53, "ɹ": 123, "i": 51, "ˈ": 156, "A": 24, "t": 62, " ": 16,
    "ɐ": 70, "j": 52, "ˌ": 157, "u": 63, "n": 56, "v": 64, "ɪ": 102,
    "ʒ": 147, "ə": 83, "w": 65, "l": 54, "ʃ": 131, "O": 31, "ð": 81,
    "p": 58, "b": 44, "d": 46, "f": 48, "ʌ": 138, "ŋ": 112, ".": 4,
    "m": 55, "ɜ": 87, "s": 61, "I": 25, "ɛ": 86, "ɔ": 76, "z": 68,
    "“": 14, "ɡ": 92, "”": 15, "ʧ": 133, "ʤ": 82, "ɑ": 69, "?": 6,
    "ᵊ": 42, ",": 3, "h": 50, "æ": 72, "T": 36, "θ": 119, "W": 39,
    "ʊ": 135, ")": 13, "Y": 41, "Q": 33, "ː": 158, "a": 43, "ɒ": 71,
    ";": 1, "!": 5, "…": 10, "\"": 11, "(": 12, "̃": 17, "ʣ": 18,
    "ʥ": 19, "ʦ": 20, "ʨ": 21, "ᵝ": 22, "ꭧ": 23, "S": 35, "c": 45,
    "e": 47, "o": 57, "q": 59, "r": 60, "x": 66, "y": 67, "β": 75,
    "ɕ": 77, "ç": 78, "ɖ": 80, "ɚ": 85, "ɟ": 90, "ɥ": 99, "ɨ": 101,
    "ʝ": 103, "ɯ": 110, "ɰ": 111, "ɳ": 113, "ɲ": 114, "ɴ": 115,
    "ø": 116, "ɸ": 118, "œ": 120, "ɾ": 125, "ɻ": 126, "ʁ": 128,
    "ɽ": 129, "ʂ": 130, "ʈ": 132, "ʋ": 136, "ɣ": 139, "ɤ": 140,
    "χ": 142, "ʎ": 143, "ʔ": 148, "ʰ": 162, "ʲ": 164, "↓": 169,
    "→": 171, "↗": 172, "↘": 173,
    "ᵻ": 177, ":": 2, "—": 9,
}


def in_container() -> int:
    """Run the actual teacher frontend and ONNX models inside the isolated image."""
    os.environ["PYTHONPATH"] = "/tmp/bundle/code"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, "/tmp/bundle/code")
    sys.path.insert(0, "/tmp/bundle/code/src")
    import numpy as np
    import onnxruntime as ort
    from audio_tools import clean_edges
    from may_kokoro.tokens import encode_ids, encode_ids_words
    from text_tools import split_sentences

    root = Path("/tmp/bundle")
    model = root / "onnx"
    voice_dir = root / "voices"
    vocab_by_id = {int(value): symbol for symbol, value in CHOTU_VOCAB.items()}
    assert len(CHOTU_VOCAB) == 114, f"unexpected Chotu vocabulary size: {len(CHOTU_VOCAB)}"
    assert max(vocab_by_id) < 178 and 178 not in vocab_by_id
    assert len(vocab_by_id) == len(CHOTU_VOCAB), "Chotu IDs are not unique"

    # One phrase per syllable makes the six dedicated tone tokens inspectable.
    tone_texts = ["ma", "má", "mà", "mả", "mã", "mạ"]
    tone_ids: dict[str, list[int]] = {}
    tone_token_ids: dict[str, int] = {}
    for voice in VOICES:
        joined_ids, word_of_id, words = encode_ids_words(" ".join(tone_texts), "vi")
        assert len(words) == len(tone_texts), (voice, words)
        for word_i, text in enumerate(tone_texts):
            ids = [token_id for token_id, source_word in zip(joined_ids, word_of_id) if source_word == word_i]
            tone_ids[text] = ids
            novel_ids = [token_id for token_id in ids if token_id not in vocab_by_id]
            assert ids and novel_ids, (voice, text, ids)
            tone_token_ids[text] = novel_ids[-1]
            assert all(0 < token_id < 178 for token_id in ids), (voice, text, ids)
        assert len({tuple(tone_ids[text]) for text in tone_texts}) == 6, (voice, tone_ids)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 4
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model / "bambu_synth.onnx"), session_options,
                                   providers=["CPUExecutionProvider"])
    bert = ort.InferenceSession(str(model / "bambu_bert.onnx"), session_options,
                                providers=["CPUExecutionProvider"])
    reports = []
    all_ids: set[int] = set()
    for ids in tone_ids.values():
        all_ids.update(ids)

    for voice in VOICES:
        ref = np.load(voice_dir / f"{voice}.npy", allow_pickle=False).astype(np.float32)
        sentences = split_sentences(TEST_TEXT, "vi")
        for sentence_index, sentence in enumerate(sentences):
            ids = encode_ids(sentence, "vi")
            all_ids.update(ids)
            x = np.asarray([[0, *ids, 0]], dtype=np.int64)
            bd = bert.run(None, {"input_ids": x})[0]
            style = ref.reshape(1, 256)
            outputs = session.run(None, {
                "input_ids": x,
                "bd": bd,
                "style": style,
                "speed": np.asarray([1.0], dtype=np.float32),
            })
            raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            assert len(outputs) >= 2, "bambu_synth.onnx has no per-token frame output"
            raw_frame_values = np.asarray(outputs[1]).reshape(-1)
            frames = raw_frame_values[:len(ids) + 2]
            assert len(frames) == len(ids) + 2, (voice, sentence, len(ids), len(frames))
            assert np.all(np.isfinite(frames)) and np.all(frames > 0), (voice, sentence, frames.tolist())
            total_frames = int(np.rint(frames).sum())
            assert np.allclose(frames, np.rint(frames)), (voice, "non-integer frame counts")
            assert total_frames > 0 and len(raw) % total_frames == 0, (voice, len(raw), total_frames)
            samples_per_frame = len(raw) // total_frames
            cleaned = clean_edges(raw.copy(), frames, ids, samples_per_frame)
            assert len(cleaned) == len(raw), "clean_edges changed waveform length"
            assert total_frames * samples_per_frame == len(raw)
            reports.append({
                "voice": voice,
                "sentence_index": sentence_index,
                "text": sentence,
                "ids": ids,
                "id_count": len(ids),
                "raw_frame_values_count": len(raw_frame_values),
                "frame_values_count": len(frames),
                "expected_frame_values_count": len(ids) + 2,
                "total_frames": total_frames,
                "samples_per_frame": samples_per_frame,
                "audio_samples_before_clean_edges": len(raw),
                "audio_samples_after_clean_edges": len(cleaned),
                "length_delta_from_clean_edges": len(cleaned) - len(raw),
                "frames_times_samples_per_frame": total_frames * samples_per_frame,
                "changed_samples_from_clean_edges": int(np.count_nonzero(raw != cleaned)),
            })

    tone_summary = {}
    for text in tone_texts:
        ids = tone_ids[text]
        tone_id = tone_token_ids[text]
        tone_summary[text] = {
            "ids": ids,
            "dedicated_tone_id": tone_id,
            "chotu_english_symbol_at_id": vocab_by_id.get(tone_id),
        }
    collisions = {
        str(token_id): {"symbol": vocab_by_id[token_id], "count_in_test": sum(r["ids"].count(token_id) for r in reports)}
        for token_id in sorted(all_ids) if token_id in vocab_by_id
    }
    result = {
        "result": "PASS",
        "voice_ids": list(VOICES),
        "test_text": TEST_TEXT,
        "embedding_rows": 179,
        "pad_id": 178,
        "chotu_vocab_entries": len(CHOTU_VOCAB),
        "all_test_ids_in_embedding_range": all(0 <= token_id < 179 for token_id in all_ids),
        "unique_test_ids": sorted(all_ids),
        "test_ids_missing_from_current_chotu_vocab": sorted(token_id for token_id in all_ids if token_id not in vocab_by_id),
        "tone_tokens": tone_summary,
        "all_six_tone_sequences_distinct": len({tuple(tone_ids[t]) for t in tone_texts}) == 6,
        "english_symbol_id_collisions": collisions,
        "timing": reports,
        "not_verified": ["human-perceived tone correctness", "teacher voice provenance", "student training or quality"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def host_run(teacher: Path) -> int:
    teacher = teacher.resolve()
    required = [teacher / "onnx/bambu_bert.onnx", teacher / "onnx/bambu_synth.onnx",
                teacher / "voices/vi_nu6_nam.npy", teacher / "voices/vi_nam8_nam.npy"]
    if not all(path.is_file() for path in required):
        missing = [str(path) for path in required if not path.is_file()]
        raise SystemExit("Missing local teacher file(s): " + ", ".join(missing))
    code = teacher / "code"
    if not code.is_dir():
        raise SystemExit(f"Missing teacher source directory: {code}")

    with tempfile.TemporaryFile() as archive:
        with tarfile.open(fileobj=archive, mode="w") as bundle:
            for path in (code, teacher / "onnx/bambu_bert.onnx", teacher / "onnx/bambu_synth.onnx",
                         teacher / "voices/vi_nu6_nam.npy", teacher / "voices/vi_nam8_nam.npy"):
                bundle.add(path, arcname="bundle/" + ("code" if path == code else str(path.relative_to(teacher))))
            bundle.add(Path(__file__).resolve(), arcname="bundle/check_bambu_teacher.py")
        archive.seek(0)
        bootstrap = (
            "import tarfile,sys; tarfile.open(fileobj=sys.stdin.buffer,mode='r|').extractall('/tmp',filter='data'); "
            "sys.path.insert(0,'/tmp/bundle'); import check_bambu_teacher; sys.exit(check_bambu_teacher.in_container())"
        )
        command = ["docker", "run", "--rm", "-i", "--network", "none", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges", "--user", "65534:65534", "--read-only",
                   "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=1536m", "--pids-limit", "128",
                   "--memory", "8g", "--cpus", "4", "--entrypoint", "python3", IMAGE, "-c", bootstrap]
        proc = subprocess.run(command, stdin=archive, check=False)
        return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER,
                        help="local Bambu checkout (default: VI_DATA_DIR/bambu-breeze-53ef1c1)")
    parser.add_argument("--inside-container", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    return in_container() if args.inside_container else host_run(args.teacher_dir)


if __name__ == "__main__":
    raise SystemExit(main())
