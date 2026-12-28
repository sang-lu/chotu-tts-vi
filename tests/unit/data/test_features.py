from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def _write_wav(path: Path, samples: np.ndarray, sr: int = 24000) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _tone(seconds: float = 1.0, f: float = 140.0, sr: int = 24000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_extract_80hz_features_shapes():
    sys.path.insert(0, str(DATA))
    try:
        from features import compute_log_energy_80hz, extract_80hz_features, n_frames_80hz

        wav = _tone(0.5)
        t80 = n_frames_80hz(len(wav))
        feats = extract_80hz_features(wav, t80)
        assert feats["mcep"].shape == (t80, 48)
        assert feats["bap"].shape == (t80, 5)
        assert feats["log_f0"].shape == (t80,)
        assert feats["voicing"].shape == (t80,)
        for v in feats.values():
            assert np.isfinite(v).all()
        le = compute_log_energy_80hz(wav, t80)
        assert le.shape == (t80,)
        assert np.isfinite(le).all()
    finally:
        sys.path.pop(0)


def test_features_deterministic():
    sys.path.insert(0, str(DATA))
    try:
        from features import extract_80hz_features, n_frames_80hz

        wav = _tone(0.3)
        t80 = n_frames_80hz(len(wav))
        a = extract_80hz_features(wav, t80)
        b = extract_80hz_features(wav, t80)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    finally:
        sys.path.pop(0)


def test_durations_to_frames_scales_to_audio():
    sys.path.insert(0, str(DATA))
    try:
        from extract_features import _durations_to_frames

        d = _durations_to_frames(
            {"durations": [{"dur": 0.2}, {"dur": 0.3}, {"dur": 0.5}]}, t80=80, n_ids=3
        )
        assert int(d.sum()) == 80
        assert (d >= 1).all()

        # No durations -> uniform split still sums exactly.
        u = _durations_to_frames({}, t80=80, n_ids=5)
        assert int(u.sum()) == 80

        # pred_dur (600-sample frames) is preferred and still reconciles to t80.
        p = _durations_to_frames({"pred_dur": [4, 4, 8]}, t80=80, n_ids=3)
        assert int(p.sum()) == 80
        assert (p >= 1).all()
    finally:
        sys.path.pop(0)


def test_strict_teacher_durations_never_rescale_or_interpolate():
    sys.path.insert(0, str(DATA))
    try:
        from extract_features import _durations_to_frames

        # 600-sample teacher frames map to two 80 Hz feature frames each.
        d = _durations_to_frames({"id": "ok", "pred_dur": [2, 3, 2]}, t80=14, n_ids=3, strict=True)
        np.testing.assert_array_equal(d, [4, 6, 4])
        with np.testing.assert_raises_regex(ValueError, "will not interpolate or rescale"):
            _durations_to_frames({"id": "bad", "pred_dur": [2, 3, 2]}, t80=15, n_ids=3, strict=True)
        with np.testing.assert_raises_regex(ValueError, "pred_dur len 2 != ids len 3"):
            _durations_to_frames({"id": "bad", "pred_dur": [2, 3]}, t80=10, n_ids=3, strict=True)
        with np.testing.assert_raises_regex(ValueError, "positive integer frames"):
            _durations_to_frames({"id": "bad", "pred_dur": [2, 1.5, 2]}, t80=11, n_ids=3, strict=True)
    finally:
        sys.path.pop(0)


def test_strict_teacher_rejects_unknown_voice_and_out_of_range_ids(tmp_path):
    sys.path.insert(0, str(DATA))
    try:
        from extract_features import _extract_one, _worker_init

        _worker_init("", str(tmp_path), False, ["vi_nu6_nam", "vi_nam8_nam"], True)
        base = {"id": "bad", "text": "unused", "audio_path": str(tmp_path / "missing.wav"),
                "ids": [0, 20, 0], "pred_dur": [1, 2, 1]}
        with np.testing.assert_raises_regex(ValueError, "unknown teacher voice"):
            _extract_one((0, {**base, "voice": "not-a-bambu-voice"}, False, None, None))
        with np.testing.assert_raises_regex(ValueError, "outside Chotu embedding range"):
            _extract_one((0, {**base, "voice": "vi_nu6_nam", "ids": [0, 179, 0]}, False, None, None))
    finally:
        sys.path.pop(0)


def test_extract_features_strict_teacher_uses_manifest_ids_without_vocab_download(tmp_path):
    wav_path = tmp_path / "teacher.wav"
    _write_wav(wav_path, _tone(1.0))
    manifest = tmp_path / "manifest.jsonl"
    row = {"id": "teacher", "text": "not re-tokenized", "voice": "vi_nam8_nam",
           "audio_path": str(wav_path), "ids": [0, 41, 42, 0], "pred_dur": [10, 19, 10, 1]}
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(DATA / "extract_features.py"), "--manifest", str(manifest),
         "--out-dir", str(out), "--voices", "vi_nu6_nam,vi_nam8_nam"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    with np.load(out / "feats" / "teacher.npz") as feat:
        np.testing.assert_array_equal(feat["ids"], [0, 41, 42, 0])
        np.testing.assert_array_equal(feat["durs"], [20, 38, 20, 2])
        assert int(feat["spk_id"]) == 1


def test_extract_features_cli(tmp_path):
    wav_path = tmp_path / "a.wav"
    _write_wav(wav_path, _tone(1.0))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "000001",
                "text": "Hello world.",
                "voice": "af_bella",
                "audio_path": str(wav_path),
                "durations": [{"dur": 0.2}, {"dur": 0.3}, {"dur": 0.5}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "feats"
    r = subprocess.run(
        [sys.executable, str(DATA / "extract_features.py"), "--manifest", str(manifest), "--out-dir", str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr

    npz = out / "feats" / "000001.npz"
    assert npz.exists()
    with np.load(npz) as z:
        for key in ("ids", "spk_id", "durs", "mcep", "bap", "log_f0", "voicing", "energy"):
            assert key in z
        t = z["mcep"].shape[0]
        assert z["durs"].sum() == t
        assert z["energy"].shape == (t,)
        assert np.isfinite(z["mcep"]).all()

    rows = [json.loads(line) for line in (out / "manifest_with_feats.jsonl").read_text().splitlines() if line]
    assert len(rows) == 1
    assert rows[0]["feat_path"].endswith("000001.npz")
    assert (out / "features_meta.json").exists()


def test_extract_features_resolves_relative_audio_path(tmp_path):
    # Manifest paths are relative to the manifest directory, not the CWD.
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    _write_wav(wav_dir / "a.wav", _tone(0.5))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "a", "text": "Hello.", "voice": "af_bella", "audio_path": "wavs/a.wav"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "feats"
    r = subprocess.run(
        [sys.executable, str(DATA / "extract_features.py"), "--manifest", str(manifest), "--out-dir", str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert (out / "feats" / "a.npz").exists()


def test_extract_features_no_audio_manifest_fails_clearly(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "x", "text": "hi", "audio_path": None, "dry_run": True}) + "\n",
        encoding="utf-8",
    )
    r = subprocess.run(
        [sys.executable, str(DATA / "extract_features.py"), "--manifest", str(manifest), "--out-dir", str(tmp_path / "o")],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    assert "No rows with audio" in r.stderr


def test_viterbi_f0_tracker_bridges_octave_jump():
    sys.path.insert(0, str(DATA))
    try:
        from features import extract_80hz_features, n_frames_80hz

        # 100 Hz voice whose middle section is almost pure second harmonic, so a
        # single-frame estimate jumps to 200 Hz there.
        t = np.arange(24000) / 24000
        fundamental = np.sin(2 * np.pi * 100 * t)
        harmonic = np.sin(2 * np.pi * 200 * t)
        weak = (t > 0.4) & (t < 0.6)
        wav = (0.3 * np.where(weak, harmonic + 0.05 * fundamental, fundamental + 0.5 * harmonic)).astype(np.float32)
        t80 = n_frames_80hz(len(wav))

        per_frame = extract_80hz_features(wav, t80)
        tracked = extract_80hz_features(wav, t80, f0_tracker="viterbi")

        np.testing.assert_array_equal(tracked["voicing"], per_frame["voicing"])
        middle = slice(36, 45)
        assert np.all(np.exp(per_frame["log_f0"][middle]) > 180)
        np.testing.assert_allclose(np.exp(tracked["log_f0"][middle]), 100, rtol=0.05)
    finally:
        sys.path.pop(0)


def test_viterbi_f0_tracker_keeps_low_pitch_with_weak_fundamental():
    sys.path.insert(0, str(DATA))
    try:
        from features import extract_80hz_features, n_frames_80hz

        # Low voice with a strong second harmonic: the window taper of a plain
        # autocorrelation favors the doubled pitch.
        t = np.arange(24000) / 24000
        wav = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((80, 0.05), (160, 0.3), (240, 0.05))).astype(np.float32)
        t80 = n_frames_80hz(len(wav))

        per_frame = extract_80hz_features(wav, t80)
        tracked = extract_80hz_features(wav, t80, f0_tracker="viterbi")

        middle = slice(10, 70)
        assert np.all(np.exp(per_frame["log_f0"][middle]) > 150)
        np.testing.assert_allclose(np.exp(tracked["log_f0"][middle]), 80, rtol=0.03)
    finally:
        sys.path.pop(0)
