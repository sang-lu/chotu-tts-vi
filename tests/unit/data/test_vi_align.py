"""Alignment path and audio framing used for teachers that report no durations."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "data"))

from generate_vieneu_dataset import SAMPLE_RATE, SAMPLES_PER_FRAME, trim_and_pad  # noqa: E402
from vi_align import _monotonic_path  # noqa: E402


def test_monotonic_path_follows_the_strongest_token_in_order():
    score = np.zeros((3, 6))
    score[0, :2] = 1
    score[1, 2:5] = 1
    score[2, 5:] = 1
    assert _monotonic_path(score).tolist() == [2, 3, 1]


def test_monotonic_path_gives_every_token_a_frame():
    score = np.zeros((4, 4))
    score[0] = 1
    assert _monotonic_path(score).tolist() == [1, 1, 1, 1]


def test_trim_and_pad_limits_edge_silence_and_keeps_whole_frames():
    tone = 0.5 * np.sin(np.arange(SAMPLE_RATE) * 0.05)
    wave = np.concatenate([np.zeros(2 * SAMPLE_RATE), tone, np.zeros(2 * SAMPLE_RATE)]).astype(np.float32)
    out = trim_and_pad(wave)
    assert len(out) % SAMPLES_PER_FRAME == 0
    assert 1.5 * SAMPLE_RATE <= len(out) <= 1.7 * SAMPLE_RATE
