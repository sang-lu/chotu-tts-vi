"""Per-token durations for audio of a teacher that reports none.

Uses the StyleTTS2 text aligner published with Bambu Breeze (``weights/asr_aligner.pth``, Apache-2.0),
which shares the Kokoro token ids used by the model. One aligner step is 600 samples at 24 kHz, the
same unit as ``pred_dur``, so the result drops into the training manifest unchanged.
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 600
_N_FFT, _WIN, _HOP, _N_MELS = 2048, 1200, 300, 80
# The aligner was trained with torchaudio's MelSpectrogram defaults, which assume 16 kHz even for
# 24 kHz audio. The filterbank below must keep that assumption.
_MEL_SAMPLE_RATE = 16000


def _create_dct(n_mfcc: int, n_mels: int, norm: str | None) -> torch.Tensor:
    n = torch.arange(float(n_mels))
    k = torch.arange(float(n_mfcc)).unsqueeze(1)
    dct = torch.cos(math.pi / n_mels * (n + 0.5) * k)
    if norm is None:
        dct *= 2.0
    else:
        dct[0] *= 1.0 / math.sqrt(2.0)
        dct *= math.sqrt(2.0 / n_mels)
    return dct.t()


def _mel_filterbank() -> torch.Tensor:
    top = _MEL_SAMPLE_RATE // 2
    freqs = torch.linspace(0, top, _N_FFT // 2 + 1)
    mel_top = 2595.0 * math.log10(1.0 + top / 700.0)
    points = 700.0 * (10.0 ** (torch.linspace(0, mel_top, _N_MELS + 2) / 2595.0) - 1.0)
    widths = points[1:] - points[:-1]
    slopes = points.unsqueeze(0) - freqs.unsqueeze(1)
    down = -slopes[:, :-2] / widths[:-1]
    up = slopes[:, 2:] / widths[1:]
    return torch.clamp(torch.minimum(down, up), min=0.0)


def _log_mel(wave: torch.Tensor, filterbank: torch.Tensor) -> torch.Tensor:
    spec = torch.stft(wave, _N_FFT, _HOP, _WIN, window=torch.hann_window(_WIN), center=True,
                      pad_mode="reflect", return_complex=True).abs().pow(2)
    return (torch.log(1e-5 + filterbank.T @ spec) + 4.0) / 4.0


def _monotonic_path(score: np.ndarray) -> np.ndarray:
    """score[token, frame] -> frames per token. Tokens stay in order and each gets at least one."""
    tokens, frames = score.shape
    best = np.full((tokens, frames), -np.inf)
    best[0, 0] = score[0, 0]
    for j in range(1, frames):
        shifted = np.concatenate([[-np.inf], best[:-1, j - 1]])
        best[:, j] = np.maximum(best[:, j - 1], shifted) + score[:, j]
    counts = np.zeros(tokens, dtype=np.int64)
    i = tokens - 1
    for j in range(frames - 1, -1, -1):
        counts[i] += 1
        if i > 0 and j > 0 and best[i - 1, j - 1] >= best[i, j - 1]:
            i -= 1
    return counts


class Aligner:
    def __init__(self, teacher_dir: str | Path, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        # The aligner's code imports torchaudio only for the DCT matrix.
        if "torchaudio" not in sys.modules:
            functional = types.ModuleType("torchaudio.functional")
            functional.create_dct = _create_dct
            package = types.ModuleType("torchaudio")
            package.functional = functional
            sys.modules["torchaudio"] = package
            sys.modules["torchaudio.functional"] = functional
        root = Path(teacher_dir)
        sys.path.insert(0, str(root / "code/may_kokoro/st2"))
        from Utils.ASR.models import ASRCNN

        self.model = ASRCNN(input_dim=80, hidden_dim=256, n_token=178, token_embedding_dim=512)
        state = torch.load(root / "weights/asr_aligner.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state.get("model", state))
        self.model.eval()
        decoder = self.model.asr_s2s
        initialize = decoder.initialize_decoder_states

        def initialize_without_text_masking(memory, mask):
            initialize(memory, mask)
            decoder.random_mask = 0.0  # training augmentation that the module also applies in eval mode

        decoder.initialize_decoder_states = initialize_without_text_masking
        self.filterbank = _mel_filterbank()

    @torch.no_grad()
    def durations(self, wave: np.ndarray, ids: list[int]) -> np.ndarray:
        """``ids`` includes the two boundary zeros. ``len(wave)`` must be a multiple of 600."""
        if len(wave) % SAMPLES_PER_FRAME:
            raise ValueError(f"audio length {len(wave)} is not a multiple of {SAMPLES_PER_FRAME}")
        frames = len(wave) // SAMPLES_PER_FRAME
        if frames < len(ids):
            raise ValueError(f"{len(ids)} tokens cannot fit in {frames} frames")
        mel = _log_mel(torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)), self.filterbank)
        mel = mel[:, : frames * 2].unsqueeze(0)
        mask = torch.zeros((1, frames), dtype=torch.bool)
        _, _, attention = self.model(mel, src_key_padding_mask=mask,
                                     text_input=torch.tensor([ids], dtype=torch.long))
        score = attention[0, 1:, :].numpy().astype(np.float64)  # drop the start-of-sequence step
        if score.shape != (len(ids), frames):
            raise ValueError(f"attention shape {score.shape} != {(len(ids), frames)}")
        # Summing raw attention weights matches Bambu's own durations better than summing their logs
        # (80 pilot clips: mean boundary error 0.68 vs 1.42 frames).
        return _monotonic_path(score)
