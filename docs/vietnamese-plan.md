# Chotu-TTS Vietnamese: feasibility study and training plan

Survey date: 2026-12-26. Base: chotu-tts v0.3.2 (commit `1fcff6b`, Apache-2.0).
Nothing was rented, paid for, or published, and no real training was run.

Tags used below: **measured** = run on the target machine; **reported** = stated by a third party, not re-checked;
**estimate** = our assumption, to be replaced by a measurement.

## 1. Verdict

Feasible. The recommended route is to distil a Vietnamese Kokoro-family teacher that exposes per-token
durations, which keeps the existing data pipeline and model architecture. Quality is the open question:
nobody has shown that a ~800K-parameter model of this design can produce clean Vietnamese tones.

If model size does not matter, ready-made CPU options already exist (Piper `vi_VN`, about 63 MB per voice).
The reason to do this project is the ~1 MB footprint.

### Quality risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| Tones | Six tones depend on an accurate F0 contour from a very small predictor | Tone minimal-pair listening test at every gate |
| Creaky voice (ngã, nặng) | F0 tracker (60-450 Hz, voicing threshold 0.35) may mark glottalised frames unvoiced | Inspect F0 tracks on teacher audio before training |
| Ceiling set by the teacher | The student copies teacher errors (for example very short sentences) | Listen to the teacher before generating data |
| Upstream reproducibility | Training hours and step counts of the English release are not published | Small pilot first |
| Silent data errors | Unknown symbols and unknown voices are dropped or remapped without an error | Fix before generating data (section 5) |
| Voice rights | Public teachers do not clearly document the origin of their voices | Personal use only until clarified |

## 2. Phonemizer findings (measured)

The current vocabulary has 114 entries in ids 1-177 (63 free), `PAD_ID = 178`, table size 179.
`textnorm.py` silently drops any character that is not in the vocabulary.

| Frontend | Six tones kept | `đ` kept | Works with the current vocabulary | Numbers and dates | Licence |
|---|---|---|---|---|---|
| uccharan 1.2.2, `profile="kokoro"` (repo setting) | No, 3 distinct forms for ma/má/mà/mả/mã/mạ | No | Yes, but lossy | Some errors | Apache-2.0 |
| uccharan 1.2.2, default | Yes | Only with new symbols | No: `2 4 5 6 - ɗ ̪` and others missing | Errors on `8h30`, `km/h`, dates | Apache-2.0 |
| sea-g2p 0.13.0 | Yes, digit tone tokens | Only with new symbols | No: tone digits and `ɗ` missing | Good in spot checks (`$20` and `°C` imperfect) | Apache-2.0 (package classifier) |
| vig2p 0.1.2 | Yes, no collisions on 40 test bases | Yes (as `d`) | **Yes, no missing symbols** | Poor, needs a separate normalizer | **No licence declared** |

Also observed: uccharan has no Central accent, and its Southern default output looks wrong on some words
(`tôi` loses its final glide).

## 3. Vietnamese data options

Kokoro-82M itself lists no Vietnamese voice, so it cannot be the teacher.

| Option | Source and licence | Audio | Accent / voices | Durations | Main concern |
|---|---|---|---|---|---|
| **A. Bambu Breeze teacher** (recommended) | [model](https://huggingface.co/Achilles822/bambu-breeze), Apache-2.0 | Generate as much as needed | 10 voices, Northern and Southern, male and female | Built in (`synth_batch(return_dur=True)`), from source reading | Teacher was trained on ~600 h of synthetic audio from an unstated source |
| B. Kokoro-Vietnamese teacher | [model](https://huggingface.co/contextboxai/Kokoro-Vietnamese), Apache-2.0 per model card | Generate as much as needed | 14 voices, accent not labelled | Built in (Kokoro `pred_dur`) | vig2p has no licence; a mirror says voices derive from a multi-speaker recording set |
| C. Real recordings + forced alignment | [VAIS1000](https://huggingface.co/datasets/doof-ferb/vais1000) CC BY 4.0; [InfoRe 25h](https://huggingface.co/datasets/doof-ferb/infore1_25hours) CC BY 4.0 per card | 1 h 40 m (VAIS1000), 25 h (InfoRe) | VAIS1000: one Northern woman; InfoRe: single speaker, region and gender not stated | [MFA Vietnamese](https://mfa-models.readthedocs.io/en/latest/acoustic/index.html) models, CC BY 4.0 (Hanoi and HCMC dictionaries) | InfoRe mirror is unofficial and [Piper lists its licence as unknown](https://huggingface.co/rhasspy/piper-voices/blob/main/vi/vi_VN/25hours_single/low/MODEL_CARD) |

Alternative teacher: [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo), Apache-2.0,
23 voices including Central, 48 kHz. It gives no per-phoneme durations, so it needs forced alignment and resampling.

Not suitable for commercial use: viVoice (CC BY-NC-SA 4.0, research only), VieNeu-TTS-140h (CC BY-NC 4.0),
F5-TTS-Vietnamese-ViVoice (CC BY-NC-SA 4.0). PhoAudiobook is gated and its licence was not checked.

Why option A: its frontend keeps all six tones with dedicated tokens, handles text normalisation, and its token
table is an extension of the Kokoro table that the current vocabulary comes from. Its token ids can be used
directly by the student without resizing the embedding. This has **not been executed yet**; the first step of
the pilot is to verify it.

## 4. Design decision: one frontend for teacher and student

Durations are per teacher token. The student must therefore use exactly the same token sequence as the teacher.
Store the teacher's token ids in the dataset metadata and do not run a second G2P during feature extraction.
uccharan stays for English only.

## 5. Code changes

| Area | Change |
|---|---|
| `src/chotu_tts/cli/textnorm.py` | Add a Vietnamese path (teacher frontend) selected by `vi_*` voices; raise on unknown symbols instead of dropping them |
| Vocabulary | Vietnamese vocab file with tone tokens; tests proving all six tones, `đ`/`d` and `b` stay distinct |
| `data/generate_vi_dataset.py` (new) | Synthesize with the teacher and write audio, token ids and durations in the existing metadata format |
| `data/extract_features.py` | Take voices from config instead of the hard-coded English list; fail on unknown voice (now speaker 0) and on duration length mismatch (now silently interpolated); accept stored token ids |
| `data/features.py` | Validate F0 range and voicing threshold on creaky tones |
| `training/train.py`, `train_vocoder.py` | Options for `num_speakers` and vocab; partial warm start from the English checkpoint; cache or multi-worker data loading |
| `cli/config.py`, `voices.py`, `hub.py` | Vietnamese voice list; load a local model and vocab instead of the English Hugging Face repo |
| `training/export_onnx.py`, `scripts/export_ctts.py` | Export local vocab and voices |
| `native/` | The C++ engine takes token ids, so no G2P change is expected; the WASM demo was not checked |
| Evaluation (new) | ASR word error rate on FLEURS `vi`, tone minimal pairs, audio samples. UTMOS is not validated for Vietnamese |

## 6. Resources

Machine (measured): 44 CPU threads, 125 GB RAM, one AMD Radeon RX 570 8 GB (see below), about 64 GB free on `/data`.

### Disk

| Item | Size |
|---|---|
| Python environment with CPU PyTorch (measured) | ~1.2 GB |
| Bambu teacher files | ~0.3-0.8 GB |
| Audio, 24 kHz 16-bit | 173 MB per hour |
| Features (`.npz`, measured on synthetic arrays) | ~67 MB per hour |
| 5 h pilot, total | under 8 GB |
| 25 h full dataset, audio and features | ~6 GB |
| One end-to-end checkpoint (measured) | ~10 MB |

The current disk is enough.

### Training speed on this machine (measured 2026-12-26)

Real `training/train.py` and `train_vocoder.py` steps on synthetic data, seconds per step. Perceptual losses
(WSS, UTMOS) were off. CPU: 16 threads (22 threads was slower). GPU: RX 570, ROCm 5.7.1, PyTorch 2.3 from the
community image `linasdev0/comfyui-rocm-5.7.1-gfx803`.

| Stage and settings | CPU | RX 570 |
|---|---|---|
| 1, batch 16, crop 128 | 0.052 | 0.060 |
| 2, batch 16, crop 128 | 0.098 | 0.089 |
| 3, small discriminator, batch 4, crop 64 | 0.20 | 0.19 |
| 3, small discriminator, batch 16, crop 64 | 0.73 | 0.44 |
| 3, medium discriminator, batch 4, crop 64 | 7.3 | 1.65 |

Totals for an assumed full run of 20k / 80k / 200k steps (upstream publishes no step counts): small
discriminator at batch 16, about 43 h on CPU and 27 h on the RX 570; medium discriminator at batch 4, about
17 days on CPU and 4 days on the RX 570.

**Do not use the RX 570 as is.** gfx803 has no official ROCm support, and during this benchmark the card
dropped off the PCI bus (kernel oops in `amdgpu`, recovery failed, host reboot needed). The fault was logged
around the time the benchmark force-killed its last run; that link is likely but not proven. Gradient
correctness on this card was not checked.

### CPU pilot (cost 0)

| Step | Size | Time (estimate) |
|---|---|---|
| Teacher synthesis | 5 h audio | ~30 min (from measured speed) |
| Feature extraction | 5 h audio | ~10 min (from measured speed) |
| Stage 1 | 10k steps | ~10 min |
| Stage 2 | 30k steps | ~50 min |
| Stage 3, small discriminator, batch 4 | 20k steps | ~1.1 h |

About half a day of machine time. It proves the pipeline and shows whether tones survive.
It will not produce a finished voice.

### GPU rental (needs approval)

Massed Compute on-demand prices, read from the live provider inventory on 2026-12-26 ([provider](https://massedcompute.com)):

| GPU (1x) | USD per hour | 24-72 h total |
|---|---|---|
| RTX A6000 48 GB | 0.57 | 14-41 |
| L40S 48 GB | 0.97 | 23-70 |
| A100 SXM4 80 GB | 1.42 | 34-102 |

[RunPod](https://www.runpod.io/pricing) is an alternative; its listed prices varied between pages.

[Vast.ai](https://vast.ai) marketplace prices, read from its offer search API on 2026-12-26 (verified hosts,
reliability at least 0.98, one GPU, 8+ effective CPU cores, price includes 50 GB of disk; prices change hourly):

| GPU (1x) | On-demand median USD per hour | 24-72 h total | Interruptible median USD per hour | 24-72 h total |
|---|---|---|---|---|
| RTX 3090 24 GB | 0.25 | 6-18 | 0.17 | 4-12 |
| RTX 4090 24 GB | 0.49 | 12-36 | 0.43 | 10-31 |
| RTX 5090 32 GB | 0.74 | 18-53 | 0.56 | 13-40 |

Bandwidth is billed separately (about USD 0.01 per GB, under USD 1 for this project). Both training scripts
accept `--resume`, so an interruptible instance is usable if checkpoints are kept.

The 24-72 GPU-hour range is an **estimate** (a few hundred thousand steps plus one retry). No benchmark was run
on a rented GPU. Suggested choice: one RTX 3090 on demand with a ceiling of **USD 25**. Before committing to
it, run a 10-minute benchmark on the rented machine, recompute, and destroy the instance when training ends
(a stopped instance still bills storage).

### Voices and voice cloning

A voice is one 224-value row in `voice_table`; there is no reference-audio encoder, so the model cannot
clone a voice from a sample at synthesis time (it can only pick or blend trained voices). Adding a voice
later needs new data for it, a resized voice table (not supported by the current scripts) and more training
that mixes old and new data. For reference-audio cloning without training, see
[VieNeu-TTS v3 Turbo](https://github.com/pnnbao97/VieNeu-TTS) (3-8 s clip, reported, not tested here).

## 7. Plan with gates

1. **Teacher check (CPU):** run Bambu, verify token ids and durations, produce samples. Gate: a human picks the voice.
2. **Code changes and tests (CPU):** section 5, minimum needed for one voice. Gate: tone tests pass.
3. **CPU pilot:** section 6. Gate: speech is recognisable and tones are audibly distinct.
4. **GPU training:** only after approval of GPU type, hourly price and ceiling.
5. **Evaluation and export:** metrics, samples, ONNX and `.ctts`.

## 8. Decisions

Decided 2026-12-26, after listening to the samples:

- Teacher: Bambu Breeze (option A).
- Voices: two Southern voices, `vi_nu6_nam` (Tường Vy, female) and `vi_nam8_nam` (Tuấn Kiệt, male).

The machine tone check scored both below the best Northern voices (42 and 33 out of 60). It may be biased
against Southern speech, so tone minimal pairs for these two voices need a listening test at every gate.

Open:

1. Use: personal or commercial. Commercial use needs a teacher or recordings with documented voice rights.
2. GPU budget, for step 4 only.

## 9. Teacher sample run (measured)

- CPU, 4 cores of a Xeon E5-2696 v4: Bambu (ONNX) 2.9 to 3.1x real time, Kokoro-Vietnamese (PyTorch) 3.0 to 3.2x.
- Bambu reads numbers, date and price correctly. Kokoro-Vietnamese has no text normalizer and garbles them, so text must be normalized first.
- Both chosen voices pass `scripts/check_bambu_teacher.py`: every test token id fits the 179-row Chotu table, the
  six tones give distinct id sequences, and frame counts times 600 equal the audio length exactly.
- Data generation speed (measured, 16 CPU cores): Bambu in 4 processes of 4 threads runs at 10x real time
  (one process: 2.8x); feature extraction runs at 35x real time in one process. A 25 h dataset therefore takes
  about 2.5 h to synthesize and under 1 h to extract. The dataset generation script is not written yet.
- 12 ids emitted by the test texts have no symbol in the current Chotu vocabulary, including all six tones:
  7, 8, 26, 28, 79, 144, 145, 146, 149, 150, 151, 152. Their embedding rows need explicit initialization
  before training. Details are in `docs/notes/vi-teacher.md`.

## 10. Not verified

- Tone correctness of the teachers by ear. Only a machine check with two speech recognizers was done.
- Training step counts and GPU hours.
- Voice provenance of every public teacher.
- Licences of PhoAudiobook and vig2p, and the exact terms of the Kokoro-Vietnamese GitHub repository.
