# Vietnamese CPU pilot

## Pipeline files

- `data/generate_vi_dataset.py` runs the pinned Bambu Breeze ONNX teacher on CPU. It records the teacher token sequence, including Chotu's leading and trailing `0`, and the effective `pred_dur` vector. The two ordered speakers are `vi_nu6_nam` (speaker 0) and `vi_nam8_nam` (speaker 1). Generation resumes by the `(voice, text)` pair already present in `manifest.jsonl`; an interrupted WAV without a manifest row is safely regenerated.
- `data/extract_features.py --voices vi_nu6_nam,vi_nam8_nam` selects strict manifest mode. It uses stored IDs and durations, rejects IDs outside `[0,179)`, unrecognized voices, missing IDs, count mismatches, and any audio/duration mismatch. It never invokes text normalization or G2P for these rows. The default English path remains unchanged.
- `scripts/run_vi_pilot.sh` runs generation, feature extraction, three training stages, then paired holdout synthesis. `scripts/sample_vi_pilot.py` uses the exact IDs in the holdout manifest and writes teacher/student WAV pairs.
- `data/vi_pilot_smoke.csv` is a short smoke input. `data/vi_pilot_holdout.csv` contains 20 separate prompts and is never fed to feature extraction or training.
- The launcher excludes holdout text from training, even if the Common Voice TSV contains the same sentence.

## Text and checkpoint sources

The full-run input is `pilot/input/vi_sentences.tsv` (38,720 sentences), built by `scripts/prepare_vi_sentences.py` (quote and dash cleanup, 2-30 words, exact deduplication, shuffle seed 0) from two dumps kept next to it. All 38,720 sentences pass the teacher tokenizer.

| Source | File | Version | Licence | SHA-256 |
|---|---|---|---|---|
| [Common Voice sentence collector](https://github.com/common-voice/common-voice/blob/154dda177b3c45db8423b4f970bd131490b224b1/server/data/vi/sentence-collector.txt) (5,711 lines) | `common_voice_vi_sentence-collector.txt` | commit `154dda1` | CC0-1.0 | `6e6b9d0c3db850237cc916811951c6536809eeccc15786bb8bdfa5d6b63c2552` |
| [Tatoeba](https://tatoeba.org) Vietnamese export (33,328 sentences) | `tatoeba_vie_sentences.tsv.bz2` | downloaded 2026-12-26 from `downloads.tatoeba.org/exports/per_language/vie/` | CC BY 2.0 FR (attribute Tatoeba and its contributors) | `a0125e3b17c0c6c308f0d47504ab25b994e8575c7fd5544a58758153c5687be2` |

The two small CSVs in `data/` were written specifically for this project and are dedicated to CC0-1.0. They contain the six-tone set, `đ`, numbers, and dates. The holdout file is separate from train input.

The optional stage-3 initialization is the official Chotu v0.3 release checkpoint `KingNish/Chotu-TTS-v0.3` (`chotu_tts_v0_3.pt`, 4.4 MB), identified as Apache-2.0 on the model card. Its state dictionary contains `vocoder_state_dict`; the stage-3 launcher initializes that vocoder from this release and initializes its predictor from the trained stage-2 checkpoint. The checkpoint has no speaker embedding table. Source: <https://huggingface.co/KingNish/Chotu-TTS-v0.3>.

## Run

The official checkpoint and the sentence file live under `/data/OpenBot/Shared/chotu-tts-vi/pilot/` (`chotu_tts_v0_3.pt`, `input/vi_sentences.tsv`). The launcher checks files through `/data` (or `HOST_DATA_ROOT` when run on the host) and mounts them by their host paths.

```bash
export PATH=/data/.local/bin:$PATH
DETACH=1 /data/Source/chotu-tts-vi/scripts/run_vi_pilot.sh
docker logs -f chotu-vi-pilot-run
```

This launches the restricted CPU container (`--network none`, dropped capabilities, no-new-privileges, UID/GID 1000, 16 CPUs, no Docker socket). Default targets are 5 audio hours per voice, then stage 1 to 10,000 steps, stage 2 to 40,000 total steps (30,000 additional, since it resumes stage 1) and stage 3 to 20,000 steps. Every stage resumes from its latest checkpoint when the same command is run again (remove the stopped container first). `--save-every 1000` is retained.

For a short end-to-end smoke run:

```bash
export PATH=/data/.local/bin:$PATH
SMOKE=1 /data/Source/chotu-tts-vi/scripts/run_vi_pilot.sh
```

Smoke mode uses four training prompts per voice, two held-out prompts per voice and 20/40/20 steps. Real results go to `pilot/run/`, smoke results to `pilot/smoke/` (`RUN_NAME` overrides this).

## Alignment and pitfalls

- Bambu produces `len(ids)+2` durations because it sees `[0] + ids + [0]`. Each duration is a 600-sample (25 ms) frame; Chotu features use 300-sample (12.5 ms) hops, so strict extraction doubles each duration and requires an exact sum. It does not interpolate or renormalize this path.
- `clean_edges` alters quiet edge samples but preserves the waveform length. Keep the original `pred_dur` vector with that audio.
- Generation stops after reaching the requested duration, with up to three extra clips per voice in flight. It fails with exit code 2 if the text input is exhausted before the target; add more licensed text and rerun to resume.
- Do not use `textnorm.py` on these rows: doing so would re-tokenize the Bambu IDs and could change Vietnamese tone tokens.
- The stage-3 release initialization is only for the vocoder. The Vietnamese predictor is trained from scratch because the release predictor is English.
- The holdout WAVs and model checkpoint are internal pilot artifacts. Bambu's model license does not settle the rights or provenance of the synthesized speaker identities.

## Smoke result and timing

The restricted CPU container completed the full miniature path with 8 train clips (4 per voice), 4 separate holdout clips (2 per voice), 8 feature files, stage 1 at 20 steps, stage 2 at step 40 (20 updates after stage 1), and stage 3 at 20 steps. It wrote four teacher/student WAV pairs under `pilot/samples/`. Six focused feature test functions passed in the same container, including strict duration conversion, unknown voice/ID rejection, and a strict CLI extraction without a vocab download. The image does not include `pytest`, so those test functions were invoked directly; the legacy English tests that require downloading the released vocab were not run offline.

Measured with 16 PyTorch threads and the requested batch sizes (stage 1/2 batch 16; stage 3 batch 4): stage 1 took 1.5 s for 20 steps, stage 2 took 2.0 s for 20 updates, and stage 3 took 4.4 s for 20 steps. Eight short teacher clips generated in about 6 s; four holdout clips also took about 6 s. Eight feature extractions took about 0.9 s. At those smoke rates, a straight-line estimate for the requested training targets is roughly 13 min (stage 1, 10k), 33 min (stage 2, 20k additional), and 73 min (stage 3, 20k), or about 2 hours of training. This is a rough estimate: the smoke set is tiny and real audio durations, CPU scheduling, and data loading may change throughput. The previous measured Bambu rate was about 10x real time; 10 audio hours therefore suggest about 1 hour of generation. At about 35x real time for feature extraction, 10 hours suggest about 17 min. A full run may take around 3 hours total, before resume or retries.

The smoke was executed using the same pinned image and security flags with a streamed input bundle because the Docker host bind-root path (`/data/docker-data/openbot-personal`) is not visible inside this agent container. The host launcher in `scripts/run_vi_pilot.sh` was syntax-checked, but its host-side bind mounts were not exercised here. The full 5-hour-per-voice Common Voice run has not been generated or trained. Student tone intelligibility, regional voice quality, commercial voice rights, and a human listening review remain unverified.

## Pilot result (2026-12-26, CPU, 16 threads)

The full run finished without errors in 4 h 05 min: generation and features about 72 min, stage 1 983 s (10k steps), stage 2 4,400 s (to 40k), stage 3 4,963 s (20k). Data: 13,304 clips, 5.00 h per voice, 0 rejected. Outputs are in `pilot/run/` (log: `train.log`).

Stage 2 validation loss flattened: 38.67 at 20k, 37.46 at 30k, 37.12 at 40k. Stage 1 validation at 10k: duration MAE 0.63 frames, r 0.98.

Recognition check with `scripts/eval_vi_pilot_asr.py` on the 20 held-out sentences (model `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, revision `0a363e9`, MIT; faster-whisper 1.2.1, int8 CPU). Syllable error rate:

| Voice | Teacher | Student | Student, tone marks ignored |
|---|---|---|---|
| `vi_nu6_nam` | 4.8% | 56.3% | 49.7% |
| `vi_nam8_nam` | 7.8% | 62.9% | 59.3% |

The student is not intelligible enough yet. Errors are not mainly tone marks, but Whisper guesses tones from context, so this does not clear tone quality. Likely next check, before any paid run: find which part loses the words (decoder or vocoder), for example by vocoding ground-truth features of Vietnamese clips and comparing the recognition rate.

## Why the first pilot sounded broken (2026-12-26)

`scripts/diagnose_vi_pilot.py` splits the model into predictor (text to acoustic features) and vocoder (features to audio). Syllable error rate on the 20 held-out sentences, same recognition model as above:

| Features from | Durations | Vocoder | `vi_nu6_nam` | `vi_nam8_nam` |
|---|---|---|---|---|
| Teacher audio itself | - | - | 4.8% | 7.8% |
| Extracted from teacher audio | teacher | untouched v0.3 release | 7.8% | 11.4% |
| Extracted from teacher audio | teacher | stage-3 fine-tuned | 6.0% | 10.2% |
| Stage-2 predictor | teacher | release | 38.3% | 31.7% |
| Stage-3 predictor (first pilot) | teacher | stage-3 | 54.5% | 64.1% |
| Stage-3 predictor, stage-2 pitch and voicing | teacher | stage-3 | 38.9% | 43.7% |
| Stage-2 predictor, 40k steps | predicted | release | 31.1% | 29.3% |
| + 10k steps, lr 5e-4, 96-frame crops | predicted | release | 65.3% | 62.3% |
| + 5k more steps, 400-frame crops (16 min) | predicted | release | **7.8%** | **9.6%** |
| same predictor | predicted | stage-3 | 9.0% | 13.8% |

Findings:

- The vocoder is not the problem.
- Stage-2 training only ever saw 96-frame (1.2 s) crops, while 99.7% of training clips are longer (median 202 frames). More steps at 96 frames lowered the validation loss but made full sentences worse: on held-out data, normalized mcep error went from 0.46 to 0.44 on 96-frame chunks and from 0.50 to 0.55 on full sentences. The validation loss uses the same crop length, so it does not show this.
- The learning rate (1e-4 with cosine decay) was too low; the flat stage-2 curve did not mean the model had converged.
- Stage-3 joint training damaged the predictor, mostly pitch: median F0 error with teacher durations went from about 115-130 cents to about 1,100-2,400 cents. The likely cause is waveform-loss gradients flowing through F0 into the oscillator phase; this was not isolated further.
- With 400-frame crops: median F0 error 66-93 cents, voicing error 4-9%.

Best weights so far: `pilot/run/probe_crop/stage2/checkpoints/v03_s2_step55000.pt` with the release vocoder (speaker vectors `af_heart` for the female voice, `am_adam` for the male voice). Audio: `pilot/run/diagnose_crop/rescue_release/`.

`scripts/run_vi_pilot.sh` now trains stage 2 with 400-frame crops, batch 8 and lr 5e-4, and keeps the predictor frozen in stage 3. The changed script passed the smoke run; a full run from scratch with these settings, and a vocoder-only stage 3, have not been done. Recognition scores do not measure tone quality or naturalness; that still needs listening.

## Date reading (2026-12-26)

The pinned teacher normalizer reads "ngày 5 tháng 4 năm 2025" as "ngày năm tháng bốn năm hai nghìn không trăm hai mươi lăm", which nobody says. This is a text rule, so more training on the same input does not change it. `data/vi_dates.py` (`say_dates`) rewrites dates before the normalizer ("ngày mùng năm tháng tư năm hai ngàn hai mươi lăm"; the project owner chose the southern "ngàn" for years), and `data/generate_vi_dataset.py` applies it. Any future inference path must call it before `encode_ids` too. Tests: `tests/unit/data/test_vi_dates.py`.

### Date fine-tune (CPU)

`scripts/run_vi_dates_finetune.sh` reproduces it in about 2 hours on 16 threads.

- Data: 600 date sentences in two voices (1,200 clips, 1.4 h) from `scripts/make_vi_date_sentences.py` (frames written for this project, CC0-1.0), voiced by the same pinned teacher. 25 pilot clips whose text the rule rewrites were left out, giving 13,279 pilot clips plus 1,200 date clips.
- Training from the step 55,000 predictor: 5,000 steps on the duration head only (stage 1), then 30,000 decoder steps (stage 2, 400-frame crops, batch 8, lr 3e-4 cosine). Final checkpoint: `pilot/dates/stage2/checkpoints/v03_s2_step90000.pt`, used with the release vocoder.
- Loss was still falling slowly at the end (about 1% over the last 10,000 steps).

Held-out sentences, teacher durations (female / male), before to after:

| Set | F0 median error (cents) | Mel-cepstrum L1 | Pitch spread vs teacher |
|---|---|---|---|
| 20 general | 66 / 93 to 52 / 83 | 0.042 / 0.043 to 0.039 / 0.040 | 0.95 / 0.93 to 0.94 / 0.92 |
| 20 date | 64 / 91 to 48 / 73 | 0.045 / 0.045 to 0.039 / 0.041 | 0.94 / 0.94 to 0.90 / 0.93 |

"Before" reads the same rewritten text, so the change is from training alone. Recognition error on the date set did not move (female 0.6%, male 1.8% before and after; teacher 0% and 1.2%). Pitch spread did not improve. Not checked by ear. Audio: `pilot/listen-v4/`.

## Flat intonation (2026-12-27)

The project owner still hears both voices as flat and unnatural. Findings:

- The student already follows the Bambu teacher's pitch: std of voiced pitch 3.3 / 4.1 semitones (female / male) against 3.5 / 4.1 for the teacher on general sentences, and 3.3 for male read speech (30 FLEURS clips, CC BY 4.0). Pitch spread includes lexical tones, so it does not measure phrasing or rhythm.
- Bambu Breeze states it was trained only on synthetic audio. That is a likely ceiling on how natural any student of it can sound (not proven).
- Candidate teacher to compare: VieNeu-TTS v3 Turbo (`pnnbao-ump/VieNeu-TTS-v3-Turbo`, snapshot b5daee7, SDK 3.7.1, Apache-2.0). Its card says preset-voice speakers consented to AI training and synthetic speech and allows commercial use; the training corpus is not disclosed. Image: `vieneu.Dockerfile` in the shared folder (needs `tokenizers<1`).
- Open issues before using it: it gives no phoneme durations (an alignment step is needed), it sampled about 3 s of compute per second of audio on 16 threads, and it is non-deterministic, so a small regression model may average its variation back out.
- Comparison audio: `pilot/listen-v5/`.

## VieNeu teacher trial (2026-12-27)

The project owner confirmed that the VieNeu voices sound better, so a small trial was run with Thục Đoan (female) and Adam (male). These two were picked by default, not chosen by the owner.

Data and alignment:

- Teacher: VieNeu-TTS v3 Turbo, snapshot b5daee790bf7f94da74232259b4d8388dd2b80a7, SDK 3.7.1, Apache-2.0. Text: 4,000 general sentences and 600 date sentences per voice.
- `data/generate_vieneu_dataset.py` (`synth`, then `align`): 9,200 clips generated, 9,198 kept, 5.86 h of audio. Synthesis took about 63 min with 8 processes of 2 threads each (about 0.18 s of compute per second of audio; the slower figure above was for a single process).
- Durations come from `data/vi_align.py`, using the StyleTTS2 text aligner shipped with Bambu Breeze (`weights/asr_aligner.pth`, sha256 14e128206d1a39920f018c3e4bd89e3cbe3d7a2d9b4e6aeb54ea7a096b09c7d2). On 80 Bambu clips with known durations the mean boundary error was 0.68 frames (25 ms per frame), 97.5% within 2 frames.

Training (`scripts/run_vi_vieneu_finetune.sh`, CPU only, about 2.3 h): starts from the date fine-tune checkpoint (step 90,000), duration head 5,000 steps, decoder 30,000 steps, text encoder frozen. Final checkpoint: `pilot/vieneu/stage2/checkpoints/v03_s2_step125000.pt`.

Holdout metrics, before to after (the teacher samples randomly, so frame metrics against one rendition overstate the error):

| Metric | Thục Đoan | Adam |
| --- | --- | --- |
| F0 error (cents) | 217 to 130 | 577 to 213 |
| Mel-cepstrum L1 | 0.120 to 0.077 | 0.119 to 0.073 |
| Pitch spread vs teacher | 0.82 to 0.93 | 0.73 to 0.91 |
| Length error | 28% to 11% | 23% to 9% |

ASR syllable error (faster-whisper large-v3-turbo, 19 general and 20 date sentences per voice; small set, digits written by ASR inflate the figures):

| Set | Thục Đoan teacher / model | Adam teacher / model |
| --- | --- | --- |
| General | 14.6% / 14.0% | 7.0% / 24.2% |
| Date | 3.4% / 2.1% | 1.2% / 4.0% |

Result: the model picks up the new voices, but it is not yet as clear as the previous Bambu-voice model (general sentences 7-10%), and the male voice slurs words noticeably. Mel-cepstrum error is about twice that of the Bambu-voice model (0.04). Cause not yet isolated; candidates are the frozen encoder, the small data set, teacher randomness and the unchanged release vocoder.

Listening samples: `pilot/listen-v6/` (1 = trial model, 2 = VieNeu teacher, 3 = previous Bambu-voice model).

## VieNeu larger run (2026-12-27)

The owner chose Thục Đoan and Adam as the two voices to use.

Why the trial voice was slurred:

- The per-frame F0 estimator (`estimate_f0_autocorr`) doubles low pitch when the fundamental is weak, because the windowed autocorrelation is not window-normalized. About a third of Adam's voiced frames were doubled. `data/features.py` now also has `estimate_f0_tracked` (window-normalized, Viterbi per voiced run), selected with `data/extract_features.py --f0-tracker viterbi`. The default is unchanged. Do not mix trackers in one `--out-dir`. Agreement with an independent long-window reference for Adam went from 63.4% to 94.4%.
- Vocoder input check (ground-truth features, general sentences): ASR error for Adam went from 17.2% to 10.8% with the new tracker on the release vocoder.

Vocoder fine-tune: `training/train_vocoder.py` on ground-truth features only, 20,000 steps, about 1.6 h on CPU, checkpoint `pilot/vieneu/voc2/checkpoints/v03_s3_latest.pt`. Ground-truth features through it: Thục Đoan 15.3%, Adam 8.3%.

Predictor run (`scripts/run_vi_vieneu_finetune.sh`): 22,000 clips (12.95 h, 0 rejected), features re-extracted with the Viterbi tracker, starting from the trial checkpoint (step 125,000). Duration head 5,000 steps, decoder 40,000, then the whole predictor (text encoder included, voice table frozen) 40,000. About 8 h on CPU including alignment and feature extraction. Final checkpoint: `pilot/vieneu/big/stage3/checkpoints/v03_s3_latest.pt`.

ASR syllable error (faster-whisper large-v3-turbo, 19 general sentences per voice, 157 syllables; a few percent of noise is expected):

| Predictor + vocoder | Thục Đoan | Adam |
| --- | --- | --- |
| VieNeu teacher audio | 14.6% | 7.0% |
| Trial model + release vocoder | 14.0% | 24.2% |
| Decoder stage + release vocoder | 11.5% | 11.5% |
| Decoder stage + fine-tuned vocoder | 8.9% | 8.9% |
| Full run + release vocoder | 10.2% | 6.4% |
| Full run + fine-tuned vocoder | 8.3% | 6.4% |

Date sentences (20 per voice), full run with fine-tuned vocoder: Thục Đoan 6.1% (teacher 3.4%, trial 2.1%), Adam 0.3% (teacher 1.2%, trial 4.0%). Most of the Thục Đoan errors are the recognizer writing "mười năm" as the number 15; "xóm" heard as "sóng" also recurs.

Scoring below the teacher does not mean the model sounds better than the teacher: ASR only measures whether the words can be recognized. Naturalness still needs listening.

Listening samples: `pilot/listen-v7/` (1 = full run with fine-tuned vocoder, 2 = VieNeu teacher, 3 = trial model).

## Final model and cleanup (2026-12-28)

The owner closed training. Quality is acceptable but below the VieNeu teacher.

- Final model: `model/chotu_vi_vieneu.pt` in the shared project folder (898,886 parameters, 3.6 MB), run with `scripts/speak_vi.py`. Its output was checked against the `listen-v7` samples (same length, max sample difference 0.0005).
- Removed: generated datasets and features, intermediate checkpoints, the ASR and teacher model downloads and their images. The paths to them in the sections above no longer exist.
- Kept: sentence lists (`pilot/input`, `pilot/vieneu/input`, `pilot/dates/*.csv`), listening samples, final checkpoints, logs. Data can be regenerated with `data/generate_vieneu_dataset.py` after downloading the teacher again.
