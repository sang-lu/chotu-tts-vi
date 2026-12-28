# Bambu Breeze teacher verification

Checked on 2026-12-26 with the local Bambu Breeze snapshot `53ef1c1` and the two selected Southern voices, `vi_nu6_nam` (Tường Vy) and `vi_nam8_nam` (Tuấn Kiệt). The ONNX models and teacher Python code ran on CPU in `chotu-tts-samples:local`, with Docker networking disabled, all Linux capabilities dropped, a non-root UID, a read-only root filesystem, and no Docker socket in the container. No weights were downloaded, and no training was run.

## Result

**Token index bounds: PASS for both voices.** The current Chotu v0.3 token table has 179 embedding rows, `PAD_ID = 178`, and 114 used vocabulary entries. Every ID emitted for the test text, including the tone-only probe, is in `[0, 177]`; none is the padding row. The test was:

> Ma, má, mà, mả, mã, mạ. Đường về ngày 26/12/2026, lúc 8h30, dài 12 km.

The six tone suffix IDs from the word-aligned Bambu frontend are distinct:

| Syllable | Tone ID |
|---|---:|
| ma (ngang) | 144 |
| má (sắc) | 146 |
| mà (huyền) | 145 |
| mả (hỏi) | 149 |
| mã (ngã) | 150 |
| mạ (nặng) | 151 |

None of these six tone rows has a symbol in the current Chotu vocabulary. The test IDs that do overlap with existing Chotu symbols are: `3 ,`, `4 .`, `16 space`, `43 a`, `44 b`, `45 c`, `47 e`, `48 f`, `50 h`, `51 i`, `52 j`, `53 k`, `54 l`, `55 m`, `56 n`, `57 o`, `61 s`, `62 t`, `63 u`, `64 v`, `65 w`, `66 x`, `68 z`, `86 ɛ`, `112 ŋ`, and `133 ʧ`. These IDs preserve their existing English-trained row meanings. Other emitted IDs are within bounds but unused by the current 114-entry vocabulary; their Chotu rows need an explicit initialization plan before training.

**Duration/sample alignment: PASS for both voices.** The effective duration vector has exactly `len(ids) + 2` values, accounting for the leading and trailing boundary tokens. Every value is an integer frame count, and its sum times 600 samples per frame equals the raw waveform length at 24 kHz. `clean_edges` changes waveform samples near the edges but does not trim or pad the array: the sample-count delta is 0 in every run.

| Voice | Text piece | IDs | Frame values | Total frames | Samples/frame | Audio samples before → after `clean_edges` | Length delta |
|---|---|---:|---:|---:|---:|---:|---:|
| Tường Vy | six tone syllables | 29 | 31 | 98 | 600 | 58,800 → 58,800 | 0 |
| Tường Vy | digits/date sentence | 142 | 144 | 322 | 600 | 193,200 → 193,200 | 0 |
| Tuấn Kiệt | six tone syllables | 29 | 31 | 116 | 600 | 69,600 → 69,600 | 0 |
| Tuấn Kiệt | digits/date sentence | 142 | 144 | 300 | 600 | 180,000 → 180,000 | 0 |

The returned duration output can include batch padding. The checker records the raw output count and verifies the effective prefix of `len(ids) + 2`, matching `bambu_onnx.py`'s current handling. `clean_edges` only attenuates/zeros quiet edge regions; its output stays the same length, so keep the original frame vector with that audio.

## Source symbols and pitfalls

- `code/may_kokoro/tokens.py`: `encode_ids_words()` returns IDs with source-word indexes; the Vietnamese mapper appends a dedicated tone row after the last vowel in each syllable. `encode_ids()` is its ID-only wrapper.
- `code/text_tools.py`: `split_sentences()` breaks the complete test text into two pieces before synthesis.
- `code/bambu_onnx.py`: second `bambu_synth.onnx` output is per-token frame counts. The wrapper uses the prefix matching the input sequence.
- `code/audio_tools.py`: `clean_edges()` masks stray edge sounds and explicitly preserves waveform length.
- The synth has leading/trailing token IDs (`0`); therefore its duration vector is `len(ids) + 2`, not just `len(ids)`.
- Tone rows and other free rows are valid indices, but the Chotu table has no vocabulary symbol for them. Bounds safety does not mean those embedding rows are trained or initialized for Vietnamese.
- The repository does not currently contain a versioned `vocab.json`; the checker carries the 114-entry Chotu baseline used for this comparison. Refresh that baseline if the Chotu vocabulary changes.

## Repeat the check

From the repository root:

```bash
python3 scripts/check_bambu_teacher.py
```

Use `--teacher-dir /path/to/bambu-breeze-53ef1c1` to select another local snapshot. The runner sends only the required local teacher files and checker into an ephemeral, offline, resource-limited container over stdin; it does not mount any host path. The checker prints JSON and exits nonzero on a failed assertion.

## Suggested dataset fields

Store the exact Bambu token sequence and effective per-token frame counts beside each generated utterance, for example `teacher_token_ids` and `teacher_token_frames`. Include the teacher snapshot/revision, voice ID, and `samples_per_frame` (600 at 24 kHz) in the row or dataset-level metadata. Derive Chotu input directly from the stored IDs; do not run a second G2P pass. Validate `len(teacher_token_frames) == len(teacher_token_ids) + 2` and `sum(teacher_token_frames) * samples_per_frame == audio_num_samples` before feature extraction. If a later data format strips boundary tokens, strip the matching two duration entries at the same time and document that convention.

## Still unverified

- Human-perceived tone accuracy, especially Southern hỏi/ngã production.
- Actual Chotu checkpoint contents for unused rows; this check validates the 179-row architecture/table bounds and the 114-entry symbol map, not learned values in any checkpoint.
- Rights/provenance of the teacher voices.
- Any student training, resulting voice quality, or whether every downstream data/feature stage preserves these exact durations.
