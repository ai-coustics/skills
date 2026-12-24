---
name: ai-coustics-parameter-tuning
description: >
  Grid-search the public AIC SDK parameters on the user's labeled audio and recommend the
  values to use: VAD sensitivity, speech hold duration and minimum speech duration, scored
  frame-wise against speech segments, and the Quail enhancement level, scored by the word
  error rate of the user's STT. Recommends a non-default value only when the gain holds on
  held-out clips, and writes an HTML or PDF report on request. Trigger this skill when the
  user asks to: tune, optimize, calibrate or grid-search ai-coustics SDK parameters, find
  the best VAD sensitivity or enhancement level for their data, check whether the defaults
  are right for their use case, or benchmark parameter settings on labeled recordings or a
  public evaluation set. Also trigger when the user references "parameter tuning", "grid
  search", "parameter sweep", "best enhancement level" or "recommended
  parameters". For detecting speech without labels use ai-coustics-voice-activity-detection;
  for enhancing files use ai-coustics-speech-enhancement.
license: MIT
metadata:
  author: ai-coustics
  version: "1.0.0"
---

# Parameter tuning: grid search over the AIC SDK parameters

`scripts/tune.py` runs the SDK over labeled audio at every point of a parameter grid,
scores each point and prints the values to use with a code snippet that sets them. The
model decides the task:

| Product | Alias | Parameters searched | Label needed | Metric |
|---|---|---|---|---|
| VAD Voice Focus | `vad-vf` | `sensitivity`, `speech_hold_duration`, `minimum_speech_duration` | speech segments of the primary speaker | frame-wise F1 |
| VAD Multi Speaker | `vad-ms` | same | speech segments of every speaker | frame-wise F1 |
| Quail Voice Focus | `quail-vf` | `enhancement_level` | transcript of the primary speaker only | WER of an STT on the enhanced audio |
| Quail Multi Speaker | `quail-ms` | `enhancement_level` | transcript of every speaker | WER of an STT on the enhanced audio |

**Nothing here is pinned to an SDK or model generation.** Aliases and family specs
resolve at run time to the newest build the installed SDK can load. Parameter defaults,
block sizes and delays are read from the model.

**Note:** `{BASE_DIR}` = this skill's directory. Claude Code prints it as the base
directory when the skill loads; in other agents it is wherever the skill was installed.

---

## Prerequisites

- `uv` on PATH. The scripts declare their dependencies inline and run with `uv run`.
- An AIC SDK license key in one of `AIC_SDK_LICENSE_KEY`, `AIC_LICENSE_KEY`,
  `AIC_SDK_LICENSE`, or passed with `--license-key`. Generate a self-service key at
  https://developers.ai-coustics.com.
- Network access to `artifacts.ai-coustics.io` for the model catalog and download.
  Offline: pass a pre-downloaded `.aicmodel` with `--model-path`.
- Labeled audio (see step 2). At least 30 clips from the user's real traffic.

If no key is present, ask the user to set the env var before running. Never echo the
key value into chat or logs.

---

## Steps

Run from the user's project directory.

1. **Pick the model.** Use the model the user runs in production. `--list-models` prints
   what the installed SDK can load.
2. **Get labeled data.** Ask the user for recordings with labels. With none to hand,
   start with a public set (CC BY-NC 4.0, evaluation only):

   ```bash
   uv run {BASE_DIR}/scripts/fetch_dataset.py                 # lists the sets
   uv run {BASE_DIR}/scripts/fetch_dataset.py NAME DEST       # downloads one from Hugging Face
   ```

   `DEST` is then the `DATA` argument below. Each clip comes with a transcript and the
   primary speaker's speech segments. Pick the set closest to the user's audio and say
   that values tuned on public data are a starting point, to be confirmed on their own
   recordings.
3. **Put the data in one of two layouts.**
   - `manifest.jsonl`, one object per line:
     `{"audio": "calls/a.wav", "transcript": "...", "speech": [[0.42, 3.1], [4.0, 6.25]]}`.
     Paths are relative to the manifest; `speech` holds start and end seconds.
   - A folder of audio files with sidecars of the same name: `a.txt` (transcript),
     `a.rttm` or `a.csv` (rows of `start,end` in seconds).
4. **Run the search.**

   ```bash
   uv run {BASE_DIR}/scripts/tune.py DATA --model vad-vf --out tuning/vad --html
   uv run --with faster-whisper {BASE_DIR}/scripts/tune.py DATA --model quail-vf --stt whisper:small --out tuning/quail --html
   ```

   For Quail, use the STT the user runs in production. If they target no specific STT,
   run the search once per STT with at least two different ones and a separate `--out`
   for each, then compare the verdicts: STTs can prefer different enhancement levels.
5. **Report the printed verdict and code snippet.** The verdict names the values that
   differ from the defaults; the snippet sets every searched parameter. Then apply the
   values where the user's code creates the VAD or enhancer context. If the speech hold
   changes, pass on the printed trade-off note. If the verdict is inconclusive, suggest
   collecting more representative recordings.

---

## Models

| Alias | Family spec | Resolves to |
|---|---|---|
| `vad-vf` | `vad-vf-16khz` | newest VAD Voice Focus |
| `vad-ms` | `vad-ms-16khz` | newest VAD Multi Speaker |
| `quail-vf` | `quail-vf-l-16khz` | newest Quail Voice Focus L |
| `quail-ms` | `quail-ms-l-16khz` | newest Quail Multi Speaker L |

`--model` also takes any family spec (a model ID without the version, such as
`quail-vf-s-16khz`) or an exact ID from `--list-models`. Repeat `--model` to compare
Quail variants in one run, for example the L and S sizes. A VAD run takes one model.

---

## Script arguments

| Argument | Meaning |
|---|---|
| `DATA` | Folder with `manifest.jsonl`, a manifest file, or a folder of audio with sidecar labels. |
| `--model SPEC` | Alias, family spec or exact model ID. Repeatable for Quail. |
| `--model-path PATH` | Local `.aicmodel` file, for offline use. Repeatable. |
| `--list-models` | Print the VAD and enhancement models the installed SDK can load, then exit. |
| `--grid NAME=start:stop:step` or `--grid NAME=v1,v2` | Replace one axis; repeat per axis. The model default is always included. |
| `--objective` | VAD only: `f1` (default), `f2` when missed speech costs more, `f0.5` when false triggers cost more, `accuracy`. |
| `--stt` | Quail only. `whisper:<size>` runs locally and needs `--with faster-whisper`; `deepgram:<model>` needs `DEEPGRAM_API_KEY` and uploads the audio to Deepgram; `cmd:<command>` runs any command that takes `{wav}` and prints the transcript. |
| `--language` | STT language and text normalizer (English rules for `en`, basic otherwise). |
| `--out DIR` | Write `recommendation.json`, `results.json` and the STT cache. Nothing is written without it. |
| `--html`, `--pdf` | Also write `report.html` and `report.pdf` to `--out`. PDF needs Chrome, Chromium or Edge. |
| `--limit N` | Use the first N labeled clips, for a quick trial. |
| `--jobs N` | Worker threads (default: CPU count, at most 16). |
| `--license-key KEY` | Override the license env vars. |

VAD parameter direction: a lower `sensitivity` threshold detects more speech,
`minimum_speech_duration` delays speech onsets and `speech_hold_duration` delays speech
ends. For late or missed onsets search with `--objective f2`; for false triggers `f0.5`.

The [speech hold](https://docs.ai-coustics.com/models/voice-activity-detection/vad#speech-hold-duration)
is a trade-off that the frame-wise score does not capture. A shorter hold can split speech
into fragments and signal end of speech too early; a longer hold adds end-of-turn latency.
The right balance depends on the user's application.

---

## Output

The verdict and snippet go to stdout. With `--out DIR`:

- `recommendation.json`: the model, parameter values, metrics, held-out gain with its
  interval and the verdict. When unprocessed audio beats every setting tested, `model` is
  null, `params` is empty and `metrics` are those of the unprocessed audio.
- `results.json`: every grid point and every clip.
- `report.html`, `report.pdf` on request: verdict, grid heatmap or WER curve, the full
  table and per-clip scores, rendered from `assets/report_template.html`.
- `stt_cache/` (Quail): STT transcripts, so reruns cost no STT calls. It contains text
  of the user's audio; leave it out of anything shared.

---

## Key implementation details

- **Held-out rule.** The search recommends a non-default value only when the gain holds
  on held-out clips: each clip is scored with the grid point chosen on the other four
  fifths of the data, and the 95% bootstrap interval of that gain must exclude zero.
  Otherwise the verdict is to keep the defaults. More clips narrow the interval.
- **VAD scoring.** Decisions are compared with the labels on 10 ms frames, pooled over
  all clips, after shifting by the SDK's reported prediction delay. Models react some
  tens of milliseconds after that, which counts as error at segment edges. Precision,
  recall, accuracy, false positive rate, AUROC and AUPRC are reported next to the
  objective.
- **WER scoring.** Enhanced audio is delay-compensated to the input length, transcribed
  and scored against the transcript after text normalization. Unprocessed audio is
  always scored as a baseline. A clip with an empty transcript counts every transcribed
  word as an insertion.
- **Several Quail models.** The first model at its default values is the control that
  every other setting is compared against.
- **Scope of a result.** It holds for the audio, the labels and (for Quail) the STT it
  was measured with. Rerun after changing any of them or the model.

---

## Troubleshooting

- **"No clips with a 'speech' label"**: the model is a VAD but the data has transcripts
  only (or the reverse). Check the layout in step 3.
- **Verdict says to keep the defaults**: either no grid point beats them or the gain
  does not hold out. Add more representative recordings, or narrow the grid around the
  best point with `--grid`.
- **Verdict says not to enable enhancement**: unprocessed audio scored a lower WER than
  every setting tested with this STT. Check that the transcripts cover the speakers the
  model keeps before concluding: with Quail Voice Focus, a transcript that includes
  background speakers turns their words into deletions.
- **No labels at all**: use ai-coustics-voice-activity-detection to inspect raw
  probabilities, or label a sample first. This skill needs ground truth.
- **VAD Multi Speaker on the public sets**: they label the primary speaker only, so
  other speakers count as false positives. Use all-speaker labels.
- **`--pdf` wrote no file**: no Chrome, Chromium or Edge was found. Open `report.html`
  and print it to PDF.
- **Model file "not compatible with this SDK version"**: the `.aicmodel` was built for
  another SDK generation. Drop `--model-path` and let the script download a matching one.

---

## Reference links

- `references/walkthrough.md`: one full run on a public set, with real output.
- https://docs.ai-coustics.com/models/voice-activity-detection/vad
- https://docs.ai-coustics.com/reference/sdk/models
- https://huggingface.co/ai-coustics (public evaluation sets)
