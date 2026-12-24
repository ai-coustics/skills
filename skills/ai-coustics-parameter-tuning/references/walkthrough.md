# Walkthrough: tune VAD Voice Focus on a public set

One full run by hand, with the output it printed. `S` is the skill's `scripts/`
directory, for example `S=skills/ai-coustics-parameter-tuning/scripts` in a checkout of
this repository. You need `uv` and an SDK license key in the environment.

1. List the public sets and download one. Each clip comes with a transcript and human
   speech segments for the primary speaker.

   ```console
   $ uv run $S/fetch_dataset.py
   aic_test_calls_en: real far-end call recordings, English, 16 kHz (CC BY-NC 4.0)
   aic_drive_thru_intercom_en: drive-thru intercom orders, English, 48 kHz (CC BY-NC 4.0)
   $ uv run $S/fetch_dataset.py aic_drive_thru_intercom_en data/drive_thru
   34 clips, 14.5 min labeled audio, data/drive_thru
   ```

2. Run the search. The 192 grid points over 34 clips take about two minutes on a laptop;
   the model downloads to `~/.cache/aic-models` on first use. The model ID and the
   numbers below are from one run and change with the model build.

   ```console
   $ uv run $S/tune.py data/drive_thru --model vad-vf --out out/vad_vf_drive_thru --html --pdf
   models: vad-vf-2.1-s-16khz (SDK 0.27.0)
   vad: 34 clips x 192 configurations
   Use sensitivity 0.5, speech_hold_duration 0 on vad-vf-2.1-s-16khz: F1 88.2% to 89.5% on 34 clips (held-out change +1.3 points, 95% CI +0.7 to +2.1).

   # vad-vf-2.1-s-16khz-398hl32w-v12
   ctx = vad.get_context()
   ctx.set_parameter(aic.VadParameter.Sensitivity, 0.5)
   ctx.set_parameter(aic.VadParameter.SpeechHoldDuration, 0)
   ctx.set_parameter(aic.VadParameter.MinimumSpeechDuration, 0)

   Wrote recommendation.json, report.html, report.pdf, results.json to out/vad_vf_drive_thru/
   ```

   Because the speech hold changes, the script also prints a note on the speech hold
   trade-off between the verdict and the snippet (left out above).

3. Open `out/vad_vf_drive_thru/report.html`. It shows the verdict, a heatmap of the
   grid, the precision-recall curve, every grid point in a sortable table and the
   per-clip scores. `recommendation.json` carries the same verdict for scripts.

With your own data, replace step 1 with a `manifest.jsonl` or a folder of audio with
sidecar labels, as `SKILL.md` describes. For Quail, pass a Quail model and the STT you
run in production:

```bash
uv run --with faster-whisper $S/tune.py DATA --model quail-vf --stt whisper:small --out out/quail_vf --html
```

## Limits

- The two public sets label the primary speaker only, so they fit VAD Voice Focus. VAD
  Multi Speaker needs your own all-speaker labels.
- The public sets are small (34 and 110 clips) and licensed CC BY-NC 4.0 for
  evaluation. Tune on your own traffic before changing production settings.
- A Quail result holds for the STT it was measured with.
