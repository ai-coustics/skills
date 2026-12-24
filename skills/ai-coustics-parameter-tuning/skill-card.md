# Skill card: ai-coustics-parameter-tuning

**Description:** Grid-search the public AIC SDK parameters (VAD `sensitivity`, `speech_hold_duration` and `minimum_speech_duration`; Quail `enhancement_level`) on labeled audio with the newest models the installed SDK can load, and recommend values only when the gain over the defaults holds on held-out clips.

**Owner:** ai-coustics · **License:** MIT (skill) · the AIC SDK and model artifacts are governed by the [ai-coustics terms](https://ai-coustics.com/terms). The public evaluation sets that `fetch_dataset.py` downloads are licensed CC BY-NC 4.0.

## Use case
Developers deploying ai-coustics VAD or Quail models who want parameter values chosen on their own traffic, with evidence that the change is better than the defaults.

## Requirements / dependencies
- **Requires credential:** yes, an AIC SDK license key via `AIC_SDK_LICENSE_KEY`, `AIC_LICENSE_KEY` or `AIC_SDK_LICENSE`. Self-service keys at https://developers.ai-coustics.com. The optional `deepgram:` STT backend also needs `DEEPGRAM_API_KEY`.
- **Network:** reads the model catalog and downloads the model artifact on first run to `~/.cache/aic-models`. Offline use is possible with `--model-path`. `fetch_dataset.py` downloads from Hugging Face. `whisper:` downloads a Whisper model on first use.
- **Runtime:** `uv`, Python ≥ 3.11, `aic-sdk>=3.4.0`, CPU only. `--pdf` needs Chrome, Chromium or Edge.

Do not paste the license key into prompts, logs or output. Use least-privilege keys and rotate as appropriate.

## Skill output
- **Types:** verdict and code snippet (stdout); with `--out`, `recommendation.json`, `results.json` and optional `report.html` and `report.pdf`.
- **Side effects:** none unless `--out` is passed; the model cache directory is created on first run. With `--out`, Quail runs keep STT transcripts in `stt_cache/`. Input audio is never modified.

## Known risks and mitigations
- **Data handling:** SDK processing and the default `whisper:` STT run locally. `deepgram:<model>` uploads each clip to Deepgram, and `cmd:<command>` sends audio wherever that command sends it. The skill states this where the option is described.
- **Overfitting to a small set:** a grid optimum on few clips can be noise. The skill recommends a change only when the held-out gain's 95% interval excludes zero, and says to keep the defaults otherwise.
- **Labels decide the answer:** speech segments and transcripts of the primary speaker suit the Voice Focus models, those of every speaker suit the Multi Speaker models. The skill states which labels each model needs.
- **Public sets are a starting point:** they are small and licensed for evaluation. The skill tells the user to confirm values on their own recordings.
- **Transcripts on disk:** `stt_cache/` holds text of the user's audio. The skill says to keep it out of anything shared.

## References
- https://docs.ai-coustics.com/models/voice-activity-detection/vad
- https://docs.ai-coustics.com/reference/sdk/models
- https://huggingface.co/ai-coustics
