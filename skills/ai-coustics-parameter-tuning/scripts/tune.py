# /// script
# requires-python = ">=3.11"
# dependencies = ["aic-sdk>=3.4.0", "certifi", "numpy", "soundfile", "jiwer>=3", "whisper-normalizer", "scipy"]
# ///
"""Grid-search the public ai-coustics SDK parameters on labeled audio and recommend values.

VAD models are scored frame-wise (10 ms) against speech segments; Quail models by the word error rate
of an STT run on the enhanced audio. Models resolve at run time to the newest build the installed SDK
can load; parameter defaults, block sizes and delays are read from the model. See ../SKILL.md for data formats.
"""
import argparse, concurrent.futures as cf, datetime, hashlib, io, itertools, json, os, shlex, shutil, subprocess, sys, tempfile, threading
import urllib.parse, urllib.request
from pathlib import Path

import aic_sdk as aic
import numpy as np
import soundfile as sf

from _aic_models import (ModelResolutionError, compatible_version, download_model, fetch_manifest, format_catalog,
                         parse_model_id, resolve_license, resolve_or_fallback)

KEY = ""  # set in main() from --license-key or the environment
# aic-sdk 4 renamed Processor, ProcessorConfig and ProcessorParameter; take whichever the installed SDK has.
V4 = hasattr(aic, "Enhancer")
Enhancer, AudioConfig = (aic.Enhancer, aic.AudioConfig) if V4 else (aic.Processor, aic.ProcessorConfig)
EnhancerParameter = aic.EnhancerParameter if V4 else aic.ProcessorParameter
# Aliases map to family specs (no version); each resolves to the newest build the installed SDK can load.
ALIASES = {"vad-vf": "vad-vf-16khz", "vad-ms": "vad-ms-16khz", "quail-vf": "quail-vf-l-16khz", "quail-ms": "quail-ms-l-16khz"}
# Last ids known to work, used only when the model manifest cannot be read.
FALLBACK_MODELS = {"vad-vf": "vad-vf-2.1-s-16khz", "vad-ms": "vad-ms-2.1-xxs-16khz",
                   "quail-vf": "quail-vf-2.3-l-16khz", "quail-ms": "quail-ms-l-16khz"}
SDK_NAME = {"sensitivity": "Sensitivity", "speech_hold_duration": "SpeechHoldDuration",
            "minimum_speech_duration": "MinimumSpeechDuration", "enhancement_level": "EnhancementLevel"}
GRID = {"vad": {"sensitivity": [.2, .3, .4, .5, .6, .7, .8, .9], "speech_hold_duration": [0, .05, .1, .2, .3, .5],
                "minimum_speech_duration": [0, .03, .06, .12]},
        "wer": {"enhancement_level": [.4, .5, .6, .7, .8, .9, 1]}}
OBJECTIVES = {"vad": ["f1", "f0.5", "f2", "accuracy"], "wer": ["wer"]}
CHROMES = ["google-chrome", "chromium", "chromium-browser", "microsoft-edge", "chrome",
           "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium",
           "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]
HOLD_NOTE = ("Speech hold trade-off: a shorter hold can split speech into fragments and signal end of speech too early; a longer hold adds "
             "end-of-turn latency. The frame-wise score does not measure either, so check turn-taking in your application. "
             "https://docs.ai-coustics.com/models/voice-activity-detection/vad#speech-hold-duration")
_cache, _lock = {}, threading.Lock()


def cached(key, make):
    with _lock:
        if key not in _cache:
            _cache[key] = make()
        return _cache[key]


def segments(path):
    """Speech segments in seconds from RTTM (start, duration in fields 4 and 5) or CSV rows of start,end."""
    rows = [line.replace(",", " ").split() for line in path.read_text().splitlines()]
    if path.suffix == ".rttm":
        return [[float(r[3]), float(r[3]) + float(r[4])] for r in rows if r and r[0] == "SPEAKER"]
    return [[float(r[0]), float(r[1])] for r in rows if len(r) > 1 and r[0][0].isdigit()]


def load_clips(data, need, limit):
    root = Path(data)
    manifest = root / "manifest.jsonl" if root.is_dir() else root
    if manifest.is_file():
        clips = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        for c in clips:
            c["audio"] = str(manifest.parent / c["audio"])
    else:  # sidecars: clip.wav with clip.txt (transcript) and clip.rttm or clip.csv (speech segments)
        clips = []
        for p in sorted(q for q in root.rglob("*") if q.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}):
            c = {"audio": str(p)}
            if p.with_suffix(".txt").is_file():
                c["transcript"] = p.with_suffix(".txt").read_text().strip()
            if seg := next((s for s in (p.with_suffix(".rttm"), p.with_suffix(".csv")) if s.is_file()), None):
                c["speech"] = segments(seg)
            clips.append(c)
    labeled = [c | {"id": c.get("id") or Path(c["audio"]).stem} for c in clips if c.get(need) is not None][:limit]
    if not labeled:
        sys.exit(f"No clips with a '{need}' label under {data} ({len(clips)} audio files found).")
    return labeled


def read_audio(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(1), sr


def resolve_spec(spec):
    """Alias, family spec or exact ID to (artifact ID, 'vad' or 'enhancement')."""
    spec = ALIASES.get(spec.strip().lower(), spec.strip())
    parsed = parse_model_id(spec)
    if parsed is None or parsed.kind not in ("vad", "enhancement"):
        sys.exit(f"'{spec}' is not a VAD or enhancement model. Run with --list-models to see what the installed SDK can load.")
    try:
        return resolve_or_fallback(spec, FALLBACK_MODELS.get(f"{parsed.family}-{parsed.variant}", spec), kind=parsed.kind), parsed.kind
    except ModelResolutionError as e:
        sys.exit(f"{e}\nRun with --list-models to see what the installed SDK can load.")


def load_models(specs, paths):
    """Returns names (artifact IDs or file stems) and loaded models; fills the cache that the worker threads read."""
    names = []
    for path in paths:
        if not Path(path).is_file():
            sys.exit(f"Model file not found: {path}")
        names.append(Path(path).stem)
        try:
            _cache[names[-1]] = aic.Model.from_file(path)
        except Exception as e:  # the SDK's reason, e.g. a file built for another SDK version
            sys.exit(f"Could not load {path}: {e}")
    for spec in specs:
        names.append(resolve_spec(spec)[0])
        _cache[names[-1]] = aic.Model.from_file(download_model(names[-1]))
    return names, [_cache[n] for n in names]


def load_model(name):
    return _cache[name]


def list_models():
    manifest = fetch_manifest()
    if manifest is None:
        sys.exit("Could not read the model manifest. Check network access to artifacts.ai-coustics.io.")
    version = compatible_version()
    for kind in ("vad", "enhancement"):
        print(format_catalog(manifest, version, kind=kind))
    print(f"\nSDK {aic.get_sdk_version()} loads artifact {version}. Aliases: "
          + ", ".join(f"{a} = {s}" for a, s in ALIASES.items()) + ".")


def metrics(task, s):
    """Pooled metrics from sufficient statistics on the last axis: (tp, fp, fn, tn) or (sub, del, ins, ref words)."""
    a, b, c, d = (s[..., i].astype(float) for i in range(4))
    if task == "wer":
        n = np.maximum(d, 1)
        return {"wer": (a + b + c) / n, "sub": a / n, "del": b / n, "ins": c / n}
    p, r = a / np.maximum(a + b, 1), a / np.maximum(a + c, 1)
    f = lambda beta: (1 + beta**2) * p * r / np.maximum(beta**2 * p + r, 1e-12)
    return {"f1": f(1), "precision": p, "recall": r, "accuracy": (a + d) / np.maximum(a + b + c + d, 1),
            "fpr": b / np.maximum(b + d, 1), "f0.5": f(.5), "f2": f(2)}


def vad_clip(job):
    """Run every grid point over one clip. Returns stats [configs, 4], raw probabilities and labels per 10 ms frame."""
    spec, clip, configs = job
    model, (x, sr) = load_model(spec), read_audio(clip["audio"])
    cfg = AudioConfig.optimal(model, sample_rate=sr)
    t = (np.arange(int(len(x) / sr * 100)) + .5) / 100
    y = np.zeros(len(t), bool)
    for start, end in clip["speech"]:
        y |= (t >= start) & (t < end)
    stats, prob = [], None
    for params in configs:
        vad = aic.Vad(model, KEY, cfg)
        ctx = vad.get_context()
        for name, value in params.items():
            ctx.set_parameter(getattr(aic.VadParameter, SDK_NAME[name]), value)
        delay, block = ctx.get_prediction_delay(), cfg.block_size
        padded = np.concatenate([x, np.zeros(delay + 2 * block, np.float32)])  # zeros flush the delayed predictions
        out = []
        for o in range(0, len(padded) - block + 1, block):
            vad.process(padded[o:o + block])
            out.append((ctx.is_speech_detected(), ctx.raw_vad_probability()))
        # The decision published after block i describes input samples [i*block - delay, (i+1)*block - delay).
        out = np.array(out)[((t * sr + delay) // block).astype(int)]
        d = out[:, 0] > 0
        stats.append([(d & y).sum(), (d & ~y).sum(), (~d & y).sum(), (~d & ~y).sum()])
        prob = out[:, 1].astype(np.float32) if prob is None else prob
    return np.array(stats), prob, y


def curves(prob, y):
    pos, neg = (np.histogram(prob[m], 200, (0, 1))[0][::-1].cumsum() for m in (y, ~y))
    tpr, fpr, prec = pos / max(pos[-1], 1), neg / max(neg[-1], 1), pos / np.maximum(pos + neg, 1)
    step = lambda v: np.diff(v, prepend=0)
    pts = lambda u, v: [[round(float(i), 4), round(float(j), 4)] for i, j in zip(u[::2], v[::2])]
    return {"auroc": float((step(fpr) * (tpr - step(tpr) / 2)).sum()), "auprc": float((step(tpr) * prec).sum()),
            "roc": pts(fpr, tpr), "pr": pts(tpr, prec)}


def enhance(model, x, sr, level):
    cfg = AudioConfig.optimal(model, sample_rate=sr)
    proc = Enhancer(model, KEY)
    proc.initialize(cfg)
    ctx = proc.get_context()
    ctx.set_parameter(EnhancerParameter.EnhancementLevel, level)
    delay, block = ctx.get_audio_delay(), cfg.block_size
    padded = np.concatenate([x, np.zeros(-(len(x) + delay) % block + delay, np.float32)])
    out = np.concatenate([proc.process(padded[o:o + block]) for o in range(0, len(padded), block)])
    return out[delay:delay + len(x)]


def transcribe(stt, wav, language):
    """stt is whisper:<size> (local faster-whisper), deepgram:<model> or cmd:<shell command with {wav}> printing the text."""
    kind, _, name = stt.partition(":")
    if kind == "whisper":
        from faster_whisper import WhisperModel
        from scipy.signal import resample_poly
        model = cached(stt, lambda: WhisperModel(name or "small", compute_type="int8"))
        with cached("whisper-lock", threading.Lock):
            x, sr = sf.read(io.BytesIO(wav), dtype="float32")
            x = x if sr == 16000 else resample_poly(x, 16000, sr).astype(np.float32)
            return " ".join(s.text for s in model.transcribe(x, language=language, beam_size=1)[0])
    if kind == "deepgram":
        url = "https://api.deepgram.com/v1/listen?" + urllib.parse.urlencode({"model": name or "nova-3", "language": language})
        head = {"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}", "Content-Type": "audio/wav"}
        with urllib.request.urlopen(urllib.request.Request(url, wav, head), timeout=300) as r:
            return json.load(r)["results"]["channels"][0]["alternatives"][0]["transcript"]
    if kind == "cmd":
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(wav), f.flush()
            return subprocess.run(name.replace("{wav}", shlex.quote(f.name)), shell=True, check=True, capture_output=True, text=True).stdout
    sys.exit(f"Unknown --stt backend '{stt}'. Use whisper:<size>, deepgram:<model> or cmd:<command with {{wav}}>.")


def wer_job(clip, spec, level, a, cache):
    """Word errors (sub, del, ins, ref words) for one clip, unprocessed when spec is None."""
    import jiwer
    from whisper_normalizer.basic import BasicTextNormalizer
    from whisper_normalizer.english import EnglishTextNormalizer
    norm = cached("norm", EnglishTextNormalizer if a.language.startswith("en") else BasicTextNormalizer)
    x, sr = read_audio(clip["audio"])
    buf = io.BytesIO()
    sf.write(buf, x if spec is None else enhance(load_model(spec), x, sr, level), sr, format="WAV", subtype="PCM_16")
    hit = cache / (hashlib.sha1(buf.getvalue() + f"{a.stt}|{a.language}".encode()).hexdigest() + ".txt")
    if not hit.is_file():
        hit.write_text(transcribe(a.stt, buf.getvalue(), a.language))
    ref, hyp = norm(clip["transcript"]), norm(hit.read_text())
    if not ref:  # nothing should be transcribed: every output word is an insertion
        return [0, 0, len(hyp.split()), 0]
    w = jiwer.process_words(ref, hyp)
    return [w.substitutions, w.deletions, w.insertions, w.hits + w.substitutions + w.deletions]


def stt_label(stt):
    """What results.json and the report record: a cmd: command line may carry credentials, so only its kind is kept."""
    return "cmd" if stt.startswith("cmd:") else stt


def recommend(task, objective, stats, default, seed=0):
    """Grid optimum plus the held-out gain of the search over the default: each clip is scored with the grid point
    chosen on the other folds, so the gain and its 95% clip-bootstrap interval are free of selection bias."""
    sign = -1 if task == "wer" else 1
    score = lambda s: sign * metrics(task, s)[objective]

    def argbest(s):
        return default if s[default] >= s.max() else int(np.argmax(s))

    best, n, rng = argbest(score(stats.sum(1))), stats.shape[1], np.random.default_rng(seed)
    fold, held = rng.permutation(n) % min(5, n), stats[default].copy()
    for k in range(fold.max() + 1 if n > 1 else 0):
        held[fold == k] = stats[argbest(score(stats[:, fold != k].sum(1)))][fold == k]
    draws = rng.integers(0, n, (2000, n))
    lo, hi = np.percentile(score(held[draws].sum(1)) - score(stats[default][draws].sum(1)), [2.5, 97.5])
    gain = float(score(held.sum(0)) - score(stats[default].sum(0)))
    return best, sorted([sign * float(lo), sign * float(hi)]), sign * gain, bool(best != default and lo > 0)


def parse_grid(task, specs, defaults):
    grid = {k: list(v) for k, v in GRID[task].items()}
    for spec in specs:
        name, _, values = spec.partition("=")
        if name not in grid:
            sys.exit(f"Unknown parameter '{name}' for this model. Tunable: {', '.join(grid)}.")
        if ":" in values:
            if len(parts := values.split(":")) != 3:
                sys.exit(f"Write a range as {name}=start:stop:step.")
            lo, hi, step = map(float, parts)
            grid[name] = list(np.arange(lo, hi + step / 2, step))
        else:
            grid[name] = [float(v) for v in values.split(",")]
    return {k: sorted({round(float(v), 4) for v in [*grid[k], defaults[k]]}) for k in grid}


def conclude(objective, names, configs, scores, default, best, significant, cv, ci, clips, raw=None):
    """Verdict text, and whether unprocessed audio (WER raw, None for VAD) beats every setting tested."""
    fmt, name, on = "{:.1%}".format, objective.upper(), f"on {clips} clips"
    (mi, params), (di, base) = configs[best], configs[default]
    if raw is not None and raw < scores[best]:
        return (f"Do not enable enhancement on this evidence: unprocessed audio scores {name} {fmt(raw)} with this STT, lower than "
                f"the best setting tested ({fmt(scores[best])} {on})."), True
    if best == default:
        return f"Keep the defaults on {names[di]}: no grid point beats them ({name} {fmt(scores[default])} {on}).", False
    tail = (f"{name} {fmt(scores[default])} to {fmt(scores[best])} {on} "
            f"(held-out change {100 * cv:+.1f} points, 95% CI {100 * ci[0]:+.1f} to {100 * ci[1]:+.1f})")
    if significant:
        changed = ", ".join(f"{k} {v:g}" for k, v in params.items() if v != base[k] or mi != di)
        return f"Use {changed} on {names[mi]}: {tail}.", False
    point = ", ".join(f"{k} {v:g}" for k, v in params.items()) + ("" if mi == di else f" on {names[mi]}")
    also = f" Unprocessed audio scores {fmt(raw)}, also lower than the default." if raw is not None and raw < scores[default] else ""
    return (f"Keep the defaults on {names[di]}: the best grid point ({point}) moves {tail}, which this dataset cannot separate "
            f"from the default.{also} Add more representative recordings and rerun to settle it."), False


def standalone_recommendation(rec):
    """recommendation.json: when unprocessed audio wins, carry no model or parameters that a script could apply."""
    return rec | {"model": None, "params": {}} if rec["unprocessed_wins"] else rec


def write_report(res, out, pdf):
    template = (Path(__file__).parent.parent / "assets/report_template.html").read_text()
    html = out / "report.html"
    html.write_text(template.replace('"__RESULTS_JSON__"', json.dumps(res).replace("</", "<\\/")))
    if pdf:
        chrome = next((c for c in CHROMES if shutil.which(c) or Path(c).is_file()), None)
        if not chrome:
            return print("No Chrome, Chromium or Edge found for --pdf: open report.html and print it to PDF.", file=sys.stderr)
        with tempfile.TemporaryDirectory() as profile:
            run = subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                                  f"--print-to-pdf={out / 'report.pdf'}", html.resolve().as_uri()], capture_output=True, text=True)
        if run.returncode:
            print(f"PDF export failed:\n{run.stderr}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", nargs="?", help="folder with manifest.jsonl, a manifest file, or a folder of audio with sidecar labels")
    ap.add_argument("--model", action="append", default=[],
                    help=f"alias ({', '.join(ALIASES)}), family spec or exact model ID; repeat to compare Quail variants")
    ap.add_argument("--model-path", action="append", default=[], help="local .aicmodel file, for offline use; repeatable")
    ap.add_argument("--list-models", action="store_true", help="print the VAD and enhancement models the installed SDK can load, then exit")
    ap.add_argument("--license-key", help="override AIC_SDK_LICENSE_KEY / AIC_LICENSE_KEY / AIC_SDK_LICENSE")
    ap.add_argument("--grid", action="append", default=[], help="override one axis, e.g. sensitivity=0.3:0.9:0.05; repeatable")
    ap.add_argument("--objective", help="vad: f1 (default), f0.5, f2, accuracy; quail: wer")
    ap.add_argument("--stt", default="whisper:small", help="quail only: whisper:<size>, deepgram:<model> or cmd:<command with {wav}>")
    ap.add_argument("--language", default="en")
    ap.add_argument("--out", help="directory for recommendation.json, results.json and the STT cache; nothing is written without it")
    ap.add_argument("--html", action="store_true", help="also write report.html to --out")
    ap.add_argument("--pdf", action="store_true", help="also write report.pdf to --out (needs Chrome, Chromium or Edge)")
    ap.add_argument("--limit", type=int, help="use only the first N labeled clips")
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count(), 16), help="threads; more than 16 ran slower on an 80-core host")
    a = ap.parse_args()
    if a.list_models:
        return list_models()
    if not a.data or not (a.model or a.model_path):
        ap.error("DATA and --model (or --model-path) are required (or use --list-models)")
    if (a.html or a.pdf) and not a.out:
        ap.error("--html and --pdf need --out DIR")
    global KEY
    KEY = resolve_license(a.license_key)
    a.model, models = load_models(a.model, a.model_path)
    print(f"models: {', '.join(a.model)} (SDK {aic.get_sdk_version()})", file=sys.stderr)
    kinds = {"vad" if "vad" in m.get_id() else "wer" for m in models}
    if len(kinds) > 1 or (kinds == {"vad"} and len(models) > 1):
        sys.exit("Pass one VAD model, or one or more Quail models.")
    task = kinds.pop()
    objective = a.objective or OBJECTIVES[task][0]
    if objective not in OBJECTIVES[task]:
        sys.exit(f"--objective for this model must be one of {OBJECTIVES[task]}.")
    clips = load_clips(a.data, "speech" if task == "vad" else "transcript", a.limit)
    out = Path(a.out) if a.out else None
    scratch = None if out else tempfile.TemporaryDirectory()  # without --out the STT cache lasts for this run only
    stt_cache = out / "stt_cache" if out else Path(scratch.name)
    if out:
        (stt_cache if task == "wer" else out).mkdir(parents=True, exist_ok=True)

    defaults = []
    for m in models:
        ctx = (aic.Vad(m, KEY, AudioConfig.optimal(m)) if task == "vad" else Enhancer(m, KEY)).get_context()
        enum = aic.VadParameter if task == "vad" else EnhancerParameter
        defaults.append({k: round(ctx.get_parameter(getattr(enum, SDK_NAME[k])), 4) for k in GRID[task]})
    grids = [parse_grid(task, a.grid, d) for d in defaults]
    configs = [(i, dict(zip(g, v))) for i, g in enumerate(grids) for v in itertools.product(*g.values())]
    default = next(j for j, (i, p) in enumerate(configs) if i == 0 and p == defaults[0])
    print(f"{task}: {len(clips)} clips x {len(configs)} configurations", file=sys.stderr)

    extra = [{} for _ in models]
    if task == "vad":
        with cf.ThreadPoolExecutor(a.jobs) as pool:  # the SDK releases the GIL while processing
            runs = list(pool.map(vad_clip, [(a.model[0], c, [p for _, p in configs]) for c in clips]))
        stats = np.stack([r[0] for r in runs], 1)
        extra[0]["curves"] = curves(np.concatenate([r[1] for r in runs]), np.concatenate([r[2] for r in runs]))
    else:
        jobs = [(c, None, None) for c in clips] + [(c, a.model[i], p["enhancement_level"]) for i, p in configs for c in clips]
        with cf.ThreadPoolExecutor(a.jobs) as pool:
            done = np.array(list(pool.map(lambda j: wer_job(*j, a, stt_cache), jobs))).reshape(-1, len(clips), 4)
        base, stats = done[0], done[1:]
        for e in extra:
            e["baseline"] = {k: float(v) for k, v in metrics(task, base.sum(0)).items()}

    minutes = [sf.info(c["audio"]).duration / 60 for c in clips]
    total = metrics(task, stats.sum(1))
    shown = [objective] + [k for k in (["precision", "recall", "f1", "accuracy", "fpr"] if task == "vad" else ["sub", "del", "ins"])
                           if k != objective]
    row = lambda j: {k: float(total[k][j]) for k in shown}
    best, ci, cv, significant = recommend(task, objective, stats, default)
    pick = best if significant else default
    mi, params = configs[pick]
    delta = row(best)[objective] - row(default)[objective]
    raw = extra[0]["baseline"] if task == "wer" else None
    verdict, raw_wins = conclude(objective, a.model, configs, total[objective], default, best, significant, cv, ci, len(clips),
                                 raw and raw["wer"])
    note = HOLD_NOTE if params.get("speech_hold_duration") != defaults[0].get("speech_hold_duration") else None
    enum = "VadParameter" if task == "vad" else "EnhancerParameter" if V4 else "ProcessorParameter"
    snippet = "\n".join([f"# {models[mi].get_id()}", f"ctx = {'vad' if task == 'vad' else 'enhancer' if V4 else 'processor'}.get_context()"]
                        + [f"ctx.set_parameter(aic.{enum}.{SDK_NAME[k]}, {v:g})" for k, v in params.items()])
    if raw_wins:
        snippet, significant = "# Unprocessed audio scored a lower WER than every setting tested: no parameters to apply.", False
    clip_score = lambda s: metrics(task, s)[objective]
    default_clips, picked_clips = clip_score(stats[default]), clip_score(base if raw_wins else stats[pick])
    res = {
        "task": task, "created": datetime.datetime.now().isoformat(timespec="seconds"), "sdk_version": aic.get_sdk_version(),
        "dataset": {"name": Path(a.data).resolve().name, "clips": len(clips), "minutes": round(sum(minutes), 1)},
        "objective": {"metric": objective, "direction": "min" if task == "wer" else "max"},
        "params": list(GRID[task]), "metrics": shown, "stt": stt_label(a.stt) if task == "wer" else None,
        "models": [{"id": a.model[i], "loaded_id": m.get_id(), "default": defaults[i], **extra[i],
                    "rows": [{"params": p, "metrics": row(j), "is_default": p == defaults[i]}
                             for j, (k, p) in enumerate(configs) if k == i]} for i, m in enumerate(models)],
        "recommendation": {"model": a.model[mi], "params": params, "metrics": raw if raw_wins else row(pick), "default_metrics": row(default),
                           "best_model": a.model[configs[best][0]], "best_params": configs[best][1], "best_metrics": row(best),
                           "delta": delta, "ci": ci, "cv_delta": cv, "significant": significant, "unprocessed_wins": raw_wins,
                           "verdict": verdict, "note": note, "snippet": snippet},
        "clips": [{"id": c["id"], "minutes": round(minutes[n], 2), "default": float(default_clips[n]),
                   "recommended": float(picked_clips[n])}
                  for n, c in enumerate(clips)],
    }
    print("\n\n".join(filter(None, [verdict, note, snippet])))
    if not out:
        return print("\nNo files written: pass --out DIR to keep the results and get a report.", file=sys.stderr)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "recommendation.json").write_text(json.dumps(standalone_recommendation(res["recommendation"]), indent=1))
    if a.html or a.pdf:
        write_report(res, out, a.pdf)
    print(f"\nWrote {', '.join(sorted(p.name for p in out.iterdir() if p.is_file()))} to {out}/")


if __name__ == "__main__":
    main()
