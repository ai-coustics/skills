import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SKILL = Path(__file__).parent.parent / "skills/ai-coustics-parameter-tuning"

# tune.py imports the shared helper by name; aic_sdk and soundfile are stubbed in conftest.py.
sys.path.insert(0, str(SKILL / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"parameter_tuning_{name}", SKILL / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tune, fetch = _load("tune"), _load("fetch_dataset")
MANIFEST = {"models": {m: {"versions": {"v9": {}}} for m in (
    "vad-vf-2.0-s-16khz", "vad-vf-2.1-s-16khz", "vad-ms-2.1-xxs-16khz", "quail-vf-2.3-s-16khz", "quail-vf-2.3-l-16khz",
    "quail-ms-l-16khz", "tyto-1.0-l-16khz")}}


@pytest.fixture
def catalog(monkeypatch):
    am = sys.modules["_aic_models"]
    monkeypatch.setattr(am, "fetch_manifest", lambda timeout=10.0: MANIFEST)
    monkeypatch.setattr(am, "compatible_version", lambda: "v9")


def test_aliases_and_fallbacks_are_family_specs_and_exact_ids():
    am = sys.modules["_aic_models"]
    assert tune.ALIASES.keys() == tune.FALLBACK_MODELS.keys()
    for alias, spec in tune.ALIASES.items():
        parsed, fallback = am.parse_model_id(spec), am.parse_model_id(tune.FALLBACK_MODELS[alias])
        assert parsed.version is None and f"{parsed.family}-{parsed.variant}" == alias
        assert am._fits(fallback, parsed)


def test_resolve_spec_picks_the_newest_build_and_the_task_kind(catalog):
    assert tune.resolve_spec("vad-vf") == ("vad-vf-2.1-s-16khz", "vad")
    assert tune.resolve_spec("quail-vf-s-16khz") == ("quail-vf-2.3-s-16khz", "enhancement")
    assert tune.resolve_spec("Quail-MS") == ("quail-ms-l-16khz", "enhancement")
    for bad in ("tyto-l-16khz", "not a model", "vad-vf-9.9-s-16khz"):
        with pytest.raises(SystemExit):
            tune.resolve_spec(bad)


def test_standalone_recommendation_drops_parameters_when_unprocessed_audio_wins():
    rec = {"model": "quail-vf-2.3-l-16khz", "params": {"enhancement_level": 0.8}, "unprocessed_wins": True, "verdict": "v"}
    assert tune.standalone_recommendation(rec) == rec | {"model": None, "params": {}}
    kept = rec | {"unprocessed_wins": False}
    assert tune.standalone_recommendation(kept) == kept


def test_vad_metrics_from_confusion_counts():
    m = tune.metrics("vad", np.array([8, 2, 2, 88]))
    assert (m["precision"], m["recall"], m["f1"]) == pytest.approx((0.8, 0.8, 0.8))
    assert m["accuracy"] == pytest.approx(0.96)
    assert m["fpr"] == pytest.approx(2 / 90)
    recall_heavy = tune.metrics("vad", np.array([9, 9, 1, 81]))
    assert recall_heavy["f2"] > recall_heavy["f1"] > recall_heavy["f0.5"]


def test_wer_metrics_pool_errors_over_reference_words():
    m = tune.metrics("wer", np.array([[1, 1, 0, 10], [0, 0, 2, 10]]).sum(0))
    assert m["wer"] == pytest.approx(0.2)
    assert (m["sub"], m["del"], m["ins"]) == pytest.approx((0.05, 0.05, 0.1))


def test_curves_separable_scores_give_unit_area():
    y = np.arange(1000) < 400
    c = tune.curves(np.where(y, 0.9, 0.1), y)
    assert c["auroc"] == pytest.approx(1, abs=0.01)
    assert c["auprc"] == pytest.approx(1, abs=0.01)
    assert tune.curves(np.full(1000, 0.5), y)["auroc"] == pytest.approx(0.5, abs=0.01)


def _vad_stats(recalls, clips=40):
    """[configs, clips, 4] with 100 speech and 100 silence frames per clip and no false positives."""
    return np.array([[[r, 0, 100 - r, 100]] * clips for r in recalls])


def test_recommend_picks_a_gain_that_holds_out():
    best, ci, gain, significant = tune.recommend("vad", "f1", _vad_stats([70, 90]), default=0)
    assert (best, significant) == (1, True)
    assert ci[0] > 0 and ci[0] <= gain <= ci[1]


def test_recommend_keeps_the_default_on_ties_and_noise():
    assert tune.recommend("vad", "f1", _vad_stats([80, 80]), default=0)[::3] == (0, False)
    rng = np.random.default_rng(1)
    noisy = np.stack([np.stack([r, 0 * r, 100 - r, 100 + 0 * r], 1) for r in rng.integers(60, 100, (6, 12))])
    _, ci, _, significant = tune.recommend("vad", "f1", noisy, default=0)
    assert not significant and ci[0] <= 0


def test_recommend_minimizes_wer():
    stats = np.array([[[3, 0, 0, 10]] * 30, [[1, 0, 0, 10]] * 30])
    best, ci, gain, significant = tune.recommend("wer", "wer", stats, default=0)
    assert (best, significant) == (1, True)
    assert gain == pytest.approx(-0.2) and ci[1] < 0


def test_parse_grid_overrides_one_axis_and_keeps_the_default():
    defaults = {"sensitivity": 0.6, "speech_hold_duration": 0.1, "minimum_speech_duration": 0.0}
    grid = tune.parse_grid("vad", ["sensitivity=0.3:0.5:0.1", "speech_hold_duration=0,0.2"], defaults)
    assert grid["sensitivity"] == [0.3, 0.4, 0.5, 0.6]
    assert grid["speech_hold_duration"] == [0.0, 0.1, 0.2]
    assert grid["minimum_speech_duration"] == tune.GRID["vad"]["minimum_speech_duration"]
    for bad in ("voice_gain=1", "sensitivity=0.3:0.5"):
        with pytest.raises(SystemExit):
            tune.parse_grid("vad", [bad], defaults)


def test_segments_from_rttm_and_csv(tmp_path):
    (tmp_path / "a.rttm").write_text("SPEAKER a 1 0.50 1.25 <NA> <NA> spk <NA> <NA>\n")
    (tmp_path / "a.csv").write_text("start,end\n0.5,1.75\n2,3\n")
    assert tune.segments(tmp_path / "a.rttm") == [[0.5, 1.75]]
    assert tune.segments(tmp_path / "a.csv") == [[0.5, 1.75], [2.0, 3.0]]


def test_load_clips_reads_manifest_and_sidecars(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.wav").touch()
    (tmp_path / "a.txt").write_text("hello there\n")
    (tmp_path / "a.csv").write_text("0,1\n")
    assert [c["id"] for c in tune.load_clips(tmp_path, "transcript", None)] == ["a"]
    (tmp_path / "b.txt").write_text("")  # a silent clip stays in, so hallucinated words count as insertions
    assert [c["id"] for c in tune.load_clips(tmp_path, "transcript", None)] == ["a", "b"]
    (tmp_path / "b.txt").unlink()
    assert tune.load_clips(tmp_path, "speech", None)[0]["speech"] == [[0.0, 1.0]]
    rows = [{"audio": "a.wav", "speech": [[0, 1]]}, {"audio": "b.wav", "transcript": "hi"}]
    (tmp_path / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
    clips = tune.load_clips(tmp_path, "speech", None)
    assert [(c["id"], c["audio"]) for c in clips] == [("a", str(tmp_path / "a.wav"))]
    with pytest.raises(SystemExit):
        tune.load_clips(tmp_path / "manifest.jsonl", "speech", 0)


def test_cmd_stt_quotes_the_wav_path_and_tolerates_braces():
    assert tune.transcribe("cmd:echo '{\"a\": 1}' {wav}", b"", "en").startswith('{"a": 1} /')
    with pytest.raises(SystemExit):
        tune.transcribe("nope:x", b"", "en")


def test_fetch_turns_frame_mask_into_segments():
    mask = np.array([0, 1, 1, 0, 0, 1], bool)
    assert fetch.speech_segments(mask, 100.0) == [[0.01, 0.03], [0.05, 0.06]]


def test_fetch_registry_pins_revision_and_checksum():
    for info in fetch.REGISTRY.values():
        assert len(info["revision"]) == 40 and len(info["sha256"]) == 64
        assert info["repo"].startswith("ai-coustics/")


def test_report_template_has_one_results_token():
    template = (SKILL / "assets/report_template.html").read_text()
    assert template.count('"__RESULTS_JSON__"') == 1
    assert "http://" not in template and "https://" not in template
    assert "tip.innerHTML" not in template  # tooltips decode escaped attribute text, so they must be set as text


def test_results_do_not_record_the_stt_command_line():
    assert tune.stt_label("cmd:curl -H 'Authorization: Bearer abc' -T {wav} https://stt.example") == "cmd"
    assert tune.stt_label("whisper:small") == "whisper:small"


LEVELS = [(0, {"enhancement_level": 0.7}), (0, {"enhancement_level": 0.8})]


def _conclude(scores, best, significant, raw, configs=LEVELS, names=("quail",)):
    return tune.conclude("wer", names, configs, scores, 1, best, significant, -0.02, [-0.04, 0.01], 34, raw)


def test_verdict_does_not_claim_unprocessed_audio_beats_a_better_setting():
    verdict, raw_wins = _conclude([0.1749, 0.1964], best=0, significant=False, raw=0.1875)
    assert not raw_wins and verdict.startswith("Keep the defaults on quail")
    assert "Unprocessed audio scores 18.8%, also lower than the default." in verdict
    assert "more representative recordings" in verdict


@pytest.mark.parametrize("best,significant", [(0, True), (0, False), (1, False)])
def test_verdict_unprocessed_audio_beats_every_setting(best, significant):
    scores = [0.18, 0.19] if best == 0 else [0.2, 0.19]
    verdict, raw_wins = _conclude(scores, best, significant, raw=0.17)
    assert raw_wins and verdict.startswith("Do not enable enhancement")
    assert f"best setting tested ({scores[best]:.1%}" in verdict


def test_verdict_recommends_only_a_significant_change():
    assert _conclude([0.15, 0.2], 0, True, raw=0.25)[0].startswith("Use enhancement_level 0.7 on quail: WER 20.0% to 15.0%")
    inconclusive, _ = _conclude([0.15, 0.2], 0, False, raw=0.25)
    assert "Unprocessed" not in inconclusive and "more representative recordings" in inconclusive
    assert "no grid point beats them" in _conclude([0.25, 0.2], 1, False, raw=0.25)[0]
    other = [(1, {"enhancement_level": 0.8}), LEVELS[1]]  # same level on another model is still a change
    assert "Use enhancement_level 0.8 on small" in _conclude([0.15, 0.2], 0, True, 0.25, other, ("large", "small"))[0]
