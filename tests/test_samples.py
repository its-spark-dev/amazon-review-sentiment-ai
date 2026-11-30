"""Precomputed sample outcomes (samples.py) and the cached file hash they are keyed by."""

import json
from unittest import mock

import numpy as np
import pytest

import inference
from inference import RELEASE_MANIFEST, REPORT_MODEL_RELEASE, _release_entries, file_sha256, load_model
from prefetch import evaluate
import samples
from samples import SAMPLE_OUTCOMES, SAMPLE_REVIEWS, build, load_table, lookup
import synthetic

POSITIVE = SAMPLE_REVIEWS["Positive"]


@pytest.fixture
def model_file(tmp_path):
    return synthetic.save_model(tmp_path / "m.joblib")


@pytest.fixture
def table_file(tmp_path, model_file):
    path = tmp_path / "sample_outcomes.json"
    path.write_text(json.dumps(build([model_file], load_model)), encoding="utf-8")
    return path


def test_build_covers_every_sample_on_every_model(model_file):
    entry = build([model_file], load_model)["models"][file_sha256(model_file)]
    assert entry["name"] == "m.joblib"
    assert entry["outcomes"] == {t: evaluate(load_model(model_file), t) for t in SAMPLE_REVIEWS.values()}


def test_lookup_finds_a_sample_on_the_model_it_was_built_from(table_file, model_file):
    outcome = lookup(load_table(table_file), model_file, POSITIVE)
    assert outcome == evaluate(load_model(model_file), POSITIVE)


def test_lookup_ignores_typed_text_without_hashing(table_file, model_file):
    table = load_table(table_file)
    with mock.patch("samples.file_sha256") as digest:
        assert lookup(table, model_file, "something the user typed") is None
    digest.assert_not_called()


def test_lookup_misses_a_replaced_model(table_file, model_file):
    table = load_table(table_file)
    synthetic.save_model(model_file.with_name("other.joblib"), flipped=True).replace(model_file)
    assert lookup(table, model_file, POSITIVE) is None


def test_lookup_misses_a_missing_model(table_file, tmp_path):
    assert lookup(load_table(table_file), tmp_path / "gone.joblib", POSITIVE) is None


@pytest.mark.parametrize("content", ["", "not json", "[]", '{"models": []}', '{"models": {"x": {}}}'])
def test_malformed_table_is_ignored(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    assert load_table(path) == {}


def test_missing_table_is_empty(tmp_path):
    assert load_table(tmp_path / "missing.json") == {}


def test_bad_outcomes_are_dropped(tmp_path):
    path = tmp_path / "t.json"
    good = {"view": {"label": "Positive", "metric": None, "probs": None, "breakdown": None}}
    path.write_text(json.dumps({"models": {"abc": {"outcomes": {"a": good, "b": "x", "c": {"view": 1}}}}}))
    assert load_table(path) == {"abc": {"a": good}}


def test_file_sha256_is_cached_until_the_file_changes(model_file, monkeypatch):
    monkeypatch.setattr(inference, "_digests", {})
    first = file_sha256(model_file)
    with mock.patch("inference._sha256", wraps=inference._sha256) as digest:
        assert file_sha256(model_file) == first
        digest.assert_not_called()
        synthetic.save_model(model_file.with_name("n.joblib"), flipped=True).replace(model_file)
        assert file_sha256(model_file) != first
        digest.assert_called_once()


def test_button_keys_are_safe_css_class_suffixes():
    for name in SAMPLE_REVIEWS:
        assert samples.KEY_PATTERN.fullmatch(samples.button_key(name))


# --- The committed table --------------------------------------------------------------------


def test_committed_table_covers_the_report_release_and_current_samples():
    """Regenerate with scripts/build_sample_outcomes.py when this fails."""
    raw = json.loads(SAMPLE_OUTCOMES.read_text(encoding="utf-8"))
    assert raw["release"] == REPORT_MODEL_RELEASE
    expected = _release_entries(REPORT_MODEL_RELEASE, RELEASE_MANIFEST)
    table = load_table()
    assert set(table) == set(expected.values())
    for digest, entry in raw["models"].items():
        assert expected[entry["name"]] == digest
        assert set(table[digest]) == set(SAMPLE_REVIEWS.values())


def test_committed_table_matches_local_release_models():
    """With the rc2 models on disk (a developer checkout), the table is what they predict."""
    expected = _release_entries(REPORT_MODEL_RELEASE, RELEASE_MANIFEST)
    paths = [inference.MODELS_DIR / name for name in expected]
    if not all(p.is_file() and file_sha256(p) == expected[p.name] for p in paths):
        pytest.skip("rc2 release models not present locally")
    actual = build(paths, load_model)["models"]
    expected = json.loads(SAMPLE_OUTCOMES.read_text())["models"]
    assert actual.keys() == expected.keys()
    for digest, entry in actual.items():
        assert entry["name"] == expected[digest]["name"]
        for text, outcome in entry["outcomes"].items():
            view = outcome["view"]
            target = expected[digest]["outcomes"][text]["view"]
            for key in ("label", "metric", "breakdown"):
                assert view[key] == target[key]
            # Different BLAS/platform builds may differ only at floating-point roundoff.
            np.testing.assert_allclose(view["probs"], target["probs"], rtol=1e-12, atol=1e-12)
