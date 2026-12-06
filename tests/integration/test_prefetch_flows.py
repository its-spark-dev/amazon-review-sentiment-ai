"""Watcher reports, background prefetch and submit working together in the app (AppTest).

The browser half of the watcher can't run in AppTest, so these tests set the
state it would report (``form_watch.pending``) and the rerun flag its callback
sets, exactly as a real report does, then rerun the script.
"""

import json
from pathlib import Path
from unittest import mock

import pytest

import form_watcher
from inference import load_model
import prefetch
import samples
import synthetic

pytestmark = pytest.mark.integration
RESULT_SLOTS = ("result_a", "result_b")  # app.RESULT_SLOTS; importing app would run it
ROOT = Path(__file__).resolve().parents[2]


def slot(at, which):
    """The result slot block (``"front"`` is on screen, ``"back"`` is the hidden buffer)."""
    front = at.session_state["front_slot"] if "front_slot" in at.session_state else 0
    index = front if which == "front" else 1 - front
    name = RESULT_SLOTS[index]
    return next(b for b in at.main.children.values() if getattr(b.proto, "id", "").endswith(f"-{name}"))


def shown(at, which="front"):
    """Result headings in a slot; the back slot is hidden by CSS, which AppTest can't see."""
    return [s.value for s in slot(at, which).subheader]


def report(at, text, model=None, sample=None):
    """Simulate the watcher reporting the form's pending values (one rerun).

    ``sample`` is the counter the browser sends when it filled in a sample itself.
    """
    pending = {"text": text, "model": model}
    if sample is not None:
        pending["sample"] = sample
    at.session_state[form_watcher.KEY] = {"pending": pending}
    at.session_state["_watch_rerun"] = True
    return at.run()


def submit(at, text):
    at.text_area(key="review").input(text)
    at.button[-1].click().run()
    assert not at.exception
    return shown(at)


@pytest.fixture
def counted_predict():
    with mock.patch("prefetch.predict_review", wraps=prefetch.predict_review) as predict:
        yield predict


def test_report_prefetches_and_submit_reuses_it(model_file, app_test, counted_predict):
    at = report(app_test(model_file), synthetic.PROBES["Positive"])
    assert not at.exception
    assert counted_predict.call_count == 1  # computed in the background, before any submit
    assert shown(at) == []                  # ...and nothing is shown yet
    assert shown(at, "back") == ["Positive"]  # only rendered into the hidden back buffer
    assert submit(at, synthetic.PROBES["Positive"]) == ["Positive"]
    assert counted_predict.call_count == 1  # the submit reused the prefetched outcome


def test_submit_of_different_text_computes_it(model_file, app_test, counted_predict):
    at = report(app_test(model_file), synthetic.PROBES["Positive"])
    assert submit(at, synthetic.PROBES["Negative"]) == ["Negative"]
    assert counted_predict.call_count == 2


def test_replaced_model_file_is_not_served_from_a_stale_prefetch(model_file, app_test):
    at = report(app_test(model_file), synthetic.PROBES["Positive"])
    synthetic.save_model(model_file.with_name("flipped.joblib"), flipped=True).replace(model_file)
    assert submit(at, synthetic.PROBES["Positive"]) == ["Negative"]


def test_prefetched_warning_matches_submit(model_file, app_test):
    at = report(app_test(model_file), "quuxzzblorb snarglexyz")
    at.text_area(key="review").input("quuxzzblorb snarglexyz")
    at.button[-1].click().run()
    assert "No words in this review are recognized" in slot(at, "front").warning[0].value
    assert shown(at) == []


def test_result_stays_through_watcher_reruns_until_another_action(model_file, app_test):
    at = app_test(model_file)
    assert submit(at, synthetic.PROBES["Positive"]) == ["Positive"]
    report(at, synthetic.PROBES["Positive"] + " more words")
    assert shown(at) == ["Positive"]  # typing doesn't wipe the result
    next(b for b in at.button if b.label == "Negative").click().run()
    assert shown(at) == []  # a sample click still clears it, as before


def test_sample_click_prefetches_the_sample(model_file, app_test, counted_predict):
    at = app_test(model_file)
    next(b for b in at.button if b.label == "Positive").click().run()
    assert counted_predict.call_count == 1
    at.button[-1].click().run()
    assert shown(at) == ["Positive"]
    assert counted_predict.call_count == 1


def poll(at):
    """Simulate the watcher's poll trigger (one rerun); its last report stays in state."""
    at.session_state["_watch_rerun"] = True
    at.session_state["_poll_rerun"] = True
    return at.run()


def test_sample_click_buffers_on_the_poll_not_the_click(model_file, app_test):
    at = report(app_test(model_file), synthetic.PROBES["Negative"])  # an older report
    next(b for b in at.button if b.label == "Positive").click().run()
    assert shown(at, "back") == []  # the click's run draws nothing hidden: it stays light
    poll(at)
    # The poll buffers the sample, not the older report still held in the watcher's state.
    assert at.session_state["prefetch_target"]["text"] == at.session_state["review"]
    assert shown(at, "back") == ["Positive"]
    assert shown(at) == []


def test_model_switch_prefetches_on_the_newly_picked_model(tmp_path, monkeypatch, counted_predict):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    synthetic.save_model(tmp_path / "a_normal.joblib")
    synthetic.save_model(tmp_path / "b_flipped.joblib", flipped=True)
    monkeypatch.delenv("SENTIMENT_MODEL_PATH", raising=False)
    monkeypatch.setenv("SENTIMENT_MODEL_DIR", str(tmp_path))
    st.cache_resource.clear()
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        text = synthetic.PROBES["Positive"]
        report(at, text, model="b_flipped")  # picked in the form, not yet submitted
        assert at.session_state["prefetch_target"]["path"] == tmp_path / "b_flipped.joblib"
        assert counted_predict.call_count == 1
        at.selectbox(key="model_choice").select(str(tmp_path / "b_flipped.joblib"))
        assert submit(at, text) == ["Negative"]
        assert counted_predict.call_count == 1  # served by the prefetch on b_flipped

        report(at, text, model="not_a_model")   # e.g. half-typed filter text: ignored
        assert not at.exception
        assert at.session_state["prefetch_target"]["model"] == "b_flipped"
    finally:
        st.cache_resource.clear()


def test_submit_renders_into_the_slot_that_held_the_buffer(model_file, app_test):
    at = report(app_test(model_file), synthetic.PROBES["Positive"])
    buffer_id = slot(at, "back").proto.id
    assert submit(at, synthetic.PROBES["Positive"]) == ["Positive"]
    # Same slot, same elements: the browser keeps the chart it already drew while hidden.
    assert slot(at, "front").proto.id == buffer_id
    assert shown(at, "back") == []

    report(at, synthetic.PROBES["Negative"])
    assert shown(at) == ["Positive"]           # the result on screen stays...
    assert shown(at, "back") == ["Negative"]   # ...while the next one buffers behind it
    assert submit(at, synthetic.PROBES["Negative"]) == ["Negative"]
    assert slot(at, "back").proto.id == buffer_id  # the roles swapped back


# --- Samples filled in by the browser, and their precomputed outcomes ------------------------


SAMPLE = samples.SAMPLE_REVIEWS["Positive"]


@pytest.fixture
def sample_table(tmp_path, monkeypatch):
    """Point the app at a precomputed table built for ``model_file``, with a marker outcome.

    The marker (a Neutral label the synthetic model would never give this sample) proves a
    result came from the table, not from predicting.
    """
    def make(model_file):
        table = samples.build([model_file], load_model)
        entry = next(iter(table["models"].values()))
        entry["outcomes"][SAMPLE] = {"view": {"label": "Neutral", "metric": "50.0%",
                                              "probs": [0.25, 0.5, 0.25], "breakdown": "marker"}}
        path = tmp_path / "sample_outcomes.json"
        path.write_text(json.dumps(table), encoding="utf-8")
        monkeypatch.setattr(samples, "SAMPLE_OUTCOMES", path)
        return path

    return make


def test_browser_filled_sample_clears_the_result_and_buffers_it(model_file, app_test):
    at = app_test(model_file)
    assert submit(at, synthetic.PROBES["Negative"]) == ["Negative"]
    report(at, SAMPLE, sample=1)
    assert not at.exception
    assert shown(at) == []                    # cleared, like a server-side sample click
    assert shown(at, "back") == ["Positive"]  # buffered on that same rerun, ready for Analyze
    assert submit(at, SAMPLE) == ["Positive"]


def test_precomputed_sample_is_served_without_predicting(model_file, app_test, sample_table, counted_predict):
    sample_table(model_file)
    counted_predict.reset_mock()
    at = report(app_test(model_file), SAMPLE, sample=1)
    assert shown(at, "back") == ["Neutral"]   # the table's marker outcome
    assert submit(at, SAMPLE) == ["Neutral"]
    assert counted_predict.call_count == 0


def test_precomputed_sample_is_ignored_for_a_replaced_model(model_file, app_test, sample_table):
    sample_table(model_file)
    synthetic.save_model(model_file.with_name("flipped.joblib"), flipped=True).replace(model_file)
    at = report(app_test(model_file), SAMPLE, sample=1)
    assert submit(at, SAMPLE) == ["Negative"]  # predicted by the flipped model, not the table


def test_sample_buttons_still_work_without_the_browser(model_file, app_test, sample_table, counted_predict):
    """AppTest clicks reach the server, like a browser whose watcher could not find the form."""
    sample_table(model_file)
    counted_predict.reset_mock()
    at = app_test(model_file)
    next(b for b in at.button if b.label == "Positive").click().run()
    assert at.session_state["review"] == SAMPLE
    assert submit(at, SAMPLE) == ["Neutral"]
    assert counted_predict.call_count == 0


@pytest.mark.parametrize("interruption", ["load", "render"])
def test_model_switch_submit_survives_prefetch_rerun(tmp_path, monkeypatch, interruption):
    """Interrupt a submit after loading the new model, as a queued watcher report can."""
    import streamlit as st
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    from streamlit.testing.v1 import AppTest

    synthetic.save_model(tmp_path / "a_normal.joblib")
    flipped = synthetic.save_model(tmp_path / "b_flipped.joblib", flipped=True)
    monkeypatch.delenv("SENTIMENT_MODEL_PATH", raising=False)
    monkeypatch.setenv("SENTIMENT_MODEL_DIR", str(tmp_path))
    original_version = prefetch.file_version
    original_html = st.html
    interrupted = []

    def interrupt(phase):
        if (phase == interruption and get_script_run_ctx(suppress_warning=True) is not None
                and st.session_state.get("model_choice") == str(flipped) and not interrupted):
            interrupted.append(True)
            # A queued report may carry older text; it must not replace the submitted text.
            st.session_state[form_watcher.KEY] = {
                "pending": {"text": synthetic.PROBES["Negative"], "model": "b_flipped"}}
            st.session_state["_watch_rerun"] = True
            st.rerun()

    def interrupt_submit(path):
        if Path(path) == flipped:
            interrupt("load")
        return original_version(path)

    def interrupt_render(*args, **kwargs):
        interrupt("render")
        return original_html(*args, **kwargs)

    st.cache_resource.clear()
    try:
        with (mock.patch("prefetch.file_version", side_effect=interrupt_submit),
              mock.patch("streamlit.html", side_effect=interrupt_render)):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            assert submit(at, synthetic.PROBES["Positive"]) == ["Positive"]
            at.selectbox(key="model_choice").select(str(flipped))
            assert submit(at, synthetic.PROBES["Positive"]) == ["Negative"]
            assert interrupted == [True]
            assert at.session_state["last_outcome"]["path"] == str(flipped)
            assert at.session_state["last_outcome"]["text"] == synthetic.PROBES["Positive"]
            assert at.session_state["front_slot"] == 0  # exactly one flip per click, even after retry
            assert "_pending_analysis" not in at.session_state
            at.run()  # a completed result also survives an ordinary rerun
            assert shown(at) == ["Negative"]
    finally:
        st.cache_resource.clear()
