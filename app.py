"""Streamlit app: enter an Amazon food review and get a three-class sentiment.

Results are prepared ahead of the click. The form watcher (``form_watcher.py``)
reports the form's pending text and model choice; the app predicts them in the
background (``prefetch.py``) and renders the outcome into a hidden "back" result
slot so the browser lays it out and draws the chart. Analyze flips that slot into
view on the client, and the submit run renders the same elements into it.
"""

from concurrent.futures import wait
import logging
import os
from pathlib import Path
import time

import pandas as pd
import streamlit as st

import form_watcher
from inference import (
    MAX_REVIEW_CHARS,
    MODELS_DIR,
    REPORT_MODEL_RELEASE,
    ensure_models_release,
    load_model,
    model_paths,
)
from ml_baseline import CLASS_LABELS
from prefetch import PrefetchStore, evaluate, file_version
from samples import SAMPLE_OUTCOMES, SAMPLE_REVIEWS, button_key, load_table, lookup

st.set_page_config(page_title="Amazon Review Sentiment AI")

logger = logging.getLogger("sentiment.app")
PREFETCH_WORKERS = 2
READY_WAIT_S = 0.3  # how long a watcher rerun waits for its prefetch before the browser polls
RESULT_SLOTS = ("result_a", "result_b")
UNCALIBRATED = "Probabilities are uncalibrated model estimates. High values can still accompany incorrect predictions."


@st.cache_resource(show_spinner=False)
def get_model(path: str, file_version: tuple):
    """Cache an existing artifact by path and filesystem version.

    file_version deliberately participates in Streamlit's cache key, so normal
    writes and atomic replacements invalidate the previous model resource.
    The prefetch thread calls this too, so it never shows a spinner itself;
    the script shows one around a load that is not known to be warm.
    """
    model = load_model(path)
    _warm_models().add((path, file_version))
    return model


@st.cache_resource
def _warm_models() -> set:
    """Keys get_model has loaded; cleared with the cache it describes."""
    return set()


@st.cache_resource
def _executor():
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(max_workers=PREFETCH_WORKERS, thread_name_prefix="prefetch")


def _prepare(path: str, version: tuple, text: str) -> dict:
    """Background job: load (or reuse) the model and compute the outcome to render."""
    return evaluate(get_model(path, version), text)


@st.cache_resource(show_spinner=False)
def _sample_table(version) -> dict:
    """Precomputed sample outcomes, shared by every session; reloaded when the file changes."""
    return load_table(SAMPLE_OUTCOMES)


def _sample_outcome(path: Path, text: str) -> dict | None:
    try:
        version = file_version(SAMPLE_OUTCOMES)
    except OSError:
        return None
    return lookup(_sample_table(version), path, text)


def _store() -> PrefetchStore:
    if "prefetch" not in st.session_state:
        st.session_state["prefetch"] = PrefetchStore(_executor())
    return st.session_state["prefetch"]


def render(outcome: dict) -> None:
    """Show a prediction outcome: the warning, or the label, probability, chart and breakdown."""
    if "warning" in outcome:
        st.warning(outcome["warning"])
        return
    view = outcome["view"]
    st.subheader(view["label"])
    if view["probs"] is not None:
        st.metric("Predicted-class probability", view["metric"])
        st.caption(UNCALIBRATED)
        chart = pd.DataFrame({"Probability": view["probs"]}, index=list(CLASS_LABELS))
        st.bar_chart(chart, horizontal=True)
        st.caption(view["breakdown"])


def _slot_css(slot: str) -> str:
    """Hide a result slot but keep it laid out at full width, so its chart still renders.

    Its wrapper's negative margin cancels the flex gap a zero-height block would add,
    and the watcher's own container (no visible content) is taken out of the flow.
    """
    return (
        f".st-key-{slot} {{ visibility: hidden !important; height: 0 !important; "
        "min-height: 0 !important; max-height: 0 !important; flex: none !important; "
        "overflow: hidden !important; pointer-events: none !important; } "
        f"[data-testid=stLayoutWrapper]:has(> .st-key-{slot}) {{ margin-bottom: -1rem !important; }} "
        f".st-key-{form_watcher.KEY} {{ display: none !important; }}"
    )


def sidebar(path, count: int) -> None:
    with st.sidebar:
        st.header("About")
        st.write(
            "Group Psi · CSE 3521 · The Ohio State University, Autumn 2026. "
            "Data: Amazon Fine Food Reviews."
        )
        st.subheader("Labels")
        st.markdown("- 1–2 stars: **Negative**\n- 3 stars: **Neutral**\n- 4–5 stars: **Positive**")
        st.subheader("Model")
        st.caption(f"`{path}`" if path else "No model available")
        if count > 1:
            st.caption(f"{count} models available")


def load_selected(path):
    """Load the chosen artifact through the cache, or show an error and return None."""
    try:
        # Check outside the cache: a missing artifact must not cache None.
        if not path.is_file():
            return None
        key = (str(path.resolve()), file_version(path))
        if key in _warm_models():
            return get_model(*key)
        with st.spinner("Loading model…"):
            return get_model(*key)
    except Exception as exc:  # corrupt or incompatible artifact
        st.error(f"Could not load the model `{path.name}`: {exc}")
        return None


def _mark_watch_rerun() -> None:
    st.session_state["_watch_rerun"] = True


def _queue_analysis() -> None:
    """Capture Analyze in its callback, before a watcher can interrupt the script body."""
    serial = st.session_state.get("_analysis_serial", 0) + 1
    st.session_state["_analysis_serial"] = serial
    st.session_state["_pending_analysis"] = {
        "id": serial,
        "path": st.session_state.get("model_choice"),
        "text": st.session_state.get("review", ""),
        "slot": 1 - st.session_state.get("front_slot", 0),
    }


def _mark_poll_rerun() -> None:
    """A poll only re-checks the stored prefetch target; its last report may predate it."""
    st.session_state["_watch_rerun"] = True
    st.session_state["_poll_rerun"] = True


def _start_prefetch(path: Path, text: str):
    """Start (or find) the prefetch for ``text`` on ``path``; return its key and Future."""
    try:
        version = file_version(path)
    except OSError:
        return None, None
    store = _store()
    key = store.key(path, version, text)
    resolved = key[0]
    cached = _sample_outcome(path, text)
    if cached is not None:  # a sample on a known release model: no model load, no predict
        return key, store.submit(key, lambda: cached)
    return key, store.submit(key, lambda: _prepare(resolved, version, text))


def _submitted_outcome(selected: Path, model, review: str) -> dict:
    """The outcome for a submit: the prefetched one when it matches, else computed now."""
    started = time.perf_counter()
    source = "computed"
    try:
        future = _store().get(_store().key(selected, file_version(selected), review))
    except OSError:
        future = None
    outcome = None
    if future is not None:
        try:
            outcome = future.result()
            source = "prefetched" if future.done() else "awaited"
        except Exception:  # load failed in the background; the foreground path reports it
            outcome = None
    if outcome is None:
        outcome = evaluate(model, review)
    logger.debug("submit outcome %s in %.1f ms", source, (time.perf_counter() - started) * 1000)
    return outcome


def main() -> None:
    release_tag = os.environ.get("MODELS_VERSION_TAG")  # GitHub release tag to download the models from

    if release_tag:
        if release_tag != REPORT_MODEL_RELEASE:
            st.error(f"Report/demo model version is {REPORT_MODEL_RELEASE}; update MODELS_VERSION_TAG.")
            st.stop()
        # Same directory model_paths() scans, so downloaded artifacts are listed below.
        model_dir = Path(os.environ.get("SENTIMENT_MODEL_DIR", MODELS_DIR))
        try:
            paths = ensure_models_release(release_tag, model_dir)
        except (OSError, ValueError):
            st.error("Could not prepare the release models. Please try again later.")
            st.stop()

    else:
        paths = model_paths()  # local mode; release mode lists only verified report models
    options = [str(p) for p in paths]
    request = st.session_state.get("_pending_analysis")
    if request and request["path"] in options:
        st.session_state["model_choice"] = request["path"]
    else:
        request = None
        st.session_state.pop("_pending_analysis", None)
    if st.session_state.get("model_choice") not in options:
        if paths:
            default = next((p for p in paths if p.name == "tfidf_lr.joblib"), paths[0])
            st.session_state["model_choice"] = str(default)
        else:
            st.session_state.pop("model_choice", None)
    selected = Path(st.session_state["model_choice"]) if options else None
    sidebar(selected, len(paths))

    st.title("Amazon Review Sentiment AI")
    st.caption("Classify an English food product review as Negative, Neutral, or Positive.")
    if release_tag:
        st.caption("Recommended rc2 model: tfidf_lr, selected by validation Macro-F1.")

    model = load_selected(selected) if selected else None
    if not paths:
        st.info(
            "No trained model found yet. Save a fitted pipeline as a `.joblib` file "
            "in `models/` (or set `SENTIMENT_MODEL_PATH`) to enable predictions."
        )

    watch_rerun = st.session_state.pop("_watch_rerun", False)
    poll_rerun = st.session_state.pop("_poll_rerun", False)
    has_selector = len(paths) > 1
    by_stem = {p.stem: p for p in paths}

    def target_for(text: str, model_value):
        """Where a prefetch for the form's pending values should run, or None if unknown."""
        if not has_selector:
            return {"path": selected, "model": None, "text": text}
        model_value = model_value if model_value is not None else selected.stem
        path = by_stem.get(model_value)
        return {"path": path, "model": model_value, "text": text} if path else None

    target = None
    pending = form_watcher.pending() if watch_rerun and not poll_rerun else None
    # The browser filled a sample itself; like a server-side sample click, that clears the result.
    sample_report = bool(pending and pending["sample"])
    if pending is not None and selected is not None:
        st.session_state["pending_model"] = pending["model"]
        target = target_for(pending["text"], pending["model"])

    st.caption("Results are prepared in the background: text is sent to the server before you click Analyze. "
               "Use public or non-sensitive review text.")
    st.write("Try a sample:")
    cols = st.columns(len(SAMPLE_REVIEWS))
    sample_clicked = False
    for col, (name, text) in zip(cols, SAMPLE_REVIEWS.items()):
        # The watcher normally handles this click in the browser (no rerun); this is the fallback.
        if col.button(name, key=button_key(name), use_container_width=True):
            sample_clicked = True
            st.session_state["review"] = text
            if selected is not None:
                target = target_for(text, st.session_state.get("pending_model"))

    if target is not None:
        st.session_state["prefetch_target"] = target
    target = st.session_state.get("prefetch_target")

    with st.form("review_form"):
        st.text_area(
            "Review text",
            key="review",
            height=160,
            max_chars=MAX_REVIEW_CHARS,
            placeholder="Paste or type a product review…",
        )
        if has_selector:
            left, right = st.columns([2, 1], vertical_alignment="bottom")
            left.selectbox("Model", options, key="model_choice", format_func=lambda p: Path(p).stem)
        else:
            right = st.container()
        # The model choice lives in this form, so submitting is the only way to apply a new
        # one. Keep the button enabled while there are other models to switch to, or a
        # broken selected artifact would trap the user on it.
        right.form_submit_button(
            "Analyze sentiment",
            type="primary",
            disabled=model is None and len(paths) <= 1,
            use_container_width=True,
            on_click=_queue_analysis,
        )

    if sample_clicked:
        request = None
        st.session_state.pop("_pending_analysis", None)

    # Prefetch what the form currently holds, so a submit is instant.
    ready, waiting, buffered = None, False, None
    if target is not None and Path(target["path"]).is_file():
        key, future = _start_prefetch(Path(target["path"]), target["text"])
        if sample_clicked:
            # Keep the click's run light: buffering here would wait on the prefetch and make
            # the browser draw the hidden chart before the click settles. The watcher polls,
            # and that rerun buffers the result instead.
            waiting = future is not None
        elif future is not None:
            if not future.done():
                wait([future], timeout=READY_WAIT_S)
            buffered = _store().done_outcome(key)
            waiting = not future.done()
            if buffered is not None:
                ready = {"text": target["text"], "model": target["model"]}

    # Double-buffered result: two slots that swap roles. The front slot shows the last
    # submitted result; the back slot holds the prefetched result, rendered by the browser
    # but hidden. A click flips the back slot visible at once (form_watcher), and the
    # submit run then renders the same elements into that same slot, so nothing redraws.
    front = st.session_state.get("front_slot", 0)
    back = 1 - front
    is_submit = bool(request and model is not None)
    shown = None
    if is_submit:
        last = st.session_state.get("last_outcome")
        if last and last.get("request_id") == request["id"]:
            shown = last
        else:
            outcome = _submitted_outcome(selected, model, request["text"])
            shown = {"path": str(selected), "text": request["text"], "outcome": outcome,
                     "request_id": request["id"]}
        st.session_state["last_outcome"] = shown
        # A retry of this submit must use the same slot, not flip it a second time.
        front = request["slot"]
        back = 1 - front
        st.session_state["front_slot"] = front
        ready, buffered = None, None
    else:
        last = st.session_state.get("last_outcome")
        if not (sample_report or sample_clicked) and last and last["path"] == str(selected):
            shown = last  # keep a completed result even if a rerun consumed the watch flag
        else:
            st.session_state.pop("last_outcome", None)
        if shown and ready and shown["text"] == target["text"] and shown["path"] == str(target["path"]):
            ready, buffered = None, None  # already on screen: nothing to buffer

    st.html(f"<style>{_slot_css(RESULT_SLOTS[back])}</style>")
    if paths:
        form_watcher.mount(
            data={
                "ready": ready,
                "waiting": waiting,
                "submitted": is_submit,
                "front": RESULT_SLOTS[front],
                "back": RESULT_SLOTS[back],
                "shown": shown is not None,
                "samples": {button_key(name): text for name, text in SAMPLE_REVIEWS.items()},
            },
            on_report=_mark_watch_rerun,
            on_poll=_mark_poll_rerun,
        )
    for index, slot in enumerate(RESULT_SLOTS):
        with st.container(key=slot):
            if index == front and shown:
                render(shown["outcome"])
            elif index == back and buffered:
                render(buffered)

    # A rerun can interrupt any earlier Streamlit call. Acknowledge only after rendering;
    # the callback's immutable request survives such an interruption (including warnings).
    if request and st.session_state.get("_pending_analysis") == request:
        st.session_state.pop("_pending_analysis", None)


main()
