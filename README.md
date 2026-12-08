![Amazon Review Sentiment AI v1.0.0: review text, sparse features, classical and neural models, and three sentiment classes](docs/assets/social-preview-v1.jpg)

# Amazon Review Sentiment AI

**Five sentiment models, one reproducible comparison, and a live review classifier.**

[![CI](https://github.com/its-spark-dev/amazon-review-sentiment-ai/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/its-spark-dev/amazon-review-sentiment-ai/actions/workflows/ci.yml)
[![Release v1.0.0](https://img.shields.io/badge/release-v1.0.0-0F9D8A)](https://github.com/its-spark-dev/amazon-review-sentiment-ai/releases/tag/v1.0.0)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](#run-locally)
[![Models v0.2.0-rc2](https://img.shields.io/badge/models-v0.2.0--rc2-5264AE)](https://github.com/its-spark-dev/amazon-review-sentiment-ai/releases/tag/v0.2.0-rc2)
[![Open Streamlit demo](https://img.shields.io/badge/Streamlit-live_demo-FF4B4B?logo=streamlit&logoColor=white)](https://amazon-sentiment-ai.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[**Try the app**](https://amazon-sentiment-ai.streamlit.app/) ·
[Results and protocol](docs/M3_RESULTS.md) ·
[Training guide](docs/M3_TRAINING.md) ·
[Error analysis](docs/M4_ERROR_ANALYSIS.md) ·
[Model card](docs/MODEL_CARD.md) ·
[Presentation & Q&A](docs/PRESENTATION.md)

Classify food reviews as **Negative, Neutral, or Positive** using Bag of Words
and TF-IDF with Multinomial Naive Bayes, Logistic Regression, and a small
feedforward MLP. This team project connects dataset preparation, training-only
validation, traceable evaluation, versioned model artifacts, and Streamlit deployment.

The main engineering lesson: **the model with the highest accuracy is not
necessarily the best choice for minority-class recognition.** TF-IDF LR is the
validation-selected recommendation; MLP has the highest observed test accuracy.
This is an educational ML demonstration, with the evaluation limits documented below.

**Stable project release: [v1.0.0](https://github.com/its-spark-dev/amazon-review-sentiment-ai/releases/tag/v1.0.0).**
Application and portfolio release; the five model artifacts remain pinned to
`v0.2.0-rc2`. Model weights, hashes and reported evaluation results are unchanged.

## What is implemented

- **Training-only feature learning:** selection fits vocabulary/IDF on inner-fit
  rows; final refits use outer training and never the test set.
- **Explicit model selection:** LR settings and the MLP epoch are selected by
  validation Macro-F1, then refitted on outer training before test evaluation.
- **Reproducible handoff:** deterministic vocabulary tie handling, input/source/model
  hashes, loss history and measured environment versions in [provenance](docs/M3_RELEASE.json).
- **Release-backed inference:** five hash-verified pipelines, shared preparation/
  inference cleaning, input validation, model switching and cache invalidation.
- **Instant results:** about 1 s after typing stops, or as soon as another model is
  picked, the app predicts in the background and renders the result hidden in the
  page, chart included. **Analyze sentiment** then reveals it without waiting for
  the server; a click before anything is ready is computed as usual. **Try a sample**
  fills the review box in the browser with no server round trip, and the samples'
  results for the release models are precomputed. See the
  [design and response-time benchmarks](docs/perf/INSTANT_RESULTS.md).
- **Automated checks:** synthetic unit, integration and browser tests; CI also
  checks lint, dependencies and tracked-file hygiene. Test success is not model-quality evidence.

## Current results: canonical rc2

A seed-48 sample of **50,000** Amazon Fine Food Reviews yields **46,278** cleaned
rows: **37,023 train / 9,255 test**. Grouping by identical cleaned text prevents
exact-text overlap. Inner fit/validation sizes are **29,622 / 7,401**.

| Model | Test accuracy | Macro precision | Macro recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority class | 77.97% | 0.2599 | 0.3333 | 0.2921 |
| BoW + Naive Bayes | 81.67% | 0.6103 | 0.6260 | **0.6177** |
| TF-IDF + Naive Bayes | 79.56% | 0.5468 | 0.3726 | 0.3647 |
| BoW + Logistic Regression | 83.51% | 0.6278 | 0.5808 | 0.5991 |
| TF-IDF + Logistic Regression | 76.93% | 0.5957 | **0.6838** | 0.6162 |
| TF-IDF + MLP | **84.01%** | **0.6374** | 0.5828 | 0.6021 |

**Recommendation:** TF-IDF LR (`C=0.5`, balanced weights) had the highest
validation Macro-F1, **0.6170**. On test, its Neutral recall is **54.52%**, versus
**19.21%** for MLP, with lower overall accuracy and Neutral precision. Test rankings
were not used to change that recommendation. The app initially selects `tfidf_lr`
when available and preserves your choice across reruns. In local mode, a single
`SENTIMENT_MODEL_PATH` override still takes precedence; without `tfidf_lr`, the
existing first available model is used.

All five trained models use 10,000 word-unigram features. The MLP has one hidden
layer of 32 ReLU units and uses validation-selected epoch 13. It does not model
word order. See [full results](docs/M3_RESULTS.md) for training times, per-class
metrics, confusion matrices and loss analysis. [Historical M2 results](docs/M2_BASELINE_RESULTS.md)
use 36,995 features and remain a separate experiment.
[Error analysis](docs/M4_ERROR_ANALYSIS.md) compares frozen rc2 error overlap,
class/length diagnostics and eight inspected paraphrases without retraining.

## Final presentation and Q&A

**Course project completed:** M1–M4 reports submitted and the live presentation
completed, confirmed by Sang on December 6, 2026.
[View the slides (PDF)](docs/presentation/group-psi-final-presentation.pdf)
and [presentation Q&A](docs/PRESENTATION.md). The PDF is a corrected portfolio
edition of the team's class presentation, with rc2 results and team attribution
preserved.

**Presentation highlight — Sang Park:** answered an industry guest's question
about higher macro recall versus lower accuracy by connecting the trade-off to
business goals and missed customer concerns. Read
[Sang's question, answer and supporting metrics](docs/PRESENTATION.md#sangs-stakeholder-qa).

## See the learning, not just the score

### Learning curves: more training is not always better

![rc2 MLP inner-training and validation cross-entropy, with selected epoch 13 marked](docs/assets/rc2-mlp-loss.png)

Training loss falls while validation loss rises after epoch 6. **Epoch 13 was
selected by validation Macro-F1**, not minimum loss. These are inner-training
diagnostics; the full-training refit is separate. The model is a feedforward
network over TF-IDF, so it does not recover word order.

### Where the models disagree

![rc2 LR, Naive Bayes and MLP confusion matrices with per-class counts and recall](docs/m4_error_analysis/confusion_by_class.png)

Rows are true rating-derived classes; columns are predictions. Percentages are
within each true class. LR recognizes more Neutral reviews but also labels more
Positive reviews as Neutral. **Higher minority recall comes at a cost**: LR's
Neutral precision is 24.05%. No model reaches 55% Neutral recall.

<details>
<summary>Explore paired errors and the limits of the comparison</summary>

![Error overlap across frozen rc2 LR, NB and MLP predictions](docs/m4_error_analysis/error_overlap.png)

The models are all wrong on 791 of 9,255 test reviews. Bars exclude 6,394
all-correct reviews. This is a retrospective diagnostic, not ensemble performance.
[Read the inspected cases and reproduce the analysis](docs/M4_ERROR_ANALYSIS.md).

</details>

## The interactive demo

Use your own English food review or try a sample, compare five models, and see
three-class probabilities. Background prefetch prepares results before Analyze;
input can reach the server before the click. See [input handling](#run-locally).
Local click-to-reveal benchmarks are documented separately from model accuracy
in the [performance report](docs/perf/INSTANT_RESULTS.md), including historical outliers and
the model-switch race reproduced and fixed in PR #38. They are not hosted latency guarantees.

![Main app showing a TF-IDF NB result after an immediate model switch](docs/assets/model-switch-result.png)

*Actual main deployment, captured December 6, 2026 (EST) after PR #38 merged
at `3d92aea`. TF-IDF NB predicts Negative at 80.7% for the negative sample;
the chart and uncalibrated-probability explanation are visible. This probability
is not test accuracy. The November 29 input-guard capture below is historical.*

<details>
<summary>Input guard example</summary>

![Main app withholding a prediction for an emoji-only input with no recognized vocabulary](docs/assets/input-guard.jpg)

*The selected model recognizes no vocabulary features, so the app shows an
explanation and withholds the label and probabilities. This is a vocabulary
check, not language or out-of-domain detection.*

</details>

## Run locally

**Python 3.11.** The release demo needs no dataset or Kaggle credentials; first
launch needs package access and downloads the approved artifacts from GitHub.

```bash
git clone https://github.com/its-spark-dev/amazon-review-sentiment-ai.git
cd amazon-review-sentiment-ai
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
MODELS_VERSION_TAG=v0.2.0-rc2 python -m streamlit run app.py
```

Open the printed local URL, normally `http://localhost:8501`. Enter an English
food review, choose a model, and click **Analyze sentiment**. Labels follow
ratings: **1–2 → Negative, 3 → Neutral, 4–5 → Positive**. To make the click
instant, the review text and model choice reach the app server about 1 s after
you stop typing (or when you switch models), before you click. The prediction is
kept in server memory for your session only and stays hidden until you click.

On Windows, create the environment with `py -3.11 -m venv .venv`, activate with
`.venv\Scripts\Activate.ps1`, install requirements, and run:

```powershell
$env:MODELS_VERSION_TAG="v0.2.0-rc2"
python -m streamlit run app.py
```

Without a release tag, the app discovers local `models/*.joblib` files and shows
a no-model notice on a fresh clone. `SENTIMENT_MODEL_DIR` changes that directory;
`SENTIMENT_MODEL_PATH` restricts **local mode** to one artifact. Release mode
lists only the five manifest-verified rc2 models. Only load trusted team artifacts.

For GitHub Codespaces, see the [development-container guide](.devcontainer/README.md)
for the protected forwarded-port launch and dataset-free rc2 demo command.

## Reproduce training

Download `Reviews.csv` from [Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
and place it in `data/`. The [data guide](data/README.md) explains cleaning,
deduplication and grouped splitting. Dataset files and generated models stay local.

```bash
python scripts/make_group_sample.py
python scripts/clean_reviews.py
python scripts/split_reviews.py
python scripts/run_m3_comparison.py --output-dir outputs/m3/my-run
```

Use a new/empty output directory. The runner selects settings within training
and evaluates the supplied test split; it never resplits that test file.
A rerun's timings or serialized bytes can differ. The approved demo uses the
recorded rc2 artifacts, rather than silently replacing them with a rerun.
[Training details](docs/M3_TRAINING.md) · [M2 execution tools](docs/M2_ANALYSIS.md)

```mermaid
flowchart LR
    A[Reviews.csv] --> B[Seed-48 sample and cleaning]
    B --> C[Shared text-grouped split]
    C --> D[Training-only validation and selection]
    D --> E[Full-training refit]
    E --> F[rc2 pipelines and hashes]
    C --> G[Fixed test partition]
    F --> H[Evaluation and report]
    G --> H
    F --> I[Verified download and Streamlit inference]
```

## Tests and CI

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -m "not integration and not e2e"
python -m pytest -m integration
python -m playwright install chromium
python -m pytest -m e2e
ruff check .
```

Use `python -m pytest --cov` for the full suite with coverage. All tests use
synthetic inputs and temporary models, with no Kaggle data or external inference
service. The [workflow](.github/workflows/ci.yml) runs on pull requests and main
pushes. Development dependencies include the runtime requirements.

**Recorded main validation (December 6, 2026):** [PR #38](https://github.com/its-spark-dev/amazon-review-sentiment-ai/pull/38)
merged at `3d92aea` on December 6, 2026 (EST). All six
[post-merge CI jobs](https://github.com/its-spark-dev/amazon-review-sentiment-ai/actions/runs/47629144467)
passed: **243 tests passed, one artifact-dependent test skipped** (161 unit,
57 integration and 25 browser tests). This is software validation, separate from
model-quality results and the dated hosted-app checks below.

The earlier PR #27 run passed 195 tests and removed Node.js 20 Actions warnings.
Its development-container checks used simulated forwarding metadata; a hosted
Codespace was not verified.

**Performance follow-up:** [PR #32](https://github.com/its-spark-dev/amazon-review-sentiment-ai/pull/32)
merged at `18a175b` on November 29. Its six CI jobs passed. Independent local
review passed 240 tests with one release-model test skipped; all 15 real rc2
sample/model outcomes were checked separately, allowing numerical roundoff.
Model weights, canonical evaluation and runtime package pins are unchanged.

## Evaluation limits

- Ratings supply the labels; they are not independent human sentiment annotations.
  Positive reviews are about 78% of the test set, so accuracy needs macro/per-class context.
- The test set was already inspected during M2 and reused for comparison. This is
  a single split/seed, with no confidence intervals or statistical superiority claims.
- Splits group exact cleaned text, not users, products, near-duplicates or time.
  Results do not establish generalization to unseen users/products or current reviews.
- English food-review text is the intended domain. BoW/TF-IDF pipelines withhold
  predictions when no vocabulary features are recognized after cleanup. This is
  a vocabulary check; partially recognized and out-of-domain inputs can still be wrong.
- “Predicted-class probability” displays the model's uncalibrated probability
  with one decimal place. High values can still accompany incorrect predictions.
  The demo is not a production monitoring or moderation system.

The [model card](docs/MODEL_CARD.md) describes the data, intended use and limits.
The [portfolio review](docs/PORTFOLIO_READINESS.md) records evidence and follow-up
work. The [frozen rc2 error analysis](docs/M4_ERROR_ANALYSIS.md) provides
retrospective diagnostics without changing the validation recommendation.

## Deployment

| Environment | Branch | Python | Model release |
| --- | --- | --- | --- |
| [Main demo](https://amazon-sentiment-ai.streamlit.app/) | `main` | 3.11.18 | `v0.2.0-rc2` |
| [Staging](https://amazon-sentiment-ai-preview.streamlit.app/) | `staging` | 3.14 | `v0.2.0-rc2` |

**Main verified December 6, 2026 (EST)** after PR #38 merged at `3d92aea`.
The sleeping app was woken. **45 immediate model-switch submissions passed:**
five models × three sample inputs × three rounds, with no prefetch wait before
Analyze. Visible labels, displayed probabilities and class breakdowns matched
committed rc2 outcomes; charts and probability explanations appeared without
app/browser exceptions. The new-session default remained `tfidf_lr`.
[Protocol, expected results and screenshots](docs/M3_RESULTS.md#hosted-main-status)

Staging's last recorded verification remains **November 23**: 14 hosted checks
with rc2. The December 6 verification covered main only. These dated
checks are not an uptime guarantee or new model-performance measurements.
Configure the model tag separately in each app's Streamlit secrets editor;
branch merges do not transfer it. After serving-module changes, reboot and
verify behavior; automatic code refresh initially retained the old inference
behavior during this deployment.
Never commit `.env` or `.streamlit/secrets.toml`.

<details>
<summary>Course, milestones and submission status</summary>

## Course and project status

**Group Psi · CSE 3521 — Survey of Artificial Intelligence I · The Ohio State
University · Autumn 2026 · Instructor: Dr. Thomas Torku**

**Completed as of December 6, 2026:** Sang confirmed that all M1–M4 reports
were submitted, the live presentation was completed, and the course project
has concluded. This confirmation supplies submission status; CI and commits
supply the separate software-validation evidence.

| Milestone | Deadline | Status |
| --- | --- | --- |
| M1 — Project Charter & Scope | Nov 10 | **Submitted** |
| M2 — Initial Solution | Nov 15 | **Submitted** |
| M3 — Refined Solution & App Prototype | Nov 22 | **Submitted** |
| M4 — Final Report & Presentation | Nov 29 (report) | **Submitted; presentation completed** |

Report deadlines are 11:59 PM EST; M1 was extended from Nov 8 to Nov 10.
All course deliverables are complete. The [presentation record](docs/PRESENTATION.md)
includes the corrected portfolio slide PDF and Sang's stakeholder Q&A. The public
repository preserves frozen rc2 models, reproducibility guidance and historical
milestone results. Older milestone handoff notes describe work at that time;
they do not supersede this confirmed completion status.

</details>

## Team, attribution and contributing

| Member | Primary role |
| --- | --- |
| Zachary Funk | Project Lead |
| Sang Park | ML Engineer |
| Jacob Myers | App Engineer |
| Yash Amin | Analyst / Writer |
| Abderrachid Sghir | Data Engineer |

Roles follow the submitted M1 charter. Sang implemented ML training, evaluation,
analysis and model handoff work, and explained the recall/accuracy trade-off
during the final presentation Q&A; Jacob contributed the Streamlit UI and shared
preparation scripts ([PR #7](https://github.com/its-spark-dev/amazon-review-sentiment-ai/pull/7),
[PR #8](https://github.com/its-spark-dev/amazon-review-sentiment-ai/pull/8)). Other
contributions remain credited through team reports and Git history. AI assistance
for implementation and draft technical notes is disclosed in [M2 results](docs/M2_BASELINE_RESULTS.md).
Final interpretation and writing are reviewed and owned by the team.

See [contribution guidelines](CONTRIBUTING.md) for focused branches, validation and
artifact handling.

## Explore the engineering

| Read | What it explains |
| --- | --- |
| [Presentation & Q&A](docs/PRESENTATION.md) | Corrected slide PDF, Sang's stakeholder answer and rc2 evidence |
| [Training protocol](docs/M3_TRAINING.md) | Inner validation, feature fitting, selection and final refit |
| [Canonical results](docs/M3_RESULTS.md) | Six-way comparison, timings, per-class scores and loss history |
| [Model card](docs/MODEL_CARD.md) | Intended use, inputs, limitations and artifact contract |
| [Error analysis](docs/M4_ERROR_ANALYSIS.md) | Frozen predictions, illustrated cases and reproduction |
| [Performance design](docs/perf/INSTANT_RESULTS.md) | Prefetch, instant samples, measurement method and caveats |
| [Contributing](CONTRIBUTING.md) | Focused changes, tests, data policy and attribution |

## License

The contributors' original **code, documentation, figures, screenshots and
project-trained model artifacts** are covered by the [MIT License](LICENSE),
including the five approved rc2 pipelines. Preserve the MIT notice when
redistributing covered work. Existing model bytes and hashes are unchanged.

Amazon Fine Food Reviews is separate: [Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
designates it **CC0: Public Domain**. Reviews and local dataset derivatives are
excluded from the project's MIT grant; datasets remain untracked. Third-party
dependencies and materials retain their own terms. See [licensing scope and
dataset attribution](docs/LICENSING.md) for details and the
[SNAP source](https://snap.stanford.edu/data/web-FineFoods.html) for the research citation.
