# M3 report and demonstration — canonical release v0.2.0-rc2

Canonical results updated November 23, 2026; main deployment verification updated
November 29. This replaces the November 15 M3 experimental results
for report/demo parity. It is not confirmation of final PDF submission. Hosted
main and staging validation is recorded at the end of this document.
All current tables, timings, loss records and five model artifacts below belong
to ONE deterministic re-execution. M2 results remain unchanged in their own doc.
Machine-readable source: [M3_RELEASE.json](M3_RELEASE.json).

## Why the older report and rc1 differed

Forensic comparison found 9,783 shared vocabulary tokens and 217 exclusive tokens
on each side of the 10,000-feature cutoff. All exclusive tokens occur exactly
seven times in the same outer training corpus. Shared NB feature-count columns
match exactly, and class counts also match. This identifies tied-frequency feature
selection as the first demonstrated divergence, not a changed label mapping or
proof of a changed sample. sklearn's default max_features ranking uses an unstable
argsort for equal counts; the exact machine/build conditions of the rc1 run were
not recorded, so we do not claim to reconstruct every cause of its final weights.

The new fitter explicitly ranks training tokens by descending count, then lexical
order, retaining a fixed vocabulary in standard sklearn estimators. Selection
fits this rule only on inner training. Final fitting repeats it on full outer
training. We reran validation selection and final evaluation without changing the
candidate grid, architecture, data split or metric to improve observed test scores.
The source correction is motivated by reproducibility, not test-based tuning.
Historical rc1 is retained, but is not the current report/demo release.

## Frozen protocol

50,000 seed-48 sampled reviews -> 46,278 cleaned rows -> 37,023 outer train /
9,255 outer test. Training-only grouped seed-48 validation: 29,622 fit / 7,401
validation rows. No identical cleaned Text or Id crosses partitions. The outer
test hashes are unchanged from M2. The old test has already been inspected;
this rerun is not a new unseen prospective evaluation.

All models use at most 10,000 lowercase word unigrams, no stop-word list. BoW
uses counts and TF-IDF uses smoothed IDF/L2. LR searches C={0.5,2.0} and weights
{None,balanced}. NB alpha=1.0 is fixed. Vocabulary/IDF selection never fits on
validation/test. Recommendation and settings are frozen by validation macro-F1
before final test evaluation, followed by full outer-training refits.

| Model | Validation Macro-F1 | Selected setting |
| --- | ---: | --- |
| majority | 0.2921 | `{}` |
| bow_nb | 0.6070 | `{}` |
| bow_lr | 0.6022 | `{"C": 0.5, "class_weight": null}` |
| tfidf_nb | 0.3480 | `{}` |
| tfidf_lr | 0.6170 | `{"C": 0.5, "class_weight": "balanced"}` |
| tfidf_mlp | 0.6057 | `{"epochs": 13}` |

The validation-selected recommendation is **TF-IDF LR**, C=0.5, balanced weights.
MLP architecture: 10,000 TF-IDF inputs -> 32 ReLU hidden units -> three softmax
probabilities. Adam: learning_rate_init=0.001, alpha=0.001, batch_size=256,
shuffle=True, seed 48. The small fixed hidden layer bounds local CPU/memory cost;
its width was not searched. MLP epoch selection uses Macro-F1, not loss.

## Held-out comparison from the canonical run

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| majority | 0.7797 | 0.2599 | 0.3333 | 0.2921 | 0.009 |
| bow_nb | 0.8167 | 0.6103 | 0.6260 | 0.6177 | 1.316 |
| tfidf_nb | 0.7956 | 0.5468 | 0.3726 | 0.3647 | 1.368 |
| bow_lr | 0.8351 | 0.6278 | 0.5808 | 0.5991 | 5.901 |
| tfidf_lr | 0.7693 | 0.5957 | 0.6838 | 0.6162 | 2.106 |
| tfidf_mlp | 0.8401 | 0.6374 | 0.5828 | 0.6021 | 3.855 |

Seconds measure one-thread training feature extraction (including deterministic
vocabulary selection) plus classifier fit. Selection, loss logging, test inference,
serialization and plotting are excluded. Timings are one local run, not repeated
benchmarks. MLP has the highest test accuracy, while BoW NB has the highest test
Macro-F1; neither observation overrides the validation-based recommendation.
M2 used an uncapped 36,995-feature budget, so changes cannot be attributed solely
to classifier choice. This M3 comparison uses a shared 10,000-feature budget.

| Model | Class | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| majority | Negative | 0.0000 | 0.0000 | 0.0000 |
| majority | Neutral | 0.0000 | 0.0000 | 0.0000 |
| majority | Positive | 0.7797 | 1.0000 | 0.8762 |
| bow_nb | Negative | 0.6224 | 0.6514 | 0.6366 |
| bow_nb | Neutral | 0.2945 | 0.3319 | 0.3121 |
| bow_nb | Positive | 0.9141 | 0.8948 | 0.9043 |
| tfidf_nb | Negative | 0.8457 | 0.1195 | 0.2093 |
| tfidf_nb | Neutral | 0.0000 | 0.0000 | 0.0000 |
| tfidf_nb | Positive | 0.7945 | 0.9983 | 0.8848 |
| bow_lr | Negative | 0.6717 | 0.5965 | 0.6319 |
| bow_lr | Neutral | 0.3208 | 0.2048 | 0.2500 |
| bow_lr | Positive | 0.8910 | 0.9410 | 0.9153 |
| tfidf_lr | Negative | 0.5907 | 0.7025 | 0.6417 |
| tfidf_lr | Neutral | 0.2405 | 0.5452 | 0.3338 |
| tfidf_lr | Positive | 0.9558 | 0.8036 | 0.8731 |
| tfidf_mlp | Negative | 0.6784 | 0.6101 | 0.6424 |
| tfidf_mlp | Neutral | 0.3426 | 0.1921 | 0.2462 |
| tfidf_mlp | Positive | 0.8911 | 0.9461 | 0.9178 |

Confusion matrices: rows=true, columns=predicted, order Negative/Neutral/Positive.

**majority**

```text
[0, 0, 1331]
[0, 0, 708]
[0, 0, 7216]
```

**bow_nb**

```text
[867, 171, 293]
[159, 235, 314]
[367, 392, 6457]
```

**tfidf_nb**

```text
[159, 0, 1172]
[17, 0, 691]
[12, 0, 7204]
```

**bow_lr**

```text
[794, 108, 429]
[161, 145, 402]
[227, 199, 6790]
```

**tfidf_lr**

```text
[935, 274, 122]
[176, 386, 146]
[472, 945, 5799]
```

**tfidf_mlp**

```text
[812, 97, 422]
[160, 136, 412]
[225, 164, 6827]
```

## Neural-network loss analysis

Selected epoch: **13**, validation Macro-F1 0.6057.
Training loss falls from 0.5870 to 0.1113;
validation loss reaches its minimum at epoch 6 (0.4041)
and rises to 0.5117 at epoch 15. This is consistent with
overfitting. At the selected epoch, train/validation loss is
0.1343/0.4809. Selection intentionally uses macro-F1,
not minimum cross-entropy. The diagnostic curves are from inner training,
not from the full-training refit. Loss history is in the provenance JSON and
`mlp_loss.png` in the release attachments, so the figure is tied to the same run.

The MLP can represent nonlinear feature combinations, but the measured result does
not establish superiority over all classical models. Limitations include overfit,
more parameters, lower interpretability and no word-order modeling. Class weighting
in LR improves minority recall at a cost to accuracy; discuss both macro and
per-class metrics. Single split/seed results are not statistical superiority claims.

## Exact report/demo handoff

Use only the model hashes in `models/release_manifest.json` under **v0.2.0-rc2**.
`docs/M3_RELEASE.json` records all five model hashes, input hashes, source hashes,
settings, full loss history, metrics, timing and runtime versions. Raw reviews and
split IDs are excluded. Model binaries, report-only loss PNG and provenance are
published as a new prerelease, without replacing rc1.

Run/rebuild instructions: [M3 training](M3_TRAINING.md). Downloads use the immutable
release assets plus hash verification; a rerun may have different serialization
bytes/timings, so cut a new release rather than replacing approved artifacts.

```bash
MODELS_VERSION_TAG=v0.2.0-rc2 python -m streamlit run app.py
```

Release mode lists ONLY the five verified report models, ignoring unrelated old
local joblib files. A legacy release tag is rejected with instructions to update
the setting. No-tag local mode still supports development model discovery.
Both local and release inference now apply the SAME HTML/entity/whitespace/lowercase
cleaner as data preparation, then reject inputs empty after cleaning. Models expect
cleaned Text; Summary and rating are not features.

## Hosted main status

**Latest verification: December 6, 2026 (EST)** after
[PR #38](https://github.com/its-spark-dev/amazon-review-sentiment-ai/pull/38)
merged into main at `3d92aea`. The inactive app was woken; this was not a full
management-panel Reboot. Separate Chromium automation checked the deployed main
app, including its embedded application frame. Staging was not reverified.

| Hosted checks | Count | Result |
| --- | ---: | --- |
| Five models × three sample inputs × three rounds | 45 | All immediate model-switch submissions passed; visible labels, displayed probabilities and three-class breakdowns matched committed rc2 sample outcomes |

Each check selected a model and immediately clicked Analyze without waiting for
prefetch. It waited for the server-confirmed result-slot transition and checked
that the label, probability and chart were visible, rather than merely present
in a hidden buffer. The default remained `tfidf_lr`, the rc2 recommendation and
uncalibrated-probability explanation were visible, and no app/browser exceptions
were observed. These auxiliary observations are not included in the 45 count.

PR #38 preserves an Analyze request across watcher reruns. Its deterministic
synthetic regressions interrupt model loading and rendering and inject a queued
watcher report in Chromium. The hosted checks complement those regressions; 45
successful trials alone do not prove the absence of every possible race.

All six [post-merge main CI checks](https://github.com/its-spark-dev/amazon-review-sentiment-ai/actions/runs/47629144467)
passed: **243 tests passed, one optional artifact-dependent test skipped**
(161 unit, 57 integration, 25 browser). The rc2 model hashes, nine published
release assets and runtime dependency files remained unchanged. No retraining
or new held-out model evaluation was performed.

![TF-IDF NB negative result immediately after a model switch](assets/model-switch-result.png)

*Figure: December 6 main app, TF-IDF NB predicting Negative at 80.7% for the
negative sample, with visible chart and probability explanation. The table below
retains expected rc2 sample outcomes. Historical November 29 guard screenshots
and broader guard/recovery checks remain separate from this 45-submit protocol.*

### Previous main serving verification (November 29)

**Verification: November 29, 2026 (EST)** on main `f4a55db`, after
PRs #32–33 and a full **Manage app → Reboot app**. The app was initially asleep;
the management panel identified `main/app.py`. The rebuild log showed Python
3.11.18 and the pinned direct runtime packages. The app returned with five models,
`tfidf_lr` initially selected, and the pre-Analyze input-transmission notice.
Staging was not rebooted or reverified.

| Hosted checks | Count | Result |
| --- | ---: | --- |
| Three sample buttons × five models | 15 | Labels and displayed predicted-class probabilities matched frozen rc2 outputs |
| One ordinary typed review × five models | 5 | Live predictions matched frozen local rc2 outputs |
| Four invalid inputs × five models | 20 | Blank, markup-only, emoji-only and unseen-token/Korean text rejected; no result label/probability shown |
| Valid Positive sample after rejection × five models | 5 | Predictions recovered with the expected label/probability |
| **Total** | **45** | **All passed** |

The ordinary input was synthetic: “The food tastes good, but delivery was
disappointing and the package arrived damaged.” The invalid probes were an empty
string, `<br> &nbsp;`, `🍪🍪🍪`, and `quuxzzblorb 이 음식은 맛있어요`.
Expected values below come from approved local rc2 artifacts. Entries are the
predicted label and its displayed probability, not accuracy or calibrated confidence.

| Model | Positive sample | Neutral sample | Negative sample | Ordinary input |
| --- | --- | --- | --- | --- |
| BoW LR | Positive 98.9% | Neutral 40.8% | Negative 99.6% | Negative 51.1% |
| BoW NB | Positive 99.7% | Neutral 91.4% | Negative 100.0% | Negative 81.1% |
| TF-IDF LR | Positive 98.6% | Neutral 90.6% | Negative 99.6% | Neutral 50.5% |
| TF-IDF MLP | Positive 100.0% | Neutral 80.8% | Negative 99.9% | Negative 58.0% |
| TF-IDF NB | Positive 97.3% | Positive 61.7% | Negative 80.7% | Positive 52.3% |

Sample names describe the demonstration inputs, not a guarantee of the predicted
class: TF-IDF NB predicts Positive for the Neutral sample. The exact sample texts
are in [samples.py](../samples.py). The 45 count excludes auxiliary observations
of default selection/notices and the final reset to TF-IDF LR, avoiding double
counting. The final screen showed Positive at 98.6%.

The three-class probability chart rendered, model switching worked, and the
probability explanation was visible. No result-missing episode was observed in
this run; this does not rule out the rare event recorded in the
[performance report](perf/INSTANT_RESULTS.md#model-switch-submit-race-reproduced-and-fixed). This was a functional
serving check, not a latency benchmark or new held-out model evaluation. No
training, artifact replacement, runtime-pin change or model-selection change
was performed. The vocabulary guard is not language or out-of-domain detection.

Historical November 29 screenshots: [TF-IDF LR result](assets/demo.jpg) and
[zero-feature guard](assets/input-guard.jpg), captured from the running main app
on November 29. Only main was checked; these captures are not an uptime guarantee.

### Previous main serving verification (November 24)

**Verification: November 24, 2026 (EST)** after
[PR #23](https://github.com/its-spark-dev/amazon-review-sentiment-ai/pull/23)
merged into main at `9a29272`. The app was fully rebooted: automatic code refresh
had shown the new UI while retaining the previous zero-feature inference
behavior; the reboot resolved that observed mismatch. No model tag, weights,
training settings or reported test results changed.

| Hosted check | November 24 result |
| --- | --- |
| New-session default | `tfidf_lr`, with the rc2 recommendation visible |
| Probability display | Predicted-class probability, one decimal, explicit uncalibrated-estimate explanation |
| Positive/negative probes | 10 passed: two synthetic reviews per model; labels and displayed probabilities match canonical local rc2 |
| Zero-feature input | 15 passed: emoji-only, Korean and unseen-token probes for each of five models; no label/probability displayed |
| Recovery after rejection | Five passed: a recognized review produces a result again for each model |
| Existing validation | Empty and HTML/whitespace-only input rejection passed |

The check covered model switching across all five pipelines. The vocabulary
guard does not establish language detection, out-of-domain detection or calibrated
uncertainty. These are serving checks, not new held-out performance estimates.
The underlying artifacts remain `v0.2.0-rc2`, served on Python 3.11.18.

At that verification, public screenshots showed: [TF-IDF LR prediction](assets/demo.jpg) and
[zero-feature input guard](assets/input-guard.jpg). The prediction example shows
98.6% Positive probability, with the explicit reliability limitation. Those November 24 captures have since been replaced above. The detailed
synthetic check log remains local at `outputs/m3/main-serving-fix/validation.json`;
it is not required to run the app. Main's post-merge CI passed all six jobs.

### Initial main deployment (November 23)

The [main app](https://amazon-sentiment-ai.streamlit.app/) was deployed from
`main` after [PR #19](https://github.com/its-spark-dev/amazon-review-sentiment-ai/pull/19)
passed all six CI checks and merged at `216720c`. Its runtime is Python 3.11.18,
with the pinned root `requirements.txt` and `MODELS_VERSION_TAG="v0.2.0-rc2"`.
The separate staging deployment was retained.

After a full reboot, 14 hosted checks passed on November 23, 2026 (EST;
verification log timestamp: November 24, 00:22 UTC). Each of the five models
produced the expected positive/negative labels and displayed probabilities
matching staging and the canonical local rc2 models. HTML/plain-text parity,
markup-only rejection, and empty-input rejection also passed. A screenshot of
the main app's TF-IDF LR positive prediction and the verification log were saved
locally at that time; the current public captures above supersede that screenshot.
These synthetic checks validate deployment and
inference behavior, not new held-out performance results or retraining.

## Hosted staging status

The [staging app](https://amazon-sentiment-ai-preview.streamlit.app/) was verified
on November 23, 2026 after setting `MODELS_VERSION_TAG="v0.2.0-rc2"` and fully
rebooting the Streamlit Community Cloud app. It serves the `staging` branch.
All five models passed positive/negative synthetic checks with displayed
probabilities matching the canonical local models. HTML/plain-text parity,
markup-only rejection and empty-input rejection also passed: 14 hosted checks
in total. These are app checks, not additional performance measurements.

The cloud runtime is Python 3.14; this report's training environment is Python
3.11 as recorded in the provenance JSON. The hosted checks do not establish
equivalent training behavior across Python versions. Two screenshots of the live
app were captured locally: TF-IDF LR predicting Positive and TF-IDF MLP predicting
Negative. Screenshots and validation logs are not committed.

The team must still include those screenshots in the 4–6 page PDF and confirm
individual progress logs and submission. Main deployment verification is complete
as recorded above; final PDF submission is not confirmed. AI assisted
implementation and these draft notes; final
interpretation and report writing should be checked and owned by the team.
