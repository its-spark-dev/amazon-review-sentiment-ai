# Final presentation and stakeholder Q&A

Group Psi completed its CSE 3521 Autumn 2026 presentation at The Ohio State
University. Completion and the exchange below were confirmed by Sang Park;
this record was added on December 6, 2026.

## Presentation materials

- [Presentation PDF — corrected portfolio edition](presentation/group-psi-final-presentation.pdf)
- [Editable corrected deck](https://docs.google.com/presentation/d/19ya9Zs_aHt2HCvjDr7SMKoltmrPV64pJUjH90nOY0OY/edit)
- [Historical deck used in class](https://docs.google.com/presentation/d/1gCDU1IIYyeyI7hPIZPfO9eBdOmqZavSaDyqI_6gui0s/edit)

The 10-slide PDF is a post-presentation portfolio edition, not an exact copy of
the slides shown in class. It corrects the BoW/IDF terminology, identifies TF-IDF
LR as the highest test macro-recall model, restores validation Macro-F1 as the
selection criterion, and specifies TF-IDF NB for the zero-Neutral-recall result.
It also refines layout and includes the existing rc2 loss curve and the dated
November 29 main-app screenshot. Model scores and artifacts are unchanged.
Team portraits, names and roles are retained from the team's deck.

The export was reviewed slide by slide. Its 116 native text elements were
matched to the exported PDF text bounds, with no text-frame overflow detected;
image aspect ratios and all comparison-table values were checked. This is a
presentation-layout check, not a new model experiment or hosted-app test.

PDF SHA-256: `9185a1e283f3dadc46295b9d2a77b2240d59231b11d63b3a488a2304dcc21080`

## Sang's stakeholder Q&A

**Presentation highlight: Sang Park's "Play of the Game" moment.** Sang connected
class-specific evaluation results to a business decision: the value of catching
more customer concerns depends on the cost of the additional false alarms.

### The audience question

Lea, an industry guest from JPMorgan Chase, asked to revisit slide 6's model
comparison. The question below is a **paraphrase** of the exchange supplied by
Sang:

> How would you explain TF-IDF Logistic Regression's higher macro recall but
> lower overall accuracy to a business stakeholder?

### Sang's answer

The following is Sang's spoken answer, **quoted as supplied by Sang**:

> I think it depends on the business goal. Our TF-IDF Logistic Regression model
> is better at detecting negative and neutral reviews, but it also makes more
> mistakes on positive reviews. So, if a business wants to catch more customer
> concerns, this trade-off could be useful, even with lower overall accuracy.

The answer demonstrated Sang's ability to communicate model-selection trade-offs
in stakeholder terms and explain the cost of prioritizing one class of errors.

### The rc2 evidence behind the answer

Here, "better at detecting" refers to **recall**, specifically compared with the
TF-IDF MLP. It is not a claim that LR has the highest precision or is best for
every business use.

| Fixed-test metric | TF-IDF LR | TF-IDF MLP |
| --- | ---: | ---: |
| Accuracy | 76.93% | 84.01% |
| Macro recall | 0.6838 | 0.5828 |
| Negative recall | 70.25% | 61.01% |
| Neutral recall | 54.52% | 19.21% |
| Positive recall | 80.36% | 94.61% |
| Neutral precision | 24.05% | 34.26% |

Source: the frozen [rc2 provenance](M3_RELEASE.json) and
[full model comparison](M3_RESULTS.md#held-out-comparison-from-the-canonical-run).
Positive reviews make up about 78% of the shared 9,255-review test set, so missing
fewer Positive reviews can dominate overall accuracy. LR recovers more Negative
and Neutral cases, while misclassifying more Positive cases. Its low Neutral
precision also matters when deciding whether a flag warrants follow-up.

### Post-presentation reflection

This is an **expanded interpretation written after the presentation**, not an
additional spoken quotation or a measured business outcome. Concern-screening
workflows could favor higher recall when missed concerns are expensive, but
extra false alarms consume review time and can trigger unnecessary follow-up.
The choice requires explicit error costs and validation on representative
operational data; no business benefit or ROI was measured in this project.

The original recommendation remains TF-IDF LR (`C=0.5`, balanced class weights),
selected by **validation Macro-F1 of 0.6170** before final test evaluation. The
Q&A explains that choice; it does not replace the selection criterion with test
macro recall or a new business objective. The test was already inspected in M2,
and this single-split comparison does not establish statistical superiority.
See the [model card](MODEL_CARD.md) and [frozen error analysis](M4_ERROR_ANALYSIS.md)
for the broader limitations.

Sang describes this exchange as his presentation "Play of the Game": a concise,
evidence-based explanation of why the business objective matters.
