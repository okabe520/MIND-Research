# Reference resource specification

| Component | Available information and timing |
| --- | --- |
| Task data | Official MIND-small Train, its supplied click histories, news metadata and eligible labelled exposure/click records before evaluation. Small Dev provides the original candidate items, current exposure context and supplied histories. Its target clicks are read by the evaluator. |
| UniTRec | BART-base general-purpose initialization. Author Train split 154,465 fitting and 2,500 internal validation impressions. Two fixed epochs and best on internal AvgMetric, Epoch 2. The complete Dev replay uses a fixed checkpoint. |
| GBDT | November 9–13 labelled MIND-small source logs. November 9 initializes statistics. November 10–13 create 4,096,486 labelled candidate training rows. For each training day, item priors use earlier closed days. Both item-level features freeze at November 13 close. |
| Four features | Smoothed article CTR (clicks + 20 × pooled historical CTR) / (exposures + 20), raw cumulative exposures, category frequency and parent-scoped subcategory frequency from the supplied history. The latter two are fractions of history length with zero for empty history. |
| History | GBDT fit uses the last 50 clicks. The scored reference uses full supplied history for the tree pathway. UniTRec uses the author's packed token limits. The released standalone baseline with 50-click evaluation is a separate comparator. |
| Fusion | Original BART logits remain fixed. Each impression standardizes the sum of two UniTRec scores and the tree logit separately. Add 0.20 times the tree z-score. The reference fit uses the archived GBDT seed. The coefficient was selected from 476 November 14 impressions drawn from the neural internal holdout. |
| Prior examination use | Official Dev was previously used to discover the useful method family and explore 0.30. The later fixed 0.20 coefficient uses the internal slice. Formal benchmark scores are conditional on the documented design and same-day retrospective evaluation. Apply the same disclosure to competitors. |
| Allowed variation | Fields in official Small (title, abstract, category, supplied entities, eligible closed-window counts), architectural design, general-purpose pretrained language representations, negative sampling, optimizer, hardware, input caps and sources of nondeterminism. |
| Separate resource regime | MIND-large task pretraining, external behavior supervision, task-specific generated corpora, external graph facts beyond the supplied Small resources, runtime industry click logs, same-examination feedback, future observations and direct Dev targets during fitting. External provenance is tracked independently of exam identity. |

The appropriate same-resources claim is equality of **eligible resource access**. Each method chooses its input fields. Different general-purpose backbones are recorded explicitly. A resources difference never substitutes for checking the exam or metrics. Where both examination and canonical metrics are unresolved, Class D takes precedence over B even when additional external task resources are documented.

`Executed UniTRec config` · `Author training/validation audit` · `Day-forward GBDT features` · `Coefficient-selection record` · `Experimental chronology`
