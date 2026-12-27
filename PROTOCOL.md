# Do hard training negatives help a small reranker?

Local analysis plan, 27 December 2026 in Madrid. Written before mining any training negatives, fine-tuning or scoring the new test questions. The earlier, separate pilot motivated the question. This is a local commitment without external registration. Exact settings live in [experiment.json](experiment.json).

## Prediction and target population

A frozen ranker sometimes assigns high scores to unannotated passages. Training it to correct those mistakes might help it recover a second supporting paragraph. I expect choosing its two highest-scoring unannotated passages to increase coverage of both annotated paragraphs in the first five results by at least two percentage points over choosing two uniformly. A competing explanation is that the high scorers contain useful but unlabeled evidence or that concentrating on them gives too little variety.

The primary population is **bridge questions** in the fresh sample. They link entities across passages. The earlier pilot was near the ceiling on comparison questions and retained high coverage on those even with a mismatched question. Report all fresh questions and the comparison subset descriptively. This is a ranking experiment within supplied lists. It cannot establish multi-hop reasoning, factual sufficiency, complete open-corpus retrieval or improved answers.

## Data boundary

Use the pinned HotpotQA distractor training files and MS MARCO TinyBERT L2 v2 in [fetch.py](fetch.py). The original 4,096 training questions and 768 development questions retain their roles. All 2,048 questions from the prior audit are excluded. Never read their predictions. The official validation and test sets remain unused.

Continue the original shuffled scan after the 13,527 rows examined in the pilot. Take the next 4,096 eligible questions. Reject overlap with any past split and within this new split by ID, normalized question words in any order, normalized candidate title or normalized full paragraph. Include distractors. Require ten candidates, two annotated titles and valid sentence references. Fix ties by the existing label-independent ordering. No answer text is loaded. These exclusions bias the sample toward less repeated sources. They cannot exclude every related topic, paraphrase or pretraining exposure.

Record split fingerprints and counts before fitting. Only integrity and eligibility checks use new test data until the run is locked. Do not select a seed or change the analysis on the basis of test performance.

## Matched intervention

- Score the ten candidates of each training question once with the frozen model. Among the eight unannotated passages, take the highest two for **hard**. Break exact ties in candidate order.
- In **uniform**, sample two distinct unannotated passages from all eight using a separate generator keyed by seed and question ID. They may overlap with the hard pair. Freeze both choices across epochs. Keep both annotated passages first, then the selected negatives in original candidate order. The model scores each pair separately.
- The **all** arm uses all eight unannotated passages as a secondary reference. It spends more compute. Also report BM25 and frozen TinyBERT for context on the same lists. These comparisons do not redefine the primary contrast.
- For each of five seeds use the same pretrained weights, question order, training randomness at initialization, optimizer and update count across arms. For hard and uniform the tensor shapes and dropout schedule also match. Each training question has four positive-negative comparisons in these two arms and sixteen in the all arm. Average softplus(negative score − positive score) within question, then over questions.
- Fine-tune the full model for three epochs. Eight questions per update, two equal microbatches with gradients averaged before clipping. Use AdamW, a peak learning rate of 0.00003, 10% linear warmup rounded down and linear decay. Use the final checkpoint regardless of development results. No tuning. Rank all ten candidates at evaluation.

## Primary analysis and decision

For each question, success means **both annotated paragraphs rank at most fifth**. Subtract the uniform indicator from the hard indicator for each matched seed, then average the five differences for that question. The estimate is the mean across fresh bridge questions. Report a two-sided 95% percentile interval by resampling these question-level differences with replacement 20,000 times. All labels, methods and seeds of a question move together. The interval conditions on the fitted checkpoints and assumes sufficiently independent questions. Report each seed, wins and losses and seed spread separately. As a sensitivity analysis, resample matched seed pairs as well as questions. Five seeds cannot pin down the training distribution.

Prefer hard sampling under a two-negative budget only if the estimated gain is at least 2 percentage points, the question interval lies above zero and at least four of five paired seeds improve. Apply the symmetric rule for evidence favoring uniform. Otherwise call the comparison inconclusive and keep uniform as the cheaper default under this budget. The threshold is a practical choice for this exercise. No deployment decision follows from this comparison.

## Checks and secondary measurements

1. Save training losses, gradient norms, full-list development coverage, checkpoint fingerprints, elapsed time, memory and the frozen scoring cost. Report input-pair counts separately from wall time. Check that the selected negatives have the intended ranks and never include the positives.
2. On ten deterministically sampled training questions, inspect the union of hard and seed-17 uniform negatives with selection arms hidden. Use three labels. A passage that directly provides an alternative for a required fact is an alternative. A related passage for which support is unresolved is uncertain. Otherwise record no apparent alternative. Keep a reason for each judgment. This automated review has no human adjudication. It cannot estimate a population false-negative rate. Do not revise training labels.
3. On the same 768 development lists compare real questions to five within-type rotations by 1, 17, 53, 89 and 113 positions with fixed original targets. Use seed 17 for every arm and include frozen TinyBERT. Report mean and range over rotations and the original-minus-rotated gap. No donor equals the original. The old annotations do not answer the new question. A smaller rotated score alone does not establish better reasoning.
4. After 24 warmups time the next 256 development queries, one at a time, ten candidates in one batch, rotating the order of the five methods. Use seed 17 for trained models. Include preprocessing through synchronization and sorting. Exclude candidate retrieval, model loading and answer generation. Check top-five agreement against saved development ranks. Report median, p95 and throughput. Keep the prior 50 ms local target separate from the training question.
5. On development questions report the first bridge win and first loss for seed 17 in fixed row order when available. Describe the affected passages without inferring the model's internal mechanism. Record any departures from this plan and retain negative findings.
