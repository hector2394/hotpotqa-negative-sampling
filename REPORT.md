# Two randomly chosen negatives beat the two hardest on bridge questions

*27 December 2026 · [Protocol](PROTOCOL.md) · [Data and code](README.md) · [Per-question rankings](results/fresh-ranks.csv)*

**When the training budget permits two negatives per question, sample them uniformly.** In this experiment a small reranker recovered both annotated paragraphs in its first five results on **76.70%** of 3,535 fresh bridge questions with uniform sampling and **71.88%** with hard sampling. The same choice won in all five matched runs. Training against all eight negatives reached 78.15% with 2.5 times as many training pairs.

The [prediction](PROTOCOL.md) was that the negatives most likely to outrank a correct passage would be the most useful to train against. The results went the other way.

![Coverage on fresh bridge questions and paired hard-minus-uniform differences across seeds](results/bridge.png)

## What changed in training

Each [HotpotQA](https://aclanthology.org/D18-1259/) question has ten supplied paragraphs. Two carry supporting annotations. A **negative** here means one of the eight unannotated passages. It may still be useful. Bridge questions link entities across passages, such as a football club, the town where it plays and the borough containing that town.

Earlier [research on negative selection](https://research.google/pubs/multi-stage-training-with-improved-negative-contrast-for-neural-passage-retrieval/) studied dual encoders. This experiment uses a model that reads the question and one paragraph together.

All fits started from the same [TinyBERT cross-encoder](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2). For each question, one recipe chose the two unannotated paragraphs that the frozen model scored highest. The other sampled two without replacement. Both retained the same two annotated paragraphs and kept their choices fixed for all three epochs.

The [loss](net.py) encourages each annotated passage to outrank each selected negative. That gives four comparisons per question for either two-negative recipe. The [training loop](train.py) updated all 4,386,049 parameters for 1,536 AdamW steps per fit. Within each seed, the two runs matched initialization, order, batch size, learning rate, dropout schedule and number of updates. A separate generator selected the uniform negatives. All models ranked the full ten paragraphs at evaluation.

The [saved selections](results/selections.csv) confirm that the intervention changed difficulty. Among the eight eligible negatives, the mean frozen rank of the chosen paragraphs was 1.50 for hard sampling and 4.51 for uniform sampling across seeds. Lower ranks mean higher frozen scores.

## Where the prediction failed

The main metric, **both@5**, requires both annotated paragraphs in the first five results. The pilot came close to perfect coverage on comparison questions, so the protocol specified bridge questions as the primary test. The other columns describe how sensitive the outcome was to the question mix.

| Method | Bridge · 3,535 | Comparison · 561 | All · 4,096 |
| --- | ---: | ---: | ---: |
| BM25 | 72.76% | 72.19% | 72.68% |
| Frozen TinyBERT | 62.55% | 85.20% | 65.65% |
| Two uniform | **76.70%** | 98.82% | 79.73% |
| Two hard | 71.88% | **99.93%** | 75.72% |
| All eight | 78.15% | 99.00% | 81.01% |

Hard sampling beat BM25 when all questions were pooled, yet trailed BM25 on bridge questions in every seed. It was strongest on comparisons. A single overall number would hide that distinction.

| Seed | Uniform successes | Hard successes | Only uniform succeeded | Only hard succeeded |
| --- | ---: | ---: | ---: | ---: |
| 17 | 2,709 | 2,540 | 281 | 112 |
| 43 | 2,714 | 2,560 | 287 | 133 |
| 101 | 2,707 | 2,530 | 304 | 127 |
| 137 | 2,721 | 2,524 | 315 | 118 |
| 251 | 2,705 | 2,550 | 265 | 110 |

The [paired analysis](estimates.py) subtracts each question's uniform outcome from its hard outcome and averages over matched seeds. It resamples whole questions 20,000 times. **Hard minus uniform was −4.82 percentage points** (95% percentile interval −5.77 to −3.85). Resampling seed pairs as well gave −5.91 to −3.75. Five seeds still give a limited picture of training variability.

The [decision rule](PROTOCOL.md#primary-analysis-and-decision) required a mean advantage of at least two points, an interval excluding zero in that direction and wins in at least four of five seeds. Uniform passed. The all-eight result is a separate comparison at higher training cost.

A [clean rebuild](README.md#what-was-rerun) of the seed-17 pair on the same hardware produced byte-identical model weights and development scores.

## When the metric misses something

Two development questions illustrate the first win in each direction for seed 17.

- **Row 22, uniform wins.** Both rankers put Garston Ladies FC second. The club paragraph identifies Bushey, and the Bushey paragraph supplies its borough. Uniform ranked that second paragraph fifth. Hard put it sixth, behind another railway station entry. The five-result cutoff removed a useful fact.
- **Row 28, hard wins.** Both models put the tomb entry first. It names Biloxi, Mississippi, the requested city and state. Hard also put the annotated estate entry fifth. Uniform ranked it seventh. Only hard got credit even though the retained text already supplied the location.

A [review with the model names hidden](DEV-REVIEW.md) checked eight losses in each direction. The automated review judged that three of the eight uniform losses and none of the eight hard losses still contained the needed facts. Two were uncertain, one per direction. The [judgments](results/development-review.json) are a small, deliberately balanced sample. They do not change the measured scores.

In a separate [training review](results/review.json), an automated review examined 36 distinct candidate negatives from ten questions without seeing which method selected them. Five supplied an alternative source for a relevant fact, including a different season's cast description that identified the same actor. Four more were uncertain. This shows how the labels can mislead a training objective. It does not explain the size or cause of the gap.

## Did the models follow the question?

On 768 development examples, each model also ranked the same paragraphs after receiving another question of the same type. The original targets stayed fixed. These five rotations probe sensitivity to the question. The old labels may be irrelevant to the replacement.

| Model · seed 17 where trained | Original | Mean after replacement | Range across rotations |
| --- | ---: | ---: | ---: |
| Frozen | 67.71% | 29.48% | 27.47%–32.94% |
| Uniform | 81.25% | 47.71% | 46.22%–49.09% |
| Hard | 76.17% | 43.54% | 42.71%–44.53% |
| All eight | 82.16% | 47.68% | 47.01%–49.48% |

A random ordering would recover both targets 22.22% of the time. The [rotation results](results/rotations.csv) suggest that clues in the candidate lists survive without the right question. This matters given earlier evidence of [shortcuts in HotpotQA](https://aclanthology.org/P19-1262/). Hard sampling scored lower on both the original and replaced questions. Its lower replacement score alone gives little reason to infer better reasoning.

![Training losses and development coverage across three epochs and five seeds](results/learning.png)

## Cost and scope

Each two-negative fit processed 49,152 question–passage pairs during training versus 122,880 with all eight. Mining added a shared frozen scoring pass over 40,960 training pairs, taking 204 seconds. The 15 [fits and their development checks](results/training.json) took 108.4 minutes in total on a shared RTX 4060 Ti. Peak PyTorch allocation reached 429 MiB. Timing varied substantially across runs.

After 24 warmups the [benchmark](results/timings.csv) timed the same 256 development requests, one at a time. Batched p95 was 25.63 ms for uniform, 28.14 ms for hard and 25.67 ms for all eight. All met the exercise's 50 ms target during this run. Timing covered text preparation through sorting, excluding retrieval, networking and answer generation.

Because the earlier pilot showed large timing swings, a [supplementary timing check](timing-check/summary.json) repeated the workload in three more warmed passes. Uniform p95 ranged from 11.63 to 17.58 ms. Across the original and additional passes, all 5,120 timed rankings matched the saved orderings. These are repeated measurements on the same shared workstation. Small latency differences between recipes cannot support a production choice.

The [data manifest](results/manifest.json) records 4,096 training rows, 768 development rows and a fresh internal test drawn from the distractor training files. The [split code](data.py) excluded overlap with all 6,912 pilot examples, including its earlier audit, when constructing the fresh sample. No normalized candidate title, full paragraph, ID or collection of question words appeared twice, even if the question words were reordered. This favors rarer sources. Shared topics can make the intervals too narrow. Pretraining overlap remains unknown. Official validation and test sets were unused. The result concerns ranking inside curated lists. It cannot establish better answers or more reliable agents.

The [local plan](PROTOCOL.md) preceded training. The supplementary development review followed the training-label review. The extra timing passes followed the main benchmark. Neither changed the test decision. See the [reproduction guide and attribution](README.md#data-attribution-and-scope).
