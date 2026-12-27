# Which paragraphs should a small reranker train against?

A retrieval system may return a useful paragraph and still omit a second fact. In this experiment a TinyBERT cross-encoder ranks ten supplied paragraphs for each HotpotQA question. Training uses either the two unannotated passages it initially scores highest, two chosen uniformly or all eight.

**The two uniformly sampled negatives won in all five matched runs** on 3,535 fresh bridge questions. The mean advantage was 4.82 percentage points. The all-eight reference had the highest coverage and used 2.5 times as many training pairs.

[Read the findings](REPORT.md) · [Study protocol](PROTOCOL.md) · [Inspect the paired ranks](results/fresh-ranks.csv)

![Coverage and paired differences for the five matched training runs](results/bridge.png)

## Check the result without a GPU

Run these checks from the project directory with Python 3.11 or newer. They use the standard library to verify file fingerprints, training budgets, sampling choices, rank counts, label reviews, timings and the decision given the saved interval. The second command verifies the three extra timing passes.

```powershell
python verify.py
python timing_check.py
```

With NumPy 2.3.5 installed, recompute the 20,000 paired resamples and compare the entire summary to the saved one.

```powershell
python estimates.py
```

The [question-level tables](results/) use original dataset IDs. Each pair of rank columns follows the same two annotated paragraphs across methods, in deterministic candidate order. Positions in those tables start at one. Candidate indices in [the negative selections](results/selections.csv) start at zero. Each row there contains ten frozen scores and the chosen training positions. Only training data is used for mining.

The protocol and development review received editorial changes after the experiment. [The revision record](documentation-revisions.json) preserves their original sealed checksums and current document checksums. Verification checks the current documents against that record. Fresh reproductions seal the current documents directly. Resuming or re-exporting old run directories requires their original source checkout.

## What was rerun

A clean extraction of the source and results package, with only the eight pinned input files restored, rebuilt the split manifest, frozen training scores and negative selections. The two seed-17 sampling arms were retrained from the original weights on the same machine. Both checkpoints and both development score arrays matched byte for byte. The [12 recorded comparisons](replication/seed17.json) also include training order and final random-generator fingerprints. The other 13 fits were checked against their saved output and metadata. No fresh test question was rescored during this check.

## Reproduce training

The recorded configuration targets Windows, CPython 3.12 and a CUDA-capable NVIDIA GPU. Use a fresh project copy and preserve the original results. Setup downloads a multi-gigabyte PyTorch package and about 350 MB of pinned input files. The model runs locally. No paid model service is used.

```powershell
uv venv --python 3.12 .venv
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py --torch-backend cu128 -r requirements-windows-cu128.txt
uv pip check --python $py
& $py fetch.py
& $py data.py
& $py -m pytest -q
& $py train.py --device cuda --smoke
& $py train.py --device cuda
& $py controls.py
& $py evaluate.py
& $py export.py --output runs/replication
& $py verify.py --results runs/replication
& $py estimates.py --results runs/replication
& $py check_local.py --results runs/replication
& $py figures.py --results runs/replication
& $py timing_check.py --results runs/replication --record runs/replication-timing
```

- [Data preparation](data.py) first rebuilds the exact source exclusions from the pilot, then reserves a fresh sample. The earlier evaluation rows serve only to exclude overlap. Hardware and library differences can affect predictions or timings.
- [Selection](selection.py) uses a separate random generator for each training question and seed. [Training](train.py) starts each fit from the same pretrained weights. The smoke command repeats one training batch and discards its weights. Repeating the full training command resumes verified, completed fits before the test starts. An interrupted fit restarts from its initial weights.
- [Development controls](controls.py) compare timed requests and replace questions while preserving the original labels. [Evaluation](evaluate.py) seals the sources and checkpoints before scoring any new test examples. Use `--resume` only for an interrupted evaluation with unchanged inputs. A completed evaluation cannot be overwritten by this command.
- [Export](export.py) writes to an empty folder. [Local checks](check_local.py) require the original split files and scores. The portable tables support independent arithmetic checks without them. The 15 checkpoints, full text and intermediate arrays stay outside the distribution.
- The last command is a separate sensitivity check. It repeats the development benchmark three times in a fresh process with the same checkpoints, question order and warmups. It leaves the original results intact.
- A replication on these same questions checks reproducibility. Use a new source-disjoint sample to test a change inspired by these findings.

## Inspect the qualitative judgments

An automated review examined unannotated training passages before revealing which sampling methods selected them. A second [development review](DEV-REVIEW.md) examines disagreements. These are exploratory judgments from one automated review without human adjudication. Readers can disagree without changing the primary automatic score.

To do a separate review, run these commands after training. They show full passages from the locally prepared data without the method names. Save judgments before looking up the included [training decisions](results/ratings.csv) or [development decisions](results/development-ratings.csv).

```powershell
& $py review.py --selections runs/main/selections.csv
& $py dev_review.py
```

The export command omits qualitative judgments by default. It accepts `--ratings` and `--development-ratings` for files with columns `tag,judgment,reason`. Use the included ratings only with the original, identical candidate assignments. The frozen experiment is fully verifiable without repeating subjective judgments.

## Data, attribution and scope

- Yang et al., [HotpotQA, EMNLP 2018](https://aclanthology.org/D18-1259/). The [authors](https://hotpotqa.github.io/) release the data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The study filters and reorders the [distractor training split](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) and adds predictions, selections and derived measurements. The derived data tables retain the same terms. Preserve this attribution when redistributing them.
- [MS MARCO TinyBERT L2 v2](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2) supplies the frozen model and initial weights. [Pinned files and checksums](fetch.py) identify both sources. The archive excludes weights and raw passages.
