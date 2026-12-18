# Adding classes to a frozen classifier with deterministic head patches

Status: draft protocol, 2026-12-17. Nothing here has been run. Lock every open choice in [Decisions to lock](#decisions-to-lock) before extracting validation features.

## Question

Can a frozen image encoder learn a new class through an append-only head patch that is selected by gradient-free population search, replays byte for byte, and leaves the existing classes' predictions measurably intact?

The user-facing goal is to build an elephant versus horse classifier without training the encoder, then add classes one at a time.

Theta-200M is not part of this study. It encodes and decodes existing weights and has no task input ([`core/decoder.py`](../core/decoder.py)). Latent search also trailed weight-space search in the [five-seed comparison](rsi/CIFAR10-2001.md).

## Prior work and what may be new

Most of this setting is already known:

- **Class rows from text.** [CLIP](https://arxiv.org/html/2103.00020#S3.SS1.SSS4) builds a zero-shot head from prompt embeddings. [`experiments/vision.py`](../experiments/vision.py) already does this for SigLIP 2.
- **New classes from frozen-feature prototypes.** In [SimpleCIL](https://arxiv.org/abs/2303.07338), each new class row is the mean embedding of that class. With the backbone frozen this beats many class-incremental methods. [RanPAC](https://arxiv.org/abs/2307.02251) adds a frozen random projection and decorrelated prototypes. Neither forgets, because the backbone does not change.
- **Gradient-free new rows with forgetting measured.** [Islam (2026)](https://arxiv.org/abs/2611.28105) has a coding agent write programs that append new class rows to a frozen DINOv3 detection head. It reports a 1.0 point mean loss on the 80 COCO classes and compares against class-mean and shrinkage LDA baselines given the same labels. Its search is a single agent rather than a population, and the paper does not establish determinism.

- **Training-free calibrated prototypes.** [HyCal](https://arxiv.org/abs/2604.15678) (CVPR 2026) keeps both CLIP encoders frozen. For each new class it stores a mean, a regularized inverse covariance and a sample count, then scores by cosine and Mahalanobis distance. It uses no search and no gradient steps. This is the strongest training-free baseline found.
- **Frozen encoders with fitted new templates.** [TAP](https://arxiv.org/abs/2611.25478) (Nov 2026 preprint) keeps old text rows unchanged and fits only the new-class templates with Adam. It also updates a shared covariance. It reports no per-image forgetting and one class-order seed.
- **Population search on CLIP.** [Black-Box Forgetting](https://arxiv.org/abs/2411.00409) (NeurIPS 2024) uses CMA-ES on low-dimensional prompt contexts to make CLIP forget chosen classes while keeping the rest. [BBT](https://arxiv.org/abs/2201.03514) (ICML 2022) introduced CMA-ES prompt tuning for language models. Neither adds classes or edits head rows.
- **Weight patching.** [PAINT](https://arxiv.org/abs/2208.05592) (NeurIPS 2022) fine-tunes CLIP and then interpolates the weights, keeping ImageNet within one point. It needs gradient fine-tuning of the encoder, and sequential patches lose accuracy.

Literature check on 2026-12-17 (web search plus abstracts and partial full text, not an exhaustive survey) found no paper that does all of the following, so this is the **candidate contribution**:

1. Population search over appended head rows, compared at **equal validation evaluations** with training-free prototypes (SimpleCIL, HyCal-style), a gradient fit (TAP-style) and random search. Islam uses one agent. Black-Box Forgetting removes classes through prompts.
2. Byte-identical replay as a reported, tested property of each patch (SHA-256 of the patch and of the full predictions). None of the papers above reports this.
3. Per-image fixes and regressions on old classes at every sequential step, including a near neighbour (zebra after horse). HyCal and TAP report aggregate accuracy only.

This is incremental, not a new kind of method. The likely outcome is that HyCal-style prototypes match or beat population search. That is still a publishable negative result only if the comparison is matched and replayable. Keep that framing.

## Data

Use **COCO 2017 object crops**. One source contains elephant, horse, zebra, giraffe, cow, sheep and bear, so a classifier cannot separate classes by dataset of origin. ImageNet-1k was rejected as the primary source: its only horse class is common sorrel (index 339), which is too narrow for "horse".

Crop rule, fixed in advance:

- Drop crowd annotations and images that contain more than one of the seven classes.
- Take the largest instance, require both box sides of at least 32 px, and pad the box by 10% before resizing.
- Write a manifest with image id, box, class and SHA-256 of the crop.

Splits:

- **Support and validation:** `train2017`. Assign each image by SHA-256 of `"class-patch-2026|" + image_id`: the first 80% of the hash range is the support pool and the rest is validation. Halve validation the same way into a ranking part and a check part, following the [surgery protocol](SURGERY.md).
- **Test:** `val2017`, opened once after every patch is saved and the lock manifest is hashed.

SigLIP 2 pretraining used web images and may overlap COCO. Report this caveat. It affects every arm equally, so it does not bias the comparison.

## Model

Freeze the cached SigLIP 2 Giant revision `46d7129e1aa1527cc5a44d86fb35250df3abf0aa` (1,536 features). Extract image features once per crop on one device, store them in float32 with SHA-256, and run every arm on CPU in float64 from that cache.

A head is a linear map with one row and one bias per class. A patch may **append** rows and biases only. Old rows and biases must stay byte-identical, and every step asserts their hashes. Allowing old biases to change is an exploratory variant, reported separately.

## Stages

| Stage | Classes after the step | Added |
| --- | --- | --- |
| 0 | elephant, horse | both, from text only |
| 1 | + zebra | near neighbour of horse |
| 2 | + giraffe | |
| 3 | + cow, sheep | two at once |
| 4 | + bear | |

The order is fixed. Each stage starts from the previous stage's selected patch for the same arm.

## Arms

The HyCal-style arm stores per-class statistics instead of one linear row. It still appends only. Every arm sees the same support images for a given shot count `k ∈ {0, 1, 5, 16}` and support-sampling seed. When `k = 0` only the text arms apply.

| Arm | New row | Labels | Search |
| --- | --- | --- | --- |
| Text | single prompt embedding | none | none |
| Prompt ensemble | mean of the fixed templates in [`prompt_list`](../experiments/prototypes.py) | none | none |
| Prototype | normalized class mean (SimpleCIL) | `k` | none |
| Shrinkage LDA | [`class_head(..., whiten=True)`](../experiments/prototypes.py), shared covariance | `k` | none |
| HyCal-style | per-class mean, regularized inverse covariance and count, scored by cosine plus Mahalanobis ([HyCal](https://arxiv.org/abs/2604.15678)) | `k` | none |
| L-BFGS | new rows fitted by cross-entropy, following [`fit_edit`](../evolution/spatial.py) | `k` | gradient |
| Random search | same genome and evaluation budget as GA, independent samples | `k` | none |
| CMA-ES | same genome and evaluation budget as GA | `k` | population |
| **GA** | see below | `k` | population |

GA genome per new class: a mixing weight between the text row and the prototype row, a gain, a bias and a sparse residual on the 32 feature indices ranked by `rank_columns`. Use a population of 16 and 16 generations (256 evaluations), tournament selection and Gaussian mutation with a fixed scale of 0.10, the value locked in the [CIFAR-10 run](rsi/CIFAR10-2001.md). Random search and CMA-ES get the same 256 evaluations. CMA-ES is included because reviewers will ask why a GA was used instead of the optimizer from BBT and Black-Box Forgetting.

Fitness is cross-entropy on the ranking half of validation, computed over all current classes. Accept the winner only if it also lowers loss on the check half and keeps old-class validation accuracy from falling. Otherwise keep the prototype row. This veto rule matches [`_improves`](../evolution/surgery.py).

## Determinism

- Seed every random draw from one integer: GA seed, support-sampling seed and stage index.
- Run on CPU with `torch.use_deterministic_algorithms(True)`, a fixed thread count and float64 scoring.
- Save each patch as `.safetensors` with a manifest: backbone revision, feature cache hash, data manifest hash, parent patch hash, seeds, budget and selected genome.
- Patches form a chain through the parent hash. Rollback means loading the parent.
- **Replay check:** rerunning a stage from its manifest must reproduce the patch SHA-256 and the SHA-256 of the validation predictions exactly. A mismatch fails the run.

## Measurements

Each stage and arm reports:

- New-class recall and old-class accuracy on test
- Per-image fixes and regressions on old classes against the previous stage
- Macro accuracy over all current classes
- Patch size in bytes, wall time and validation evaluations used
- Replay pass or fail

**Primary contrast:** GA versus HyCal-style at `k = 5`, stage 1 (zebra), on new-class recall. GA must not lose more than 0.5 points of old-class accuracy. Compute a paired bootstrap 95% interval over test images, 5,000 draws, seed 20261217, with support seeds 1–5 kept together in each draw.

**Secondary contrasts:** GA versus random search (does selection matter?), GA versus CMA-ES (does the population optimizer matter?), GA versus Prototype, and GA versus L-BFGS (does avoiding gradients cost accuracy?). An expected outcome is that L-BFGS matches or beats GA. Report that result plainly.

**Negative result:** if the primary interval includes zero or favours HyCal-style, the conclusion is that calibrated class statistics are enough. The deterministic patch chain then stands as tooling, not as a research result.

## Development and confirmation

- **Development:** use support seed 0 and stages 0–1 with validation only. Tune nothing after locking except what this section allows: if the GA veto rejects every candidate in development, the mutation scale may be changed once, to 0.05 or 0.20.
- **Lock:** hash the code, the feature caches and this file into `runs/class-patch/lock.sha256`.
- **Confirmation:** run support seeds 1–5 through all stages, then open test once.

## Decisions to lock

- [x] Literature check on the three novelty points, 2026-12-17 (see [Prior work](#prior-work-and-what-may-be-new)). Repeat before submission.
- [ ] CMA-ES source: add the `cma` package or write a small fixed-seed implementation. Either way, test replay.
- [ ] HyCal-style hyperparameters: set the regularization and the cosine/Mahalanobis weights from the paper's defaults before development, not by tuning on our validation data.
- [ ] COCO download and licence note (annotations CC BY 4.0, images under their Flickr licences)
- [ ] Minimum number of crops per class in validation after filtering (target ≥ 200 per class)
- [ ] Prompt templates for zero-shot rows (default: `prompt_list` with class names substituted)
- [ ] Environment: this Linux workspace has no torch or `.venv` yet. The SigLIP cache was used on the Apple M2 machine.
