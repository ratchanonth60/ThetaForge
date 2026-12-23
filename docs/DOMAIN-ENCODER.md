# Does a frozen astronomy encoder lift the ceiling?

Status: draft, 2026-12-18. Nothing has run. Lock before extracting validation features.

## Why

In the [frozen-gap study](FROZEN-GAP.md#results), LoRA reached only 76% on Galaxy10, against 98% on CIFAR-10, and frozen heads came within 0–3 points of it. The encoder, not the adaptation method, limited accuracy. This study asks whether an encoder pretrained on galaxy images, still frozen and with training-free or closed-form heads, closes that gap on **labels and images it never saw**.

## Data

Use [`mwalmsley/gz_euclid`](https://huggingface.co/datasets/mwalmsley/gz_euclid) at revision `c686441f638fa9d646c6b57b272652f7d047ed66`.

- **Labels:** Galaxy Zoo volunteer vote counts on Euclid RGB JPEG cutouts. Train has 169,899 images with a median of 4 votes on the first question. Test has 2,378 images with 24 or more votes on every image.
- **Licence:** CC BY-NC-SA 4.0 for the labels (per the [GZ Evo paper](https://arxiv.org/abs/2512.23691)) and ESA CC BY-NC 3.0 IGO for the images. Research use only, with no redistribution of images.
- **Why it is clean:** per the GZ Evo paper, GZ Euclid is a downstream set that Zoobot's GZ Evo pretraining held out, and Euclid images are not in that pretraining set. This rests on the paper; the checkpoint itself cannot be audited.

**Class rule** (fixed). A galaxy gets a class only when exactly one rule matches:

- Every question used needs at least 3 votes, and a fraction means votes for the answer divided by that question's total votes.
- **problem:** problem ≥ 0.6
- **merger:** merger + major disturbance ≥ 0.6
- **round, in-between, cigar:** smooth ≥ 0.6, then that how-rounded answer ≥ 0.6
- **edge-on:** featured ≥ 0.6 and edge-on yes ≥ 0.6
- **spiral:** featured ≥ 0.6, edge-on no ≥ 0.6 and spiral arms yes ≥ 0.6
- Rows matching more than one rule are dropped and counted.

Counted on 2026-12-18:

| Split | problem | merger | round | in-between | cigar | edge-on | spiral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 7,333 | 6,752 | 23,728 | 23,323 | 5,565 | 7,167 | 23,471 |
| Test | 57 | 78 | 407 | 355 | 39 | 106 | 427 |

**Splits:**

- From train, keep the 2,000 images per class with the lowest SHA-256 of their JPEG bytes.
- Within those, hash `"validation|"` + the JPEG bytes with SHA-256 and send the top 15% of that range to validation. The rest is the support pool. The salt keeps this split independent of the selection hash (an unsalted version put every image in support, a bug found before any features were extracted).
- Test is the published test split, all labelled rows, opened once after the lock.
- Training labels rest on about four votes and test labels on about 25, so training labels are noisier. Every arm shares that noise.

## Encoders

All encoders stay frozen.

| Encoder | Revision | Role |
| --- | --- | --- |
| `google/siglip2-base-patch16-224` | `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` | Web baseline, as in the frozen-gap study |
| `timm/convnext_nano.in12k` | `15fd00e9b9a7be75b5cf75286814ddc0e03a45d0` (Apache-2.0) | Same architecture as Zoobot, ImageNet only. Separates domain pretraining from architecture |
| `mwalmsley/zoobot-encoder-convnext_nano` | `494bae25811233bb6cec2389322b09866bfdbe08` (Apache-2.0) | Galaxy Zoo pretrained |

Resize each image to 224 with antialiased bilinear interpolation.

- **SigLIP:** `(x − 0.5) / 0.5`.
- **ConvNeXt in12k:** ImageNet mean and standard deviation.
- **Zoobot:** the checkpoint config lists ImageNet statistics, possibly inherited from its base model, and Zoobot's own convention is unverified. Choose between ImageNet statistics and plain `[0, 1]` scaling on validation (prototype arm, `k = 16`, seed 0) before the lock.

## Arms and budget

- **Frozen heads:** prototype, shrinkage LDA, class Gaussian and linear probe, with the same grids and selection as [FROZEN-GAP](FROZEN-GAP.md#arms), for each encoder.
- **LoRA:** SigLIP only, with the same rank, steps, rates and LP-FT start as before. It serves as the adapted-baseline reference. LoRA does not apply to ConvNeXt here.
- **Shots:** `k ∈ {5, 16, 64}` with support seeds 0–4, plus all support (about 1,700 per class) with seed 0.

## Decision rule

The **primary** quantity is Zoobot's best frozen head minus SigLIP's best frozen head, test accuracy at `k = 16`. Compute a paired bootstrap 95% interval over test images (5,000 draws, seed 20261218), with seeds kept together.

- **Domain pretraining lifts the ceiling** if the lower bound is at least **+3 points** and Zoobot also beats ConvNeXt in12k by at least +3 points (lower bound).
- **No lift** if the upper bound is below +1 point.
- **Otherwise inconclusive.**

**Secondary contrast:** Zoobot's best frozen head minus SigLIP with LoRA at `k = 16`. If its lower bound is at least 0, a frozen domain encoder with a training-free or closed-form head needs no per-task gradient training on this task.

Also report every arm at every `k`, plus per-class recall.

## Determinism and lock

- Features are computed once in float32, stored with SHA-256 and scored on CPU in float64.
- Test opens once, after a lock manifest covers:
  - this file
  - the code
  - the data manifest
  - the feature caches
  - the selections
  - the LoRA adapters
