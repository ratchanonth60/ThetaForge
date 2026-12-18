# Where does "no retraining" stop working?

Status: complete. Test opened once on 2026-12-18. **Decision: stop.** At k = 16 a frozen head matched LoRA on Galaxy10. See [Results](#results).

## Direction

The long-term goal is to adapt a model to a new task **without per-task training**. Given a few labelled examples, one forward pass should produce encoder adapter weights as good as LoRA fine-tuning, even on data the encoder never saw. Weight generators such as [Tina](https://arxiv.org/pdf/2405.14132), [D2NWG](https://arxiv.org/pdf/2402.18153) and [LoRA Diffusion](https://arxiv.org/pdf/2412.02352) aim at this. No paper we found shows one matching fine-tuning on unseen out-of-domain tasks. Theta-200M could act as the weight decoder, but its reconstruction cost 4–5 accuracy points on SmallCNN ([MEMORY.md](../MEMORY.md)).

The plan has three steps, and each needs the previous one to pass:

1. **This study.** Measure the gap between frozen-feature heads and LoRA on out-of-domain data. A small gap means a frozen encoder plus a head is already enough, and a weight generator would solve nothing.
2. Train about 100 LoRA adapters on subtasks of one domain, then test whether a generator conditioned on the support set comes close to LoRA on held-out subtasks.
3. Scale only if step 2 shows a real signal.

The [class-patch protocol](CLASS-PATCH.md) is parked. Its photo setting is close to solved by training-free prototypes.

## Question

On galaxy morphology, how much more accurate is LoRA on a frozen encoder than the best training-free or closed-form head, at 5, 16 and 64 examples per class and with all training examples? How does that compare with the same gap on CIFAR-10?

## Fixed inputs

- **Encoder:** [`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224) revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` (Apache-2.0), vision tower only, pooled output. It is the largest SigLIP 2 variant that can be LoRA-trained on the 6 GB laptop GPU. Every arm uses the same encoder.
- **Preprocessing:** RGB uint8, antialiased bilinear resize to 224 in torch, then `(x / 255 − 0.5) / 0.5`. Every arm uses the same path. No augmentation.
- **Out-of-domain data:** [`matthieulel/galaxy10_decals`](https://huggingface.co/datasets/matthieulel/galaxy10_decals) revision `d1cfafdcce69ca7cd25aecce1a0b578cf07e6a30`. It has 17,736 images at 256 × 256 in ten Galaxy Zoo classes. The source is [Galaxy10 DECaLS](https://astronn.readthedocs.io/en/latest/galaxy10.html) by Leung and Bovy. No licence is stated, so cite the dataset authors, Galaxy Zoo and the DESI Legacy Imaging Surveys as that page asks, and do not redistribute images.
- **Control:** CIFAR-10 with the existing [split](../benchmarks/__init__.py) (45,000 / 5,000, seed 2026) and its 10,000 test images.

## Splits

- **Galaxy10:** the published test split (1,774) is the test set. Hash each training image's bytes with SHA-256. Images whose hash is in the top 15% of the hash range go to validation and the rest form the support pool. Drop training images whose bytes exactly match a test image, and record the count.
- **Support sets:** for `k ∈ {5, 16, 64}` per class, draw from the support pool with seeds 0–4. Use `k = all` once, with seed 0 for LoRA initialization only.
- **Test** opens once, after `runs/frozen-gap/lock.sha256` covers this file, the code, the feature caches and every selection file.

## Arms

All arms see the same support examples.

| Arm | What is fitted | Selected on validation |
| --- | --- | --- |
| Prototype | normalized class means, cosine (SimpleCIL) | none |
| Shrinkage LDA | [`class_head(..., whiten=True)`](../experiments/prototypes.py) | none |
| Class Gaussian | per-class mean and shrunk covariance, Mahalanobis score (HyCal-like, not a reimplementation) | shrinkage ∈ {0.1, 0.3, 1, 3} × mean variance |
| Linear probe | multinomial logistic regression on standardized features, L-BFGS, at most 200 iterations | L2 ∈ {1e-4, 1e-3, 1e-2} |
| **LoRA** | rank 8, alpha 16, on query and value projections of all vision layers, plus the linear head initialized from the selected linear probe (LP-FT) | learning rate ∈ {1e-4, 3e-4, 1e-3} |

**LoRA budget:** AdamW with weight decay 0, batch 32 and bf16 autocast, for 500 steps at every `k`. Sample batches with replacement from the support set using the run seed, and evaluate on validation at the end only. The learning rate is selected on validation with support seed 0 for each `k` and dataset, then fixed for seeds 1–4. Report GPU seconds per run.

The best frozen arm for each `k` and dataset is the frozen arm with the highest mean validation accuracy over seeds. It is chosen before test opens.

Validation here is the full split, not `k` per class. This favours arms with hyperparameters, mostly LoRA. The bias works toward finding a gap, so a small gap remains convincing.

## Decision rule

The **gap** is LoRA test accuracy minus best-frozen test accuracy, averaged over support seeds 0–4. Compute a paired bootstrap 95% interval over test images: 5,000 draws, seed 20261217, all seeds kept together in each draw.

- **Step 2 is justified** if, on Galaxy10 at `k = 16`, the gap's lower bound is at least **+3 points** and the gap exceeds the CIFAR-10 gap at the same `k`.
- **The direction stops here** if the Galaxy10 gap at `k = 16` has an upper bound below +1 point. A frozen head is then enough, and weight generation would not help for this domain.
- **Anything in between** is inconclusive. Report it as is and pick a harder domain before building anything for step 2.

Also report every arm at every `k`, per-class recall, and the `k = all` ceiling.

## Determinism

Frozen features are computed once, saved with SHA-256 and scored on CPU in float64. Frozen-arm selections must replay exactly. LoRA runs on CUDA and need not replay bit for bit. Record the seed, learning rate, step count, adapter SHA-256 and validation accuracy for each run.

## Development

Development uses support seed 0 and validation only. A pipeline bug may be fixed at any point, and every affected run must then be repeated. The grids, step count, rank and decision thresholds above are fixed. If LoRA diverges (non-finite loss) at every grid value, add 3e-5 once and record the change.

## Commands

```bash
source .venv/bin/activate
python -m experiments.frozen_gap prepare galaxy10 cifar10
python -m experiments.frozen_gap features galaxy10 cifar10
python -m experiments.frozen_gap select galaxy10 cifar10
sha256sum docs/FROZEN-GAP.md experiments/frozen_gap.py runs/frozen-gap/*/features.safetensors runs/frozen-gap/*/selection.json > runs/frozen-gap/lock.sha256
python -m experiments.frozen_gap evaluate galaxy10 cifar10
```

## Results

Test was opened once, after `runs/frozen-gap/lock.sha256` verified 56 files. The table gives test accuracy in percent, as the mean over support seeds 0–4 (one seed for `all`). Gap intervals are paired bootstrap 95%. Reports: `runs/frozen-gap/{galaxy10,cifar10}/report.json` and `runs/frozen-gap/decision.json`.

| k | Galaxy10 best frozen | LoRA | Gap [95%] | CIFAR-10 best frozen | LoRA | Gap [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 42.72 (probe) | 46.11 | +3.39 [+2.57, +4.19] | 90.82 (LDA) | 92.85 | +2.03 [+1.82, +2.25] |
| **16** | **55.03 (LDA)** | **55.06** | **+0.03 [−0.94, +0.97]** | 93.12 (probe) | 95.47 | +2.35 [+2.10, +2.60] |
| 64 | 62.71 (LDA) | 66.03 | +3.33 [+2.20, +4.44] | 95.03 (probe) | 96.66 | +1.63 [+1.41, +1.84] |
| all | 73.56 (probe) | 76.38 | +2.82 [+0.90, +4.79] | 96.80 (probe) | 97.72 | +0.92 [+0.67, +1.18] |

**Decision under the rule above: stop.** On Galaxy10 at `k = 16` the gap's upper bound is +0.97, below +1.

Exploratory notes, which do not change the decision:

- The `k = 16` result breaks the pattern. At 5, 64 and all, LoRA leads by about 3 points on Galaxy10, compared with 1–2 points on CIFAR-10. The `k = 16` learning rate (3e-4) was chosen on seed 0 alone. Its seed-0 validation score of 59.1 exceeded the five-seed mean of 56.1, so selection noise is a plausible cause. This is a post-hoc reading.
- Even the larger gaps are small next to the ceiling. LoRA on all Galaxy10 images reaches 76.4%, against 97.7% on CIFAR-10. Most of the missing accuracy belongs to the encoder representation, and neither a head nor a rank-8 LoRA run of 500 steps recovers it. A weight generator that matched this LoRA would gain at most about 3 points here.
- Limits: one encoder (SigLIP 2 base), one LoRA budget (rank 8, 500 steps, no augmentation), and one out-of-domain dataset. A stronger fine-tune might widen the gap. Testing that needs a new pre-registered protocol and fresh test data.
