# Frozen vision models on CIFAR-10

## What the comparison measures

**The strongest edited SmallCNN averaged 57.852% on CIFAR-10. Frozen SigLIP 2 Giant reached 98.08% and ViT-B/16 reached 98.45%.** We also applied the edit to both larger models without retraining. Most of the small gain on SigLIP came from correcting class biases. ViT made exactly the same predictions.

ThetaForge classifies images with a 14,666-parameter SmallCNN. Theta-200M helped reconstruct the earlier checkpoints and does no work at inference. All scores are top-1 accuracy. SmallCNN rows average five individual classifiers without combining their predictions.

| Classifier | CIFAR-10 | CIFAR-10.1 |
| --- | ---: | ---: |
| SmallCNN after Theta reconstruction | 49.334% | 38.01% |
| Same reconstruction with a readout edit | 53.120% | 41.19% |
| SmallCNN after the original AdamW run | 57.724% | 45.39% |
| Same AdamW checkpoint with a readout edit | 57.852% | 45.32% |
| SigLIP 2 Giant, frozen zero-shot | 98.08% | 95.65% |
| SigLIP 2 Giant, validation-selected readout | 98.17% | 95.85% |
| ViT-B/16 previously fine-tuned on CIFAR-10, frozen or edited | 98.45% | 96.05% |

The two SmallCNN families illustrate different effects. Editing recovered part of the accuracy lost in reconstruction. The strongest existing family gained only 0.128 percentage points on CIFAR-10 and lost 0.07 points on CIFAR-10.1.

The frozen models led the edited AdamW SmallCNN by the following percentage points. Parentheses give paired 95% bootstrap intervals.

| Frozen reference | CIFAR-10 | CIFAR-10.1 |
| --- | ---: | ---: |
| SigLIP 2 Giant | +40.228 (39.40–41.06) | +50.33 (48.36–52.28) |
| ViT-B/16 | +40.598 (39.78–41.39) | +50.73 (48.73–52.57) |

## Recall by class

Each cell gives the percentage of images of that class identified correctly. Each class has 1,000 images on CIFAR-10 and 200 on CIFAR-10.1. CNN denotes edited AdamW. Both larger models use their frozen heads here.

| Class | CNN | SigLIP | ViT | CNN 10.1 | SigLIP 10.1 | ViT 10.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Airplane | 61.58 | 95.70 | 99.00 | 38.70 | 84.50 | 97.00 |
| Automobile | 70.76 | 99.70 | 99.00 | 45.20 | 98.50 | 87.50 |
| Bird | 39.94 | 99.20 | 98.70 | 26.70 | 98.00 | 98.00 |
| Cat | 38.12 | 96.50 | 96.70 | 35.50 | 96.50 | 93.50 |
| Deer | 46.96 | 97.10 | 98.70 | 39.00 | 94.50 | 98.50 |
| Dog | 50.32 | 98.20 | 95.60 | 40.60 | 98.00 | 95.00 |
| Frog | 70.94 | 98.70 | 99.70 | 60.50 | 94.50 | 98.50 |
| Horse | 62.44 | 99.60 | 99.40 | 51.10 | 99.00 | 98.50 |
| Ship | 71.72 | 99.30 | 99.60 | 60.60 | 96.50 | 95.50 |
| Truck | 65.74 | 96.80 | 98.10 | 55.30 | 96.50 | 98.50 |

Birds and cats account for the largest CIFAR-10 gaps. On CIFAR-10.1 both frozen references recognized 98% of birds, compared with 26.7% for edited AdamW.

For historical context, [Dosovitskiy et al., Table 2](https://arxiv.org/html/2010.11929v2#S4.T2) reported 99.50% ± 0.06% for ViT-H/14 after JFT-300M pretraining and three fine-tuning runs. That is a published result for a different model. The ViT-B/16 row above comes from local inference.

## Comparison protocol

Compare the existing [SmallCNN surgery results](SURGERY.md) with two public checkpoints. The primary measure is top-1 accuracy on the same 10,000 CIFAR-10 test images. Reuse all decisions on the 2,000 images of [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1/tree/d9982abb0bfc4846b8d13a11e66b887d946205d0). Report the five-seed SmallCNN mean for seeds 2002–2006. Use the edited Weight AdamW family as the main comparator and show the reconstructed family separately.

- [Google SigLIP 2 Giant](https://huggingface.co/google/siglip2-giant-opt-patch16-256/tree/46d7129e1aa1527cc5a44d86fb35250df3abf0aa) uses a fixed 256 × 256 image processor and ten text prompts in CIFAR-10 order. Use `a photo of a {class}.` with `an` for airplane and automobile. Pad to 64 tokens. Rank the normalized image and text embeddings using the checkpoint's learned scale and bias.
- [ViT-B/16](https://huggingface.co/avanishd/vit-base-patch16-224-in21k-finetuned-cifar10/tree/7d3f7a2d28f5b3adf9ff711e51c5d849b43bc9a2) uses a 224 × 224 processor and its own ten-class head. The publisher previously fine-tuned this model on CIFAR-10. Its exact data split is undocumented.

Give each model the original RGB pixels. Run one view per image, with no augmentation or gradient updates. Compare the frozen scores first. ViT has 85.8 million parameters. SigLIP has 1.87 billion including its text encoder, with 1.16 billion in the image encoder alone. Differences in pretraining, resolution and model size preclude an equal-compute claim.

## Does the readout edit transfer?

Run the same validation rule on a copy of each ten-class readout, including the text-derived head for SigLIP. Draw 32 distinct feature indices with a CPU PyTorch generator seeded with 20261216, before reading labels. Check one balanced-prior correction and 32 × 8 channel gains. Use the existing 3,000/2,000 split of validation in benchmark order. Require lower cross-entropy in both parts and no drop in overall validation accuracy at each step. Freeze the selected readout before loading either test set. The adapted SigLIP score uses labeled validation data and must be reported separately from zero-shot performance.

Count corrected and newly incorrect predictions. For 95% intervals, draw 5,000 paired bootstrap samples of images with seed 20261216, keeping the five SmallCNN outcomes together for each image. These intervals condition on the fixed checkpoints. Both test sets appeared in earlier SmallCNN reports. Treat this comparison as exploratory.

For the same intermediate check used in the SmallCNN study, combine the original weights with the chosen biases. This isolates the bias correction from the subsequent channel gain without any additional selection.

### SigLIP 2 Giant

The editor changed ten biases and multiplied the ten outgoing weights of feature 48 by 1.5 in the cached text-derived classifier. Both original encoders stayed frozen. Validation accuracy went from 98.02% to 98.18% after the bias change and 98.20% after the channel change.

| Test set | Frozen | After bias | Final | Fixed | Newly wrong | Net gain in points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 | 9,808 | 9,815 | 9,817 | 11 | 2 | +0.09 (+0.02 to +0.16) |
| CIFAR-10.1 | 1,913 | 1,917 | 1,917 | 4 | 0 | +0.20 (+0.05 to +0.40) |

The first three columns count correct answers. The final edit also switched one wrong answer to another on each split. Cross-entropy fell from 0.08156 to 0.07829 and from 0.14661 to 0.14127, respectively.

**Bias correction accounted for seven of nine net gains on CIFAR-10 and all four on CIFAR-10.1.** The additional channel gain contributed +0.02 points on CIFAR-10 (−0.02 to +0.06) and zero on CIFAR-10.1. The four transfer corrections comprised three airplanes and one ship.

Only four transfer images changed correctness, so the percentile bootstrap can overstate confidence. A supplementary two-sided exact McNemar test on the fixed and newly wrong counts gives *p* = 0.125 on CIFAR-10.1 and *p* = 0.0225 on CIFAR-10, without adjustment for multiple comparisons. Independent confirmation of transfer remains open.

### ViT-B/16

ViT accepted a 1.5× gain on feature 136 and rejected the bias correction. Exactly ten weights changed. Test cross-entropy decreased from 0.12189 to 0.12146 on CIFAR-10 and from 0.18758 to 0.18713 on CIFAR-10.1. All 12,000 predicted classes stayed the same. The edited and frozen heads made 9,845 and 1,921 correct predictions on the respective sets.

### Verification

An independent float64 calculation on the cached features reproduced both selection decisions, the exact edited parameters and every reported aggregate accuracy. We also compared the full CPU model with cached logits on one image per class from each of the three splits. All 30 predictions per model agreed. The largest absolute logit differences were below 0.00047 for SigLIP and 0.000005 for ViT. This checks the head approximation on a sample of the images.

## Archived GPT-4o and Qwen-VL-Max answers

**All 1,000 images overlap our development data.** The [MYOPIA archive](https://huggingface.co/datasets/IslamMesabah/myopia-benchmark/tree/bcb32e01054615a0d9b98e755e187b95ed0aa310) calls its subset “test”. Matching the source batch IDs, labels and decoded RGB pixels placed 899 images in ThetaForge training and 101 in validation. This table describes those examples only. It cannot measure SmallCNN generalization.

| Same 1,000 images, 100 per class | T = 0.7 | T = 0 |
| --- | ---: | ---: |
| GPT-4o, archived zero-shot | 87.90% | 89.60% |
| Qwen-VL-Max, archived zero-shot | 77.60% | 77.60% |
| Edited AdamW SmallCNN, measured locally | 61.06% | 61.06% |
| Llama 3.2 Vision 11B, archived zero-shot | 36.70% | 43.70% |

We rescored the published predictions without making API calls. The [paper's primary condition](https://arxiv.org/html/2610.21573v1#S5.T1) uses temperature 0.7, prompt 0, no memory and no descriptions. The prompt asks for a single class number. Invalid responses count as errors, including 15 from GPT-4o at T = 0.7. Its lead over edited AdamW on this sample was 26.84 points (paired 95% interval 23.86–29.82). Temperature applies only to the archived models.

## Reproduce the comparison

Start at the repository root with the project environment active. This run used Python 3.14.11, PyTorch 2.15.0, torchvision 0.29.2, Transformers 5.27.1 and float32 on Apple M2. Each model uses its own image processor. The vision encoders ran on MPS. The cached text features, linear heads, edits and SmallCNN evaluations used CPU.

1. Put the two pinned [CIFAR-10.1 v6 files](https://github.com/modestyachts/CIFAR-10.1/tree/d9982abb0bfc4846b8d13a11e66b887d946205d0/datasets) in `data/cifar10.1/`. The loader checks both SHA-256 digests. CIFAR-10 and the public checkpoints download on first use.
2. Run the following in fresh output directories. Substitute `--device cpu` or `--device cuda` on other machines. Set `HF_HUB_OFFLINE=1` to reuse a populated cache.

```bash
export HF_HOME="$PWD/data/hf"
python -m experiments.vision --model vit --device mps --batch-size 32 \
  --output-dir runs/vision-vit
python -m experiments.vision --model siglip --device mps --batch-size 16 \
  --output-dir runs/vision-siglip
```

Each run saves the two linear heads and a `selection.json` before testing. Each split also has a feature and label cache in safetensors format. The final `report.json` includes the checkpoint revision, decisions, scores and counts of corrected and newly incorrect classifications.

3. For paired gaps, supply the previous [surgery run](SURGERY.md) with its source checkpoints and seed reports still at the paths logged during selection. These commands never train a model.

```bash
python -m experiments.compare_vision runs/surgery-cifar10 \
  runs/vision-vit runs/vision-siglip > runs/vision-comparison.json
```

4. The separate archive audit needs only the SmallCNN files, CIFAR-10 and a Parquet reader. DuckDB can stay isolated from the project environment.

```bash
python -m pip install --target runs/vision-tools --only-binary=:all: duckdb==1.5.6
PYTHONPATH=runs/vision-tools:. python -m experiments.compare_myopia \
  runs/surgery-cifar10 > runs/vision-myopia.json
```
