# Optimizing a small part of a frozen classifier

**Placement matters.** On 2,000 new CIFAR-10.2 images, the strongest existing SmallCNN family averaged 43.96% before editing, 44.43% after optimizing its existing readout and **47.13%** after adding 32 spatial features. Both optimized variants fit 330 coefficients. The spatial edit beat its matched original and refitted classifier on all five seeds. The encoder stayed frozen. Only the added readout received gradients.

The accuracy gain was **3.17 percentage points** over the original (paired 95% interval 2.34–3.98) and **2.70** over the refit (1.85–3.55). Both comparisons passed the prespecified criterion. The gain over 32 randomly selected spatial features was 2.21 points (1.44–2.93). Image hashes confirmed 2,000 distinct images and zero exact RGB matches against the previous train, validation or test sets. This check cannot rule out similar scenes or pretraining overlap.

## How many features help?

Each entry is mean top-1 accuracy in percent over the same five AdamW checkpoints. The table counts the maximum number of fitted values, including ten class biases. A spatial feature is a fixed weighted sum of regions in one existing channel. Its ten coefficients indicate how each class should use that signal. The original convolutions and their 15 × 15 activation maps stay unchanged.

| Intervention | Values | CIFAR-10 | CIFAR-10.1 | CIFAR-10.2 |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 57.724 | 45.39 | 43.96 |
| Center pooling, validation only | 1 | 57.818 | 45.34 | 44.20 |
| Bias only | 10 | 57.912 | 45.48 | 43.95 |
| Refit 1 global feature | 20 | 57.934 | 45.36 | 43.92 |
| Add 1 spatial feature | 20 | 58.234 | 45.45 | 44.33 |
| Refit 8 global features | 90 | 58.200 | 45.60 | 44.28 |
| Add 8 spatial features | 90 | 59.470 | 46.18 | 45.34 |
| Refit all 32 global features | 330 | 58.552 | 45.78 | 44.43 |
| Add 32 random spatial features | 330 | 58.688 | 46.26 | 44.92 |
| **Add 32 selected spatial features** | **330** | **61.310** | **47.96** | **47.13** |
| Same 32, preserve confident decisions | 330 | 61.306 | 47.96 | 47.13 |
| Add 128 spatial features | 1,290 | 63.734 | 49.85 | 48.96 |
| Use all global and spatial features | 8,010 | 64.438 | 50.69 | 49.15 |

**A single addition is unreliable.** Its gain on CIFAR-10.2 was 0.37 points (−0.03 to +0.77). Eight features gained 1.38 points (+0.76 to +1.99). Moving from 32 to 128 gained another 1.83 points (+1.15 to +2.54). Using all 800 added 0.19 points (−0.40 to +0.79) over 128. The 128-feature correction uses 84% fewer fitted values than the full correction. These width comparisons are exploratory. The primary test used 32.

On the Apple M2, extracting training and validation features took an average of 15.46 seconds per AdamW source, followed by 0.69 seconds of shared ranking. Fitting and selecting the 32-feature spatial edit averaged 0.38 seconds. The correction stores 330 float32 values and 32 integer indices in about 1.8 KiB. Fitted values equal 2.25% of the 14,666 source parameters. The implementation computes the whole fixed transform before indexing. Storage savings do not imply a proportional speedup.

## Where did the useful signals come from?

Two activation maps can have the same mean even if one responds at the top and the other at the bottom. A classifier that sees only the mean gives both the same score. The extra features can distinguish them. The 32 selected features drew on 16–19 of the 32 existing channels per model. Across the five AdamW files, 33 of the 160 selections contrast the middle columns with the sides and 23 contrast the top with the bottom. All 160 use horizontally symmetric patterns. This describes these checkpoints and crops. The ranking rule allowed asymmetric patterns too.

To inspect a saved column `j` from `spatial_32`, compute `channel, offset = divmod(j - 32, 24)` and `vertical, horizontal = divmod(offset + 1, 5)`. For seed 2002 the first selected feature uses channel 17 and frequencies (0, 2), which measure a center-versus-sides contrast. Rerun selection for a different source. Channel numbers have no fixed meaning across independently trained models.

## What can go wrong?

On CIFAR-10.2, the 32-feature edit fixed 788 wrong answers and spoiled 471 correct ones across 10,000 model-image pairs. The net gain of 317 is an average of 63.4 additional correct images per model. The five gains in seed order were +2.35, +2.70, +4.35, +2.90 and +3.55 points. The confidence rule preserved 760 original responses, avoiding one regression and losing one fix. A confident answer can still be wrong.

The reconstructed family benefited more from repairing class biases. Its mean accuracy on CIFAR-10.2 increased from 38.12% to 41.97% with biases alone, 43.45% with a global refit and 44.57% with 32 spatial features. The spatial edit fixed 1,371 answers and spoiled 726. The confidence rule preserved some mistakes and reduced accuracy to 43.78%. On CIFAR-10 and CIFAR-10.1, the same spatial edits raised means from 49.334% to 58.156% and from 38.01% to 45.58% respectively.

Starting the correction at zero exactly recovers the source. For fixed features the penalized training objective is convex, so its exact minimum cannot be worse than the zero correction. A finite solver may stop early, and even a lower training loss cannot guarantee higher accuracy on future images. The confidence rule guarantees unchanged predictions only on its defined subset. This study measures one edit to fixed models and provides no evidence of recursive improvement.

## Does the same budget help larger classifiers?

**SigLIP 2 Giant gained 1.65 percentage points on CIFAR-10.2** (paired 95% interval +0.80 to +2.55). We selected 32 of its 1,536 image features and fitted 320 weights plus ten biases in the ten-class readout. The frozen encoder supplied all image features. This edit fixed 56 mistakes and introduced 23, reducing errors from 159 to 126 (21% fewer). Results varied by class. It classified 17 additional airplanes and 16 additional trucks correctly, while losing seven dogs and five automobiles.

| Classifier and readout | CIFAR-10 | CIFAR-10.1 | CIFAR-10.2 |
| --- | ---: | ---: | ---: |
| SigLIP 2, original prompt | 98.08 | 95.65 | 92.05 |
| SigLIP 2, earlier bias and channel edit | 98.17 | 95.85 | 92.25 |
| SigLIP 2, seven fixed prompts per class | 98.24 | 96.40 | 93.30 |
| SigLIP 2, class means | 98.61 | 96.55 | 92.75 |
| SigLIP 2, class means with shared covariance | 98.58 | 97.05 | 93.25 |
| **SigLIP 2, 32 optimized features** | **98.79** | **97.25** | **93.70** |
| ViT-B/16, original or earlier edit | 98.45 | 96.05 | 91.35 |
| ViT-B/16, class means | 98.47 | 96.05 | 91.45 |
| ViT-B/16, class means with shared covariance | 98.52 | 96.05 | 91.50 |
| ViT-B/16, 32 optimized features | 98.46 | 96.05 | 91.25 |

**For a zero-label budget, try fixed prompts.** They gained 1.25 points on CIFAR-10.2 without optimizing any parameters. The sparse fit outscored these prompts by 0.40 points (38 fixes, 30 regressions). The exploratory interval of −0.40 to +1.25 includes zero. On CIFAR-10, the sparse fit reduced the original 192 errors to 121 (37% fewer). Temperature scaling changed zero predictions on either model.

**Validation success can fail to transfer.** On the already fine-tuned ViT, the sparse fit improved validation accuracy from 99.08% to 99.18%. On CIFAR-10.2 it fixed four errors and introduced six, a net −0.10 points (−0.40 to +0.20). The evidence supports no clear gain or loss there. The publisher's fine-tuning split is unknown.

The sparse fits used 2,000 labeled training images and 5,000 validation images per model. Encoding those 2,000 on MPS took 989.34 seconds for SigLIP and 59.50 for ViT. Ranking, fitting and selection on cached features took another 0.14 and 0.05 seconds, respectively. Class means require labels but no gradient steps. They can change all 15,370 SigLIP or 7,690 ViT readout coefficients. These are exploratory comparisons on the same images. Model sizes, pretraining and label access differ. The reference results belong to their respective vision encoders.

## Protocol fixed before test scoring

How much do position and placement matter at the same coefficient budget? The primary comparison adds 32 spatial features to SmallCNN versus adjusting the 32 existing pooled features. Each arm fits 320 weights and ten biases. Compare both with the same unedited Weight AdamW file for each seed 2002–2006. Report the Theta reconstructions separately. Use individual classifiers, never a vote across seeds.

The primary outcome is the mean paired change in top-1 accuracy on [CIFAR-10.2 test](https://github.com/modestyachts/cifar-10.2/tree/521467a52ad494b78ff9c70051099c0d9ba74d40), a new evaluation for this project. A convincing result requires a positive lower bound on the paired 95% interval against both controls. Report all five differences. CIFAR-10 and CIFAR-10.1 v6 appeared in earlier reports and are secondary. Check for identical RGB images across datasets. Bootstrap 5,000 draws of images, keeping all five outcomes together per image, seed 20261216. These intervals condition on the checkpoints. No test split decides which edit to keep.

## SmallCNN

Development used the seed 2001 pilot on train and validation only. We tried centered pooling, local contrasts, factorized maps, products and discrete cosine transforms (DCT). The selected design averages the last 15 × 15 activation maps into 5 × 5 grids and takes 24 nonconstant DCT coefficients per channel. A coefficient measures how much a fixed spatial pattern is present. Existing global averages remain available as a separate control.

1. Freeze the source and compute features once on the 45,000 training images. Rank standardized columns by how well each explains the remaining class probability errors. Discount information already captured by preceding selections with a regularized least-squares projection. Use the same rule for global and spatial features.
2. Fit only an additive linear correction to the ten logits, starting at zero. Use full-batch L-BFGS for up to 35 iterations per candidate with mean cross-entropy and an L2 penalty on standardized weights. Try 0.001, 0.01 and 0.1. Match fitting and validation budgets across equal-width arms. The spatial search considers 768 columns versus 32 global ones, so computation differs.
3. Include 1, 8 and 32 features for both arms, 32 randomly placed spatial features, bias only, 128 spatial features and all 800 global plus spatial features. The last two measure the effect of a larger budget. A separate gradient-free control interpolates between global and central pooling using one shared gain.
4. Choose the lowest cross-entropy on the first 3,000 validation examples. Keep the winner only if cross-entropy decreases on both this subset and the remaining 2,000 and accuracy holds or improves over all 5,000. Otherwise keep the source. Save the decisions and corrections before opening test splits.

After validation and before test scoring, add a separate preservation check. Copy the original logits exactly whenever their maximum softmax probability is at least 0.90. Otherwise use the locked 32-feature spatial correction. Use this fixed threshold once and count both lost fixes and avoided regressions. The threshold guarantees unchanged predictions on that subset, including any original errors. It gives no accuracy guarantee on the other images.

## Large vision models

Use the original [SigLIP 2 Giant and ViT-B/16](VISION.md) with no encoder updates. Separately encode the first 200 examples of each class in the seeded training subset (split seed 2026). Compare the original with a correction using one mean feature vector per class, and with 32 optimized existing features. Use the same validation rule and record the cost of label-derived vectors. SigLIP also gets a fixed multi-prompt control with no label selection. These comparisons are exploratory. The support set, model sizes and pretraining differ from SmallCNN.

Use two class-mean rules. The first measures squared Euclidean distance. The second uses a shared within-class covariance shrunk halfway toward an isotropic matrix with the same trace. Both rules produce linear score differences. Scale the added logits to the original root mean square after removing each image's mean logit, measured on training examples only. Try eight positive multipliers from 1/32 through 4 by doubling. Test a temperature-only control with the same multipliers. For SigLIP average normalized text embeddings for a photo, a blurry photo, a low resolution photo, a cropped photo, a close-up photo, a picture and a photo using the definite article. Renormalize once per class. Keep all seven templates regardless of their accuracy.

## Reproduction

Use the [project environment](../README.md#quickstart) and the original five-seed SmallCNN files. The vision comparison also requires the [reference caches](VISION.md#reproduce-the-comparison). For both studies, use fresh output directories and put the [CIFAR-10.1 v6 files](https://github.com/modestyachts/CIFAR-10.1/tree/d9982abb0bfc4846b8d13a11e66b887d946205d0/datasets) in `data/cifar10.1/`. The CIFAR-10.1 and CIFAR-10.2 loaders check the SHA-256 of the pinned files. Selection does not need the test files.

```bash
mkdir -p data/cifar10.2
curl -fL https://raw.githubusercontent.com/modestyachts/cifar-10.2/521467a52ad494b78ff9c70051099c0d9ba74d40/cifar102_test.npz \
  -o data/cifar10.2/cifar102_test.npz

for family in adamw reconstructed; do
  python -m experiments.spatial runs/rsi-cifar10/paired-200[2-6]/"$family.safetensors" \
    --output-dir "runs/spatial-$family" --pilot
done

export HF_HOME="$PWD/data/hf"
for model in siglip vit; do
  python -m experiments.prototypes --model "$model" --device mps --source "runs/vision-$model" \
    --support "runs/support-$model" --output-dir "runs/prototypes-$model" --pilot
done
```

Review each `selection.json` before evaluation. Keep the same hardware and paths. Use `--device cpu` or `--device cuda` on other machines. The reference command creates the support cache if absent.

```bash
for family in adamw reconstructed; do
  python -m experiments.spatial --output-dir "runs/spatial-$family" --evaluate
done
for model in siglip vit; do
  python -m experiments.prototypes --model "$model" --device mps --source "runs/vision-$model" \
    --support "runs/support-$model" --output-dir "runs/prototypes-$model" --evaluate
done
```

## Use an edit

Run from the same project root as selection. The example uses the first seed in the file. Each sidecar holds its column indices, raw-feature coefficients and biases. The loader verifies the source and edit digests and returns an unchanged model if validation rejected the proposal.

```python
import json
from pathlib import Path
from experiments.spatial import load_model_edit, predict

folder = Path("runs/spatial-adamw")
record = json.loads((folder / "selection.json").read_text())["models"][0]
model, edit = load_model_edit(folder, record, "spatial_32")
# images is a batch of normalized RGB inputs of shape [N, 3, 32, 32].
logits = predict(model, edit, images)
guarded = predict(model, edit, images, protect=True)
original = predict(model, None, images)
```

The new sidecar operates on the last activation maps. It requires an additional pooling and projection step. The reference study instead saves complete linear heads compatible with the frozen features. Keep all original files for rollback.

For SigLIP use normalized image embeddings of width 1,536. For ViT use the final class token of width 768. Feed the corresponding float32 CPU features to the saved head in the original CIFAR-10 class order.

```python
from pathlib import Path
from safetensors.torch import load_file
from torch.nn.functional import linear

folder = Path("runs/prototypes-siglip")
head = load_file(folder / "global_32.safetensors")
logits = linear(features, **head)
```

The new head replaces the original readout. Applying it directly to the original logits would use the wrong input. To undo the edit, load `original.safetensors` from the same run.
