# Can a few extra units improve a frozen classifier?

**Start with the information the current classifier discards.** SmallCNN loses position when it averages the last activation maps. SigLIP 2 compares images with text and can also use labeled examples to adjust the classifier. For a strict zero-label budget, use fixed text prompts. The [local study](PARAMETER-STUDY.md) tested spatial contrasts, sparse readout fitting, prompt averaging and class means. The other designs below remain proposals. The cited papers studied other training setups.

The distinction between repair and improvement matters. In the [earlier surgery study](SURGERY.md#results), readout edits recovered 3.786 percentage points on reconstructed SmallCNNs. The stronger AdamW family gained 0.128 points on CIFAR-10 and lost 0.07 on CIFAR-10.1. [Frozen SigLIP 2](VISION.md) already classified 9,808 of 10,000 images correctly. Even a perfect edit could gain only 1.92 points there.

## SmallCNN

[SmallCNN](../benchmarks/cifar10.py) maps each image to 32 channels of 15 × 15 activations. After ReLU, `fc.6` averages each map down to one number. Let `z` be the original ten logits and `w` one channel's column in `fc.8.weight`.

1. **Add a spatial feature.** [He et al.](https://arxiv.org/html/1406.4729#S2.SS2) pooled features in bins at multiple scales. Try a smaller variant using averages. Take the difference `d` between the mean of the top seven rows and that of the bottom seven rows of one `fc.5` channel. Add `g × d × w` to `z`. This reuses the original class weights and costs one gain plus a channel index. The feature can distinguish images with the same global mean. Position may be unreliable on shifted crops. A less constrained control adds four pooled regions for that channel and fits 40 outgoing weights.

2. **Split a ReLU threshold.** [Net2WiderNet](https://arxiv.org/html/1511.05641#S2.SS3) copies a unit and divides its outgoing weights between copies, preserving the function. Reuse a single pre-ReLU map `a` from `fc.4`. Add `0.5 × w × mean(ReLU(a + δ) − ReLU(a))` to `z`. At zero shift this changes nothing. A nonzero shift creates a second threshold without duplicating the convolution. Compare with shifting the original threshold alone. Both designs need labeled selection to choose the channel and scalar.

## SigLIP 2 Giant

The [local classifier](../experiments/vision.py) compares normalized image and text vectors with the checkpoint's scale and bias. Each vector has [1,536 coordinates](https://huggingface.co/google/siglip2-giant-opt-patch16-256/blob/46d7129e1aa1527cc5a44d86fb35250df3abf0aa/config.json).

3. **Average text prompts.** Following [CLIP](https://arxiv.org/html/2103.00020#S3.SS1.SSS4), predeclare multiple templates per class, average their normalized embeddings and renormalize before constructing the head. This keeps ten rows, can change every weight and needs no target labels. Selecting templates by labeled accuracy forfeits zero-shot status.

4. **Add image prototypes.** [Tip-Adapter](https://arxiv.org/html/2207.09519#S3.SS1) adds votes from labeled examples weighted by `exp(−β × (1 − cosine))`. Its basic cache needs no backpropagation. For a smaller alternative, borrow the [class mean](https://arxiv.org/html/1703.05175#S2.SS2) from prototypical networks. Normalize one mean per class and add a shared gain times the ten cosine similarities to `z`. This can merge into the head. One gain still entails 15,360 label-derived coordinates. A single mean can blur distinct subgroups.

## Controls for both models

5. **Fit a residual readout.** Use the [ridge solver](https://arxiv.org/html/1805.08136#S3.SS2) on frozen features with targets `one_hot(label) − softmax(z)`. Add scaled predictions to the logits. This is a proposed supervised fit with no iterative backbone updates. Two selected features cost 20 coefficients without intercepts. Compare with all features to measure what sparsity costs.

6. **Fit a rank-one update.** Apply [LoRA's factorization](https://arxiv.org/html/2106.09685#S4.SS1) to the classifier alone. Fit two vectors by labeled cross-entropy, initially setting one to zero. This takes 42 scalars on SmallCNN or 1,546 on SigLIP and may change every head weight when merged. It requires optimization.

## Alternative tests for a smaller data budget

Start each method from the same unedited files per model. Use AdamW seeds 2002–2006 as the primary CNN comparison, reconstructions separately and the [pinned SigLIP](VISION.md#comparison-protocol) against its original prompts. Preserve unchanged and bias-only controls.

For the two CNN additions and the single-threshold control, rank 32 channels × eight scalar settings by cross-entropy on the first 3,000 validation images. Try ±1/16, ±1/8, ±1/4 and ±1/2 directly for `g` and in units of the channel's pre-ReLU standard deviation for `δ`. Check only each winner on the remaining 2,000. [Retain the original](SURGERY.md#readout-edits) unless loss falls on both parts and overall validation accuracy holds or improves.

For prototypes, ridge and rank one, use the same 16 labeled images per class drawn from training with seed 20261216. Precompute frozen features once. Allow 120 seconds and at most eight validation candidates per method and model, including fitting and selection within the time limit. Apply the same validation rule. Never let an example vote for itself. Report the fixed prompt ensemble separately. Count all stored values, label access, proposals, feature extraction time, fitting time and inference work.

Lock every decision before scoring. Report paired accuracy changes, losses, fixes and regressions. Use [exact McNemar](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) for sparse disagreements on a single model. Keep the five CNN outcomes together when bootstrapping images. Reserve fresh confirmation data for any new transfer claim. CIFAR-10, CIFAR-10.1 and CIFAR-10.2 have now all informed this research.
