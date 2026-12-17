# Editing a saved CIFAR-10 SmallCNN

Start from a frozen float32 SmallCNN checkpoint. Change one shared ReLU threshold or adjust up to 20 output parameters in the 14,666-parameter model. The exported file loads with the original architecture and has the same inference cost. The editor uses labeled validation data to choose edits. It never runs a training epoch, a backward pass, an optimizer, or a Theta encode/decode cycle.

## What changed in the reconstructed models

On the five saved Theta reconstructions, a single bias edit raised mean CIFAR-10 accuracy from 49.334% to 51.500%. Editing the readout raised it to 53.120%. These are separate interventions on identical starting files. The original CNNs before Theta reconstruction averaged 55.638%, so both methods recovered part of the loss. [Full results](#results)

For seed 2002, the single edit lowered `fc.4.bias[10]` from −0.20226 to −6.57357. One filter shares this bias across its 15 × 15 output map. Fewer locations passed the ReLU. On the 10,000 test images the edited network corrected 735 errors and introduced 436 new ones, a net gain of 299. This value belongs to that specific checkpoint.

## Run locally

From the repository root in the project environment, use a new output directory for each command.

```bash
python -m experiments.surgery runs/pilot-2001/adamw.safetensors \
  --pilot --output-dir runs/surgery-pilot

python -m experiments.surgery runs/rsi-cifar10/paired-200[2-6]/*.safetensors \
  --output-dir runs/surgery-cifar10
```

The first command leaves test data unopened. The second locks all edits before loading the test split. You can pass one or more existing SmallCNN files and set `--data-dir` to the CIFAR-10 cache. Each numbered file has a matching record in `report.json`. If both proposals fail, the output contains the original weights. To undo a change, reload the source file.

## Readout edits

1. Reuse the validation split from the benchmark, in its seeded order. Cache the 32 pooled features. The first 3,000 examples rank proposals and the remaining 2,000 check them. Both subsets belong to validation and may have participated in earlier checkpoint selection.
2. Estimate each class's mean softmax probability p on the first subset. Propose adding `log(0.1 / p)` to its output bias. This assumes a balanced target distribution. If a class receives too much probability on average, this adjustment reduces its logit.
3. Starting from the accepted state, multiply the ten outgoing connections of a single pooled channel by one of 0.5, 0.75, 0.875, 0.9375, 1.0625, 1.125, 1.25 or 1.5. Rank all 256 independent proposals by selection cross-entropy. Check only the winner. The resulting single-column edit is equivalent to changing that feature's gain before classification.
4. Each step must lower cross-entropy on both validation subsets and preserve or improve overall validation accuracy. Otherwise retain the previous state. A rejected proposal is recorded but never applied.
5. Compare the source, the state after the bias decision and the final exported checkpoint on the same test images. Never use a test score to change the edits. Report paired changes for each checkpoint family, including regressions.

## Single shared threshold

For the stricter one-parameter experiment, start again from each original file. Keep the entire readout frozen. The only eligible scalar is the bias of one channel of `fc.4`, the last convolution. Increasing it allows more locations to pass the next ReLU. This is one shared parameter across a spatial feature map.

```bash
python -m experiments.surgery runs/rsi-cifar10/paired-200[2-6]/*.safetensors \
  --single-neuron --output-dir runs/surgery-single
```

Use the same 3,000/2,000 validation rule. Measure each channel's pre-ReLU standard deviation over the first subset and all spatial positions. Test shifts of ±1/16, ±1/8, ±1/4 or ±1/2 of that value. Evaluate 32 × 8 proposals, check the lowest-loss one and keep the input unchanged if it fails. Each edited output is a standard SmallCNN. This follow-up was designed after the initial readout results. Treat its performance on the same evaluation sets as exploratory.

## Evaluation scope

Development uses the existing seed 2001 pilot and validation examples on the 2101 and 2102 development checkpoints. The fixed evaluation includes all five checkpoint families from each of seeds 2002–2006. The primary comparison is each reconstructed network against its edited copy. The existing AdamW checkpoints are the strongest previous baseline. The main metric is test accuracy change in percentage points, with cross-entropy and the number of changed parameters reported alongside it. The test set was also used in the previous benchmark. Five model seeds share the same images.

## Results

All values below are mean accuracies over five source seeds. Each row uses the same starting networks in both modes. The bias column measures the intermediate state of the readout mode. The single-threshold mode has a budget of 256 validation proposals. The readout mode checks a bias adjustment before its 256 proposals, so their total costs differ.

| CIFAR-10 · 10,000 images | Source | One threshold | After bias decision | Final readout |
| --- | ---: | ---: | ---: | ---: |
| Reconstructed | 49.334% | 51.500% | 52.220% | 53.120% |
| Latent evolution | 53.996% | 54.258% | 54.810% | 54.810% |
| Weight evolution | 54.542% | 54.588% | 54.916% | 54.834% |
| Hybrid | 54.516% | 55.308% | 56.140% | 56.192% |
| Weight AdamW | 57.724% | 57.802% | 57.840% | 57.852% |

The threshold run improved 17, left 5 unchanged and reduced accuracy on 3. The readout run improved 24 and reduced accuracy on one (AdamW seed 2004, −0.21 percentage points). Fourteen readout files changed 10 values and eleven changed 20. In the reconstructed group, bias adjustment alone accounted for 2.886 of the 3.786 percentage points recovered. Mean test cross-entropy fell from 1.8970 to 1.7132 with one threshold and to 1.5897 with the readout.

### Transfer check

The same files were evaluated on [CIFAR-10.1 v6](https://github.com/modestyachts/CIFAR-10.1/tree/d9982abb0bfc4846b8d13a11e66b887d946205d0) using the CIFAR-10 normalization unchanged. This class-balanced set has 2,000 additional images. Its examples were never used to select parameter values.

| CIFAR-10.1 | Source | One threshold | Final readout |
| --- | ---: | ---: | ---: |
| Reconstructed | 38.01% | 40.10% | 41.19% |
| Latent evolution | 41.77% | 41.96% | 42.28% |
| Weight evolution | 42.37% | 42.43% | 42.50% |
| Hybrid | 42.21% | 42.80% | 43.56% |
| Weight AdamW | 45.39% | 45.37% | 45.32% |

For the reconstructed group, the paired 95% bootstrap intervals for accuracy gains on CIFAR-10.1 were +1.49 to +2.70 percentage points with one threshold and +2.42 to +3.92 with the readout. Both AdamW intervals crossed zero. There is no clear improvement for that family. These intervals resample images with replacement, keeping all five models' predictions together for each image (5,000 replicates, seed 20261216). They describe uncertainty for these checkpoints only. These results do not establish a benefit for other architectures, unbalanced data or recursive self-improvement.

## Load and verify

Use the report to identify a file. Index 04 in this batch corresponds to the reconstructed network for seed 2002. No training or dataset access is required to load it.

```python
from safetensors.torch import load_file
from benchmarks.cifar10 import build_model

model = build_model()
model.load_state_dict(load_file("runs/surgery-single/04-reconstructed.safetensors"))
model.eval()
```

Inputs are RGB images of shape 3 × 32 × 32, scaled to [0, 1] and normalized with the means and standard deviations in `benchmarks/cifar10.py`. Keep a copy of the original checkpoint and compare the SHA-256 digests in `report.json` before reusing edits.

The source files came from the [paired study](rsi/CIFAR10-2001.md) using Theta-200M revision `1ca50ef01360affdefa2f704371f9d51ba7291d8`. This evaluation ran on CPU with PyTorch 2.15.0. Both output directories contain a local `report.json` with the decisions and the CIFAR-10 test scores. Their `verification.json` files contain the independent full-network checks, class-balanced transfer results, paired intervals and counts of corrected and newly incorrect predictions.

To reproduce the extra checks in the local experiment bundle, copy `cifar10.1_v6_data.npy` and `cifar10.1_v6_labels.npy` from the pinned repository's `datasets` directory into `data/cifar10.1/`. The verification script checks both file hashes. Run from the project root with the experiment environment activated.

```bash
PYTHONPATH=. python runs/verify_surgery.py runs/surgery-single
PYTHONPATH=. python runs/verify_surgery.py runs/surgery-cifar10
PYTHONPATH=. python runs/recheck_selection.py
```
