<h1 align="center">
  <img src="docs/assets/thetaforge.svg" width="100%" alt="ThetaForge · Neural weight search and model editing">
</h1>

<p align="center">
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="docs/GALAXY-CIRCUIT.md">Add a galaxy class</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#paired-cifar-10-benchmark">Benchmark</a> &nbsp;·&nbsp;
  <a href="#edit-a-saved-cnn">Model&nbsp;editing</a> &nbsp;·&nbsp;
  <a href="docs/rsi/TEMPLATE.md">RSI&nbsp;template</a>
</p>

**ThetaForge** is a PyTorch framework for comparing two ways to improve a trained network. You can search directly over its weights or encode them with [Theta-200M](https://huggingface.co/weightspacelabs/theta-200M) and search in latent space.

**Weight AdamW led the timed CIFAR-10 benchmark at 57.72% accuracy.** In a separate experiment, we froze those five classifiers and fitted 330 coefficients to spatial features. Mean accuracy on CIFAR-10.2 rose from **43.96% to 47.13%**.

## Add a class without training

The [standalone galaxy classifier](docs/GALAXY-CIRCUIT.md) turns handwritten rules into fixed weights. From the repository root, use a separate environment with NumPy and Pillow. This path runs without PyTorch, an optimizer, a pretrained checkpoint or a dataset.

```bash
python3 -m venv runs/galaxy-env
source runs/galaxy-env/bin/activate
python -m pip install numpy Pillow
python -m experiments.galaxy_circuit cutout.jpg \
  --patch examples/galaxy/barred-spiral.json --patch examples/galaxy/star.json
```

Use a centred galaxy image in place of `cutout.jpg`. The command prints the original class, the refined class and the measurements used in the decision. [Write a JSON rule](docs/GALAXY-CIRCUIT.md#add-your-own-class) to add another class. Omit a patch to undo it. For **other data**, the [rule compiler](docs/RULE-COMPILER.md) applies the same kind of rules to any CSV or general images. The [circuit compiler](docs/CIRCUIT-COMPILER.md) supports rules on new measurements, including an experimental ring detector that [found 304 of 574 labelled SDSS rings on a holdout](docs/CIRCUIT-COMPILER.md#ring-shoulder-rule), with 22 false matches among 1,760 non-rings.

On 13,407 [held-out Euclid images with clear votes](MEMORY.md#handwritten-galaxy-classes-2026-12-23), the two rules raised nine-class accuracy from **51.92% to 53.26%**. They fixed 232 predictions and broke 53. They missed most positive examples, detecting 90 of 783 barred spirals and 142 of 427 stars.

## A transformer written by hand

Start with [240 literal weights](experiments/hand_lookup.py). The first attention head copies the previous symbol. The second reads the symbol that followed the requested key. These commands use only NumPy and run entirely offline.

```bash
python -m experiments.hand_lookup "AC BD A"  # C
python -m experiments.hand_lookup "AD BC A"  # D
python -m experiments.hand_model complete "[[Zorvantis]] is a town. In zor" --limit 6  # vantis
python -m experiments.hand_model complete "123456789+987654321="
```

The [larger byte transformer](docs/HAND-TRANSFORMER.md#version-5-experiment) uses formulas to write its weights. It adds numbers up to 120 digits long. On the same 48 **practice** chunks of enwik8, v5b reduced the cost from 2.728 to **2.446 bits per byte** while shrinking from 76.8M to 39.9M parameters. Version 3 scored 2.92 on a separate validation range. The final 5 MB remains closed.

## Edit an open-weight language model

The [Gemma 4 & cross-model attention-editing study](docs/GEMMA-RECALL.md) ([full report](docs/GEMMA-QUERY-HEADS-REPORT.md)) scales 1–3 upstream query-writing heads in memory with zero training, bit-exact rollback and verified text-state SHA-256 hashes. Blind zero-gradient discovery ([query_head_discovery.py](experiments/query_head_discovery.py)) locates a universal ~65%-depth query bottleneck across four models (`Qwen/Qwen2.5-1.5B` `(18, 0)`, `google/gemma-4-E2B` `(23, 0)`, `google/gemma-4-E2B-it` `(18, 7)`, `google/gemma-4-E4B` `(28, 3)`): removing that single head collapses locker-swap recall by 40–92%, while scaling 1–3 heads (`× 1.5`) raises locker accuracy by **+7.0 to +14.1 pp**, cuts published XQuAD (`en`/`th`/`es`) gold-answer span NLL across every Base model (down to `0.784` on E4B), and beats 2-pass CAD (`α = 0.5`) on counterfactual overrides across all three Base models (**41 vs 29**, **37 vs 29**, and **35 vs 22 of 48 pairs**) at half the inference compute. On `gemma-4-E2B`, the locked [out-of-template city-retrieval confirmation](experiments/gemma_transfer.py) across JSON, prose and unseen Japanese gained **+5.47 pp (21 fixes / 0 regressions)** and the [single-head 5-language color confirmation](experiments/gemma_single_head.py) gained **+5.00 pp (8/0)** with **+0.0003 nats** on WikiText-2 validation (32,736 tokens).

## Quickstart

Use Python 3.10+ with Bash or Zsh. The test suite runs offline after installation.

```bash
git clone https://github.com/ratchanonth60/ThetaForge.git
cd ThetaForge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
thetaforge --help
python -m unittest discover -s tests
```

**Try the workflow without downloading a model.** This example runs a pilot and two rounds of mutation tuning on synthetic images with a test decoder. Inspect `runs/rsi-smoke/summary.json` for the decisions and paths to all 13 trial reports.

```bash
PYTHONPATH=. python tests/test_rsi.py runs/rsi-smoke
```

### Run a short CIFAR-10 pilot

Download the [checkpoint revision used in the study](https://huggingface.co/weightspacelabs/theta-200M/tree/1ca50ef01360affdefa2f704371f9d51ba7291d8). Keep `THETA_PATH` in the same shell for the examples below. If you have a local snapshot, set it to the directory containing `model/` and `preprocessing/`.

```bash
THETA_PATH=$(python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "weightspacelabs/theta-200M",
    revision="1ca50ef01360affdefa2f704371f9d51ba7291d8",
    allow_patterns=["model/*", "preprocessing/*"],
))
PY
)
```

The first run downloads CIFAR-10 into `data/`. This short pilot trains two related parent networks and evaluates two candidates per method. It uses only training and validation data. Give each run a new output directory.

```bash
thetaforge --benchmark cifar10 --pilot --seed 2001 --device cpu \
  --theta-path "$THETA_PATH" --epochs 1 --parent-epochs 1 \
  --generations 1 --children 2 --hybrid-steps 2 \
  --output-dir runs/quickstart
```

Look for `runs/quickstart/report.json` and five `.safetensors` files. You can now [edit the saved CNN](#edit-a-saved-cnn) or [run the timed comparison](#paired-cifar-10-benchmark).

## Results

### Where should the search happen?

Each method started from the same two reconstructed SmallCNNs per seed and had 120 seconds on CPU. We averaged test accuracy on 10,000 CIFAR-10 images and the number of completed candidate evaluations across seeds 2002–2006.

| Search method | Accuracy | Evaluations |
| :--- | ---: | ---: |
| Latent Evolution | 54.00% | 72.2 |
| Weight Evolution | 54.54% | 193.8 |
| Hybrid | 54.52% | 16.8 |
| **Weight AdamW** | **57.72%** | **170.4** |

Decoding took time that the direct methods could spend on additional candidates. The results describe a fixed time budget. An equal number of evaluations would answer a different question.

[Per-seed results and variation](docs/rsi/CIFAR10-2001.md) · [Search implementation](evolution/population.py) · [Experiment runner](experiments/run.py)

### Where should 330 coefficients go?

A global average loses the difference between a feature that fires at the top of an image and one that fires at the bottom. A spatial correction recovers some of that information from the last convolutional maps. We froze the five Weight AdamW models and fitted 32 features × 10 classes plus 10 biases on labeled training images.

| Readout | CIFAR-10 | CIFAR-10.1 | CIFAR-10.2 |
| :--- | ---: | ---: | ---: |
| Original | 57.72% | 45.39% | 43.96% |
| Global refit | 58.55% | 45.78% | 44.43% |
| Random spatial features | 58.69% | 46.26% | 44.92% |
| **Selected spatial features** | **61.31%** | **47.96%** | **47.13%** |

All five models improved on the 2,000 CIFAR-10.2 images. The gain over the global refit was **2.70 percentage points** (paired 95% interval +1.85 to +3.55). The fits used the same number of coefficients. The spatial method searched a larger pool of features.

A separate 330-parameter readout edit took SigLIP 2 Giant from 92.05% to 93.70% on CIFAR-10.2. ViT-B/16 moved from 91.35% to 91.25%. These exploratory results show why a validation gain needs an independent test.

[Parameter study](docs/PARAMETER-STUDY.md) · [Frozen vision models](docs/VISION.md) · [Research alternatives](docs/PARAMETER-RESEARCH.md)

## Paired CIFAR-10 benchmark

ThetaForge trains a shared CNN, forks it into two parents and continues training with different minibatch orders. Theta-200M encodes and reconstructs both parents. All four methods then start from those reconstructions. The runner selects winners by validation cross-entropy before scoring them on the test split.

- **Latent Evolution** mixes and mutates encoded weights, then decodes each candidate. **Weight Evolution** applies the same operations directly to reconstructed weights.
- **Hybrid** refines latent candidates with AdamW through the frozen decoder. **Weight AdamW** updates the reconstructed networks directly using the same sequence of minibatches.

### 1. Run a pilot

Use the pinned `THETA_PATH` from the [quickstart](#run-a-short-cifar-10-pilot). This pilot uses the full training schedule and eight minutes of search, plus training, reconstruction and diagnostics.

```bash
thetaforge --benchmark cifar10 --pilot --seed 2001 --device cpu \
  --theta-path "${THETA_PATH:?Set THETA_PATH first}" \
  --search-seconds 120 --hybrid-steps 2 --mutation-scale 0.05 \
  --output-dir runs/pilot-2001
```

Check `diagnostics` in `runs/pilot-2001/report.json`. Both crossover endpoints should recover their parents. Compare weight changes for eight mutations per space and confirm that a gradient step changes the latent representation.

### 2. Confirm across five seeds

The [validation-only tuning experiment](docs/rsi/CIFAR10-2001.md#validation-only-tuning) selected a mutation scale of `0.10`. The following commands reproduce that setting on a single machine. Allow 40 minutes for search across all five seeds, plus shared work and test evaluation.

```bash
(
  set -e
  for seed in 2002 2003 2004 2005 2006; do
    thetaforge --benchmark cifar10 --seed "$seed" --device cpu \
      --theta-path "${THETA_PATH:?Set THETA_PATH first}" \
      --search-seconds 120 --hybrid-steps 2 --mutation-scale 0.10 \
      --output-dir "runs/paired-$seed"
  done

  python -m experiments.compare runs/paired-200[2-6]/report.json \
    > runs/paired-summary.json
)
```

The summary compares Latent Evolution with Weight Evolution and Hybrid with Weight AdamW. Positive accuracy differences favor the first method in each pair.

<details>
<summary><strong>Budget rules and search controls</strong></summary>

- `--search-seconds` covers candidate creation, optimizer steps, decoding and validation. Only candidates that finish validation by the deadline can win.
- For a fixed evaluation count, replace the time limit with `--generations 3 --children 4`. Each method then evaluates 12 candidates. Omit `--hybrid-steps` to run only the two evolutionary methods.
- `--alpha` sets the fitter parent's contribution. `--mutation-rate` controls how often coordinates change. `--mutation-scale` sets the noise standard deviation relative to each tensor's root mean square.
- Use `--latent-lr` and `--weights-lr` for the gradient methods. Keep the training batches, seeds, checkpoint and hardware matched across comparisons.

</details>

## Edit a saved CNN

Start with the unmodified checkpoint from the short pilot. Both commands write to new directories and leave the source file intact.

```bash
python -m experiments.surgery runs/quickstart/adamw.safetensors \
  --pilot --output-dir runs/surgery-pilot
python -m experiments.spatial runs/quickstart/adamw.safetensors \
  --pilot --output-dir runs/spatial-pilot
```

- **[Checkpoint surgery](docs/SURGERY.md)** uses validation examples to adjust class biases and a single channel without gradient updates. Add `--single-neuron` to change just one shared convolutional bias.
- **[Spatial correction](docs/PARAMETER-STUDY.md#use-an-edit)** fits a separate readout on training examples. Inspect `selection.json` for accepted edits. Load the original model without the correction to roll back.

The [full evaluation protocol](docs/PARAMETER-STUDY.md#reproduction) covers the additional datasets, checksums, validation rules and held-out scoring commands.

## Reports and checkpoints

Open [`dashboard/index.html`](dashboard/index.html) locally and load a completed benchmark's `report.json` to compare test results. The sliders illustrate crossover on synthetic data. Pilot reports omit test scores.

| Output | Contents |
| :--- | :--- |
| `report.json` | Configuration, dataset sizes, parent scores, reconstruction error, search history and timings |
| `reconstructed.safetensors` | Reconstructed parent with the lowest validation loss |
| `latent.safetensors`, `weights.safetensors` | Winners from the two evolutionary methods |
| `hybrid.safetensors`, `adamw.safetensors` | Winners from the gradient methods when enabled |

<details>
<summary><strong>Load a winner and interpret the counters</strong></summary>

```python
import json
from pathlib import Path

from safetensors.torch import load_file
from benchmarks import load_benchmark

run = Path("runs/quickstart")
report = json.loads((run / "report.json").read_text())
model = load_benchmark(report["config"]["benchmark"]).build_model()
model.load_state_dict(load_file(run / "adamw.safetensors"))
model.eval()
```

Accuracy is stored as a fraction. `test_accuracy_delta_pp` measures the change after reconstruction in percentage points. Compare these counters to see where the budget ran out.

| Counter | Meaning |
| :--- | :--- |
| `candidate_proposals_started` | Candidates whose construction began |
| `candidate_evaluations_started` | Candidates that reached validation |
| `candidate_evaluations_in_budget` | Candidates whose validation finished on time |

Older reports without `candidate_proposals_started` used `candidate_evaluations_started` to count proposals.

</details>

## Research and development

**Recursive self-improvement (RSI).** The [worked example](docs/rsi/THETAFORGE.md) uses validation feedback to choose the next mutation scale over two rounds. The decision rule stays fixed. Copy the [RSI template](docs/rsi/TEMPLATE.md) to record a hypothesis, budget, acceptance criteria and handoff for your own experiment.

| Area | Where to start |
| :--- | :--- |
| Models and data splits | [`benchmarks/`](benchmarks/) includes CIFAR-10, padded three-channel MNIST and a two-block vision transformer on CIFAR-10. |
| Weight encoding and decoding | [`core/`](core/) wraps the [upstream Theta pipeline](https://github.com/weightspacelabs/theta). |
| Search and optimization | [`evolution/`](evolution/) and [`optimizers/`](optimizers/) implement crossover, mutation, selection and refinement. |
| Evaluation and orchestration | [`agents/`](agents/), [`experiments/`](experiments/) and [`train.py`](train.py) run the experiments and write reports. |

To add a benchmark, implement `build_model()` and `load_datasets(root, *, include_test=True)`. Register it in [`benchmarks/__init__.py`](benchmarks/__init__.py). Return `None` for the test split during pilots. Verify that the Theta checkpoint recognizes the parameter names and shapes before comparing search methods.

[Contributor instructions](AGENTS.md) · [Experiment log](MEMORY.md) · [Upstream training notebook](https://github.com/weightspacelabs/theta/blob/7953fb4206bb00522661e397c56a4da22c9bd74d/notebooks/train.ipynb)

Datasets, model weights and generated runs stay local. Paths under `runs/` in the experiment log refer to the original research workspace.
