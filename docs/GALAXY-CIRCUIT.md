# Adding a galaxy class by hand

The [classifier](../experiments/galaxy_circuit.py) measures one image and runs a small threshold network. Each class extension is a JSON file. The base weights stay read-only. No examples, fitted weights, neural checkpoints or network calls are needed to classify an image.

This adapts the program-to-weights idea in [Vals AI's Loch Ericht report](https://www.vals.ai/research/hand-built-language-model) to images. The architecture here is a fixed image-processing front end and two threshold layers. Human-readable rules specify every connection in those layers. Development used validation examples to inspect failures and redesign rules by hand. No code fits parameters, searches for weights or uses label frequencies as weights.

## Try it

Run the [standalone setup](../README.md#add-a-class-without-training) from a checkout. Use a centred, preferably square, RGB cutout of a single target with some sky around it. The loader crops the centre to a square and resizes to 96 × 96 while preserving aspect ratio.

```bash
python -m experiments.galaxy_circuit cutout.jpg
python -m experiments.galaxy_circuit cutout.jpg --patch examples/galaxy/barred-spiral.json
python -m experiments.galaxy_circuit cutout.jpg --patch examples/galaxy/star.json
```

Each response includes `base`, `prediction` and `features`. The seven base labels are `problem`, `merger`, `round`, `in-between`, `cigar`, `edge-on` and `spiral`. The [bar rule](../examples/galaxy/barred-spiral.json) refines `spiral`. The [star rule](../examples/galaxy/star.json) refines `problem`, which includes foreground stars and image defects.

## Add your own class

For example, save the following as `circular.json`. This defines a shape category for nearly circular images. It has no independent astronomical label in the evaluation.

```json
{
  "name": "nearly-circular",
  "parent": "round",
  "any": [
    {"axis_ratio": [0.95, 1], "asymmetry": [0, 0.15]}
  ]
}
```

```bash
python -m experiments.galaxy_circuit cutout.jpg --patch circular.json
```

- Choose a unique name. Set `parent` to a base label to protect every other base prediction. Use `"*"` when the new class may replace **any** base label.
- Each pair is an inclusive range. All ranges in one object must hold. Add a second object to `any` for an alternative way to match.
- Repeat `--patch` to load multiple files. The first eligible match wins. Keep earlier files first to preserve their matches. Removing a file rolls back that rule.
- A new name needs a measurable definition. If the distinguishing signal is missing, extend `measure` and `FEATURES` and test the new measurement before writing the rule.

### What the measurements mean

| Features | Interpretation |
| --- | --- |
| `peak`, `sky`, `chroma` | Central brightness above the sky, median outer sky and largest absolute red–blue difference, in units of full brightness. |
| `width`, `offset` | Equivalent half-maximum radius and centre displacement, each divided by the half-width of the crop. |
| `spikes`, `defect` | Contrast supported by at least four of six radial rays, and the count of sharp outer pixels divided by 96. [ESA describes the six spikes in Euclid images](https://www.esa.int/ESA_Multimedia/Images/2024/10/Mosaic_of_Euclid_observations_in_the_Southern_Sky). |
| `axis_ratio`, `diskiness` | Minor/major second-moment ratio and fourth angular harmonic. Round images approach a ratio of one. Pointed ends can give a positive fourth harmonic. |
| `asymmetry`, `companion` | Normalized difference after a half-turn and excess brightness over the opposite pixel and intervening light. |
| `texture`, `blue_rim`, `winding` | Fraction of brightness variation along ellipses, mean blue minus red in the outer band, and change in the two-arm Fourier component over eight rings. The spatial derivatives here measure image edges. |
| `inner_ellipticity`, `ellipticity_drop` | Largest inner elongation (one minus axis ratio) across three brightness levels and its drop to the outer contour. |
| `inner_twist_deg`, `twist_deg` | Changes in major-axis angle to the next brighter contour and the outer one, in degrees from 0 to 90. The [bar detection criteria](https://iopscience.iop.org/article/10.1088/1674-4527/ad862a) motivate this approximation. |

For a range `[a, b]`, the compiler writes two rows testing `x − a ≥ 0` and `−x + b ≥ 0`. Every other input weight is zero. A second-layer unit sums the binary results with weights of one and a bias of `−2k` for `k` ranges. A nonnegative sum means all tests passed. Rule order breaks ties. Each patch has its own matrices. No gradient descent, optimizer or PyTorch is involved.

## Evaluation protocol

The [evaluator](../experiments/galaxy_eval.py) has vote labels for the two shipped rules only. It reads the original JPEGs and vote counts from the [Galaxy Zoo Euclid training shard](https://huggingface.co/datasets/mwalmsley/gz_euclid/blob/c686441f638fa9d646c6b57b272652f7d047ed66/data/train-00000-of-00001.parquet). Save it at `data/gz_euclid/data/train-00000-of-00001.parquet`. The reader verifies SHA-256 before decoding. The published test shard remains reserved for the earlier domain-encoder study. Credit [Galaxy Zoo Evo](https://arxiv.org/abs/2512.23691), its volunteers and ESA/Euclid. Keep images local.

```bash
source runs/galaxy-env/bin/activate
python -m pip install pyarrow
python -m unittest discover -s tests -p 'test_galaxy*.py'
python -m experiments.galaxy_eval --output-dir runs/galaxy-circuit
python -m experiments.galaxy_eval --output-dir runs/galaxy-circuit --evaluate
```

1. Use the existing seven-class vote rule. Require at least three votes per question and at least 60% agreement. Discard rows matching zero or multiple classes. Within the 2,000 lowest JPEG SHA-256 values per class, reuse the earlier validation assignment from the top 15% of the salted `validation|` hash range. This selects 2,137 images.
2. Inspect failures and choose the final hand design on validation alone. The first command writes `validation.csv` and `selection.json` in a fresh output directory. The latter records hashes of the source, rule files, compiled weights, data and validation predictions.
3. After verifying the lock, use the next 2,000 distinct JPEGs per base class in hash order. Exclude all 14,000 images reserved by the previous study, including its support pool. This produces a **new holdout from the training shard**. There are no training steps or support examples. Both versions use the same pixels, measurements and base network with one pass per image.
4. Score all images for the seven-class task. For nine classes, split spirals by strong plus weak bar votes versus no bar. Split problem images by star versus artifact plus zoom. Require three votes and 60% for either outcome. Exclude unresolved cases from **both** nine-class scores. The base model cannot emit either new label. It is scored against the same expanded labels as the patched model.
5. Report paired fixes, regressions and the accuracy difference with a 95% percentile interval from 5,000 paired bootstrap draws, seed 20261223. Resample the counts of improved, regressed and unchanged images together. Also report precision and recall of each new class and accuracy on labels that kept their old meaning.

`holdout.csv` gives the source row, JPEG hash, both targets, predictions and measurements. A blank extended target marks insufficient agreement. `report.json` contains the scores and CSV digest. Repeating evaluation in the same directory is refused. Reproducing the run in a new directory uses the same images, so it cannot provide fresh confirmation for later revisions.
