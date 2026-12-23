# Rules for any dataset

The [rule compiler](../experiments/rule_compiler.py) turns JSON rules into fixed threshold layers for any table or image set. It has no training and no labels, and runs offline. A new table needs **a CSV and one JSON file, no code**. Galaxy work with ring rules stays on the [circuit compiler](CIRCUIT-COMPILER.md).

```bash
python -m experiments.rule_compiler examples/domains/cyclone.json examples/domains/cyclone.csv \
  --patch examples/domains/super-typhoon.json --score expected
python -m experiments.rule_compiler examples/domains/cifar10.json photo.jpg --explain
```

Tables need NumPy. Images also need Pillow. Output is one JSON object per row or image. `base` comes from the domain's rules and `prediction` includes patches. Omit a `--patch` to remove it. `--explain` adds every condition and the compiled matrices with their hashes.

## Add your data

Describe the data in a domain file, as in the [cyclone example](../examples/domains/cyclone.json):

| Field | Meaning |
| --- | --- |
| `name` | Any name |
| `source` | `csv`, `basic-image` or `galaxy-image` |
| `features` | Each measurement with its meaning and unit. For `csv`, these are column names. Other columns, such as IDs and labels, are ignored |
| `classes` | Every base class |
| `rules` | Ordered `{"class", "when"}` objects. The first match wins. `"when": {}` matches everything, so put it last |

- Ranges are inclusive. Every range in one `when` must hold. Values that fall between two ranges match nothing and give `null` with a reason.
- A blank, non-numeric or infinite cell counts as missing. If a base rule uses it, the row gets no answer. If only a patch uses it, that patch is skipped with a reason.
- A patch has `name`, `parent` and `any`, as in the galaxy rules. The first matching patch in command order wins. `"parent": "*"` applies it to every row that has the base measurements.
- `--score COLUMN` compares predictions with a label column afterwards. That column cannot be a measurement.

### Images

`basic-image` measures `brightness`, `contrast`, `saturation`, `blue_minus_red`, `green_excess`, `top_blue` and `edge_density` on a 32 × 32 centre crop. These describe colour and texture, not objects. If a class depends on shape or parts, measure it elsewhere and supply a CSV, or add a reviewed function to `IMAGES`. JSON cannot run code.

## Template for the AI

Give the assistant this section, the domain file and the request.

> Translate the request into one JSON object and reply with that object only. Use only the measurements in the domain file's `features`.
>
> 1. **Every criterion is measurable and stated:** `{"status": "ready", "rule": {"name", "parent", "any"}, "sources": {...}}`. `any` is a list of alternatives, each mapping a measurement to an inclusive `[low, high]`. `parent` is one of the domain's `classes`. `sources` maps each measurement to where its limits came from: the user's words, a definition, or a formula.
> 2. **The class, parent, unit or a limit is missing or ambiguous:** `{"status": "needs_clarification", "questions": [...]}`.
> 3. **The defining property has no measurement in `features`:** `{"status": "needs_measurement", "missing": [{"evidence", "why_existing_fail"}]}`. This takes priority over 2.
>
> Words such as "very", "strong" or "bright" are not limits. If the user gave no number, definition or formula, ask for one. Never choose a number yourself. Never pick `"parent": "*"` unless the user asked to override every class. Never tune a limit on labels.

Save only the `rule` object as the patch file, and check every limit yourself.

## What was checked, 2026-12-23

- **Galaxy parity:** the [galaxy domain](../examples/domains/galaxy.json) compiles to the original base fingerprint and both shipped patch fingerprints. Replaying the stored measurements reproduced all 16,137 base and patched predictions.
- **Table:** the cyclone limits follow the [Saffir–Simpson scale](https://www.nhc.noaa.gov/aboutsshws.php) and the 130 kt super-typhoon threshold of the Joint Typhoon Warning Center. The CSV rows are made up, so their score only checks the program.
- **Images:** the [CIFAR-10 rules](../examples/domains/cifar10.json) were written once from common sense about colour and edges, then scored once on the 10,000 images of `data_batch_5`. They got 1,962 right (**19.6%**, against 10% for guessing). This shows the compiler runs on another image set. It is not a useful classifier, and the CIFAR-10 test batch was not opened.
- **AI template:** one fresh Claude Haiku agent per request, on the cyclone domain. A clear Thai request gave the right rule, "really strong wind" gave `needs_clarification`, and a request about heavy rain gave `needs_measurement`.

### SDSS: star, galaxy or quasar

Published colour cuts on 9,972 real validation rows, scored once under a [protocol written first](SDSS-RULES.md). **The success criterion was not met**, because quasar recall was below 50%.

| Validation | Rules | Morphology alone | Always GALAXY |
| --- | ---: | ---: | ---: |
| Accuracy | **89.9%** (8,964) | 84.7% (8,442) | 68.0% |
| Quasar precision | 87.3% (603/691) | none called | none called |
| Quasar recall | **43.3%** (603/1,393), 95% interval 40.7–45.9% | 0% | 0% |

- **Brightness explains much of it.** Recall was 71.5% at i < 19.1, 56.7% at 19.1–20.2 and 27.8% for fainter quasars. The cuts were published for a survey limited to i < 19.1, or 20.2 at high redshift, and 790 of the 1,393 quasars here are fainter than 20.2.
- **Where the 790 missed quasars fell:** 380 in 0.6 < u − g < 1.5, where they overlap ordinary stars, 235 blue enough but with u or g errors of 0.1 mag or more, 106 extended, 68 redder and outside the high-redshift regions, 1 in a rejection box.
- This breakdown was made after scoring. No limit was changed, and this version was never scored on the holdout. Recall is biased upward because SDSS used these cuts to choose targets.

#### Bright objects only

The [bright rules](../examples/domains/sdss-bright.json) keep every colour limit and answer only for 15.0 ≤ i ≤ 19.1, the paper's range for low-redshift targets. That scope was [declared](SDSS-RULES.md#bright-only-version) after the result above. **It met the criterion on the holdout, scored once.**

| Holdout, 4,129 rows in range | Rules | Morphology alone | Always GALAXY |
| --- | ---: | ---: | ---: |
| Accuracy | **97.6%** (4,031), 95% interval 97.1–98.0% | 92.1% | 61.2% |
| Quasar precision | **94.2%** (242/257), 90.6–96.4% | none called | none called |
| Quasar recall | **77.3%** (242/313), 72.4–81.6% | 0% | 0% |

- **Coverage is the cost.** The rules answer 41% of holdout rows and give `null` for the rest. Only 313 of 1,425 quasars are in range, so 17% of all holdout quasars are found.
- Of the 71 quasars missed in range, 39 were called stars and 32 galaxies.
- The target-selection bias above is strongest here, because bright quasars are the ones SDSS chose with these cuts.
- This holdout is now known. A revised rule needs other sky.

A rule is only as good as its measurements. A result on one dataset says nothing about another.
