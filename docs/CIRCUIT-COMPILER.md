# Compiling a request into a galaxy rule

The [circuit compiler](../experiments/circuit_compiler.py) loads the same JSON rules as the [handwritten galaxy classifier](GALAXY-CIRCUIT.md) and adds measurements that classifier lacks. An AI assistant turns a request into a rule while the rule is being written. Compiling and classifying run offline, with no training, labels or checkpoint.

```bash
source runs/galaxy-env/bin/activate   # NumPy and Pillow only
python -m tests.test_circuit_compiler cutout.jpg   # writes a synthetic ring, seed 20261223
python -m experiments.circuit_compiler cutout.jpg \
  --patch examples/galaxy/barred-spiral.json --patch examples/galaxy/star.json \
  --patch examples/galaxy/ring-candidate.json --explain
```

The output gives `base` (original seven classes), `before` (after rules that use only original measurements) and `prediction`. `--explain` adds each rule's status, the value and range of every condition, and the compiled matrices with their hashes. **To remove a rule, omit its `--patch`.** Nothing is written to the base circuit.

## Template for the AI

Give the assistant this section, the request, and the measurement tables [here](#ring-measurements), in the ring-shoulder protocol ([bands](RING-EVALUATION.md#second-measurement), [limits](RING-EVALUATION.md#third-measurement)) and in the [original guide](GALAXY-CIRCUIT.md#what-the-measurements-mean).

> Translate the request into one JSON object and reply with that object only.
>
> 1. **Every criterion is measurable and stated:** `{"status": "ready", "rule": {"name", "parent", "any"}, "sources": {...}}`. `rule` uses the format in the original guide. `sources` maps each measurement to where its limits came from: the user's words, a definition, or a formula.
> 2. **The class, parent or a limit is missing or ambiguous:** `{"status": "needs_clarification", "questions": [...]}`.
> 3. **The defining property has no measurement in the tables:** `{"status": "needs_measurement", "missing": [{"evidence", "why_existing_fail"}]}`. This takes priority over 2.
>
> Words such as "very", "bright" or "really round" are not limits. If the user gave no number, no definition and no formula, ask for one. Never choose a number yourself. Every reply has a `status`.
>
> Never infer a criterion from the class name alone. Never pick `"parent": "*"` unless the user asked to override every class. Never tune a limit on labels.

Save only the `rule` object as the patch file. The loader enforces the format, and a rule naming an unknown measurement stops with `"status": "needs_measurement"` and exit code 2.

For "add nearly-circular, only for round, axis_ratio 0.95 to 1 and asymmetry 0 to 0.15", the rule is:

```json
{
  "name": "nearly-circular",
  "parent": "round",
  "any": [{"axis_ratio": [0.95, 1], "asymmetry": [0, 0.15]}]
}
```

"Add the ability to detect ring galaxies" needed a measurement first. `axis_ratio` measures roundness, which a ring shares with a filled disk. The missing evidence was a closed band brighter than both the band inside it and the band outside it.

**Trials, 2026-12-23**, one fresh Claude Haiku agent per request:

| Request | Outcome |
| --- | --- |
| nearly-circular, in Thai and in an English rewording | The rule above both times. One reply omitted the `status` wrapper |
| "Add a class for galaxies that look really round" | The first template let the agent invent 0.97. The sentence about "really round" was added, and the retry returned `needs_clarification` |
| "เพิ่มความสามารถตรวจจับ Ring Galaxy", given only the original measurements | `needs_measurement`, before and after that change |

Check every limit in a generated rule yourself. The loader cannot tell an invented number from a requested one.

## How rules combine

- Rules using only original measurements compile through the original code, with unchanged matrices and hashes. They run first **whatever the command order**, and their matches are final.
- Rules using a new measurement then run in command order, if `parent` equals the base label or is `"*"`. The first match wins.
- If a measurement cannot be computed, its rule is skipped and the reason is reported.
- A new measurement needs reviewed code and a version in `MEASUREMENTS`. JSON can only name it.

## Ring measurements

These constants were fixed from geometry before any result was seen.

| Quantity | Value | Reason |
| --- | --- | --- |
| Input | 96 × 96 crop, Gaussian blur 1 px, minus the median sky beyond 40 px | Same as the original classifier |
| Signal floor | 8/255 above sky | A 10% contrast is then about one grey level, the smallest step in the file |
| Centre, axis ratio, angle, scale | First and second moments of light above the floor within 40 px | Scale is the RMS elliptical radius. It equals the radius of a thin ring |
| Bands | Three contiguous elliptical bands with edges at radius × 1.25^(−1.5, −0.5, 0.5, 1.5) | 1.25 is the original classifier's ring spacing. The inner band starts at 0.72 of the radius, outside a compact core |
| Radii tried | Scale × 1.25^(k/2), k ≥ −2 | A bright core pulls the RMS radius inside the ring, so larger radii are needed. Half steps keep a ring within 6% of a tested radius |
| Limits on radius | Middle band at least 2 px wide on the minor axis. Outer edge within 40 px | Narrower bands are unresolved after the blur. Pixels beyond 40 px define the sky |
| Sectors | 16 of 22.5° | About 7 px or more per middle-band sector at the smallest allowed radius of a circular ring |

The radius with the largest `min(middle − inner, middle − outer)` is reported.

| Measurement | Meaning | Rule | Reason |
| --- | --- | --- | --- |
| `ring_inner_contrast` | (middle − inner) / middle, with an inner band darker than the sky counted as 0 | ≥ 0.1 | A filled disk gives about 0. A disk fading outward gives a negative value |
| `ring_outer_contrast` | (middle − outer) / middle, with the same treatment | ≥ 0.1 | Requires the light to fall again outside |
| `ring_coverage` | Longest unbroken run of sectors passing both 10% contrasts, divided by 16 | ≥ 0.75 | At least 270° closed. A half circle gives 0.5 |

An image with no signal, no resolvable radius, or an unlit middle band at every radius has no ring measurement, and the reason says which.

## Results

**Use [ring-shoulder](../examples/galaxy/ring-shoulder.json) for real galaxies.** On a holdout of labelled SDSS galaxies, opened once, it found 304 of 574 closed rings (53.0%) and wrongly matched 22 of 1,760 volunteer non-rings (1.3%). The first rule, `ring-candidate`, found none and remains only as a compiler example.

### Ring-shoulder rule

```bash
python -m experiments.circuit_compiler cutout.jpg --patch examples/galaxy/ring-shoulder.json --explain
```

It looks for a dip then a ridge against the galaxy's own fading light. [Formulas, limits and reasons](RING-EVALUATION.md#second-measurement) were declared before each run.

| Holdout, primary view, opened 2026-12-23 | Matches | 95% interval |
| --- | ---: | ---: |
| Closed rings | 304/574 (53.0%) | 48.9–57.0% |
| Outer closed rings | 157/268 (58.6%) | 52.6–64.3% |
| Inner closed rings | 173/349 (49.6%) | 44.4–54.8% |
| Pseudorings | 419/943 (44.4%) | 41.3–47.6% |
| Non-rings | 22/1,760 (1.3%) | 0.8–1.9% |

The declared criterion was at least 50% of closed rings and at most 5% of non-rings, by count. **Both were met.** The recall interval still reaches just below 50%. This holdout is now known, so any later revision needs new labelled galaxies.

| Validation, primary view | First rule | Fixed 10% bend | Three-sigma bend (current) |
| --- | ---: | ---: | ---: |
| Closed rings | 0/543 | 106/543 (19.5%) | **272/543 (50.1%)**, 95% interval 45.9–54.3% |
| Pseudorings | 1/947 | 235/947 (24.8%) | 410/947 (43.3%) |
| Non-rings | 0/1,815 | 1/1,815 (0.1%) | **19/1,815 (1.0%)**, 95% interval 0.7–1.6% |

- **False positives rise with image quality.** On validation, split at the rings' signal-to-noise quartiles, the rate on non-rings was 0.8%, 0.4%, 1.0% and 3.5% (7/201, interval 1.7–7.0%). Weighted to the rings' quality mix it is 1.4%. Non-rings also exclude galaxies that volunteers called odd, so they are easier than a random sample. Reproduce with `runs/ring-eval/quality.py`.
- **"Three-sigma" is nominal.** Blur correlates neighbouring sectors and the best of several radii is reported, so it is not a calibrated error rate. The holdout has not been scored.
- **Framing matters.** The galaxy must fill the crop: a square about 4.2 Petrosian R90 wide. In frames twice as wide, holdout recall falls to 64/574 (11.1%).
- **It does not separate closed rings from pseudorings.** It matches both at similar rates.
- **`"parent": "*"` is deliberate.** Rings appear under every base label. Limiting the rule to `spiral`, the best single parent, would keep 127 of the 272 validation matches. Rules on original measurements still win first.
- **Euclid images already seen:** the rule changes 26 of 2,137 validation and 150 of 14,000 holdout predictions. Ring truth is unknown there. Omitting the rule restores every stored prediction.
- A real galaxy with a ring still loses its base label in `prediction`. Read `base` for the original class.

### First rule and why it failed

#### Labelled validation, 2026-12-23

The [protocol](RING-EVALUATION.md) was fixed before any image was opened. The rule was not changed.

| Primary view, ring circuit alone | Matches | 95% interval |
| --- | ---: | ---: |
| Closed rings (Buta 2017) | 0/543 | 0–0.7% |
| Pseudorings | 1/947 | 0–0.6% |
| Non-rings (volunteers) | 0/1,815 | 0–0.2% |

The full-frame view matched nothing in any group. Final labels gave the same counts.

- **Cause:** a real ring is usually a shoulder on light that fades outward, not a band brighter than everything inside it. Inner contrast was below 0.1 in 540 of the 542 missed, measurable rings, with a median of −0.15. Coverage also failed in all 542, because each sector needs the same inner contrast.
- **There is signal:** inner contrast alone ranks a ring above a non-ring 77.5% of the time (AUC 0.775). Lowering the limit is not the fix, because the value also tracks how steeply any galaxy fades.
- **The parent is also wrong:** the base circuit called only 59 of 543 rings `round`. It called 209 `spiral` and 147 `in-between`.
- **Decision under the protocol:** measure against the smooth galaxy light. That became the ring-shoulder rule.
- **Limits:** the rings were preselected by volunteer votes, and some are hard to see at this resolution. Non-rings are not expert-confirmed, and 425 of 4,000 had no image in the source, against 4 of the ringed galaxies. The images are SDSS, not Euclid.

### Earlier checks of the first rule, `ring-candidate`

The Euclid votes have no ring question. The constants above were never changed. One formula bug was fixed after the first run: a band darker than the sky pushed contrast above 1 and out of the rule's range. That raised the two contrast versions to 2. All results below were regenerated and the real-image counts did not move.

- **Synthetic images:** all nine closed-ring cases passed the ring circuit, including shifted, noisy, faint and inclined rings. All ten lookalikes failed: solid and noisy disks, a star, a smooth galaxy, a blank image, noise, arcs of 90° and 180°, a spiral and a pair.
- **Known synthetic misses:** rings with a 60° or 90° gap, likely because the fitted centre and ellipse shift, and a ring with a bright neighbour. Reproduce them with `PYTHONPATH=. python runs/circuit-compiler/probe.py`. The base circuit calls hollow rings `problem` and inclined rings `in-between`, so `parent: "round"` drops them even though the ring circuit matches.
- **Real images already seen:** with the ring rule omitted, all 16,137 stored base and patched predictions were identical. With it added, nothing changed, because the ring circuit matched **no** image. This does not count as 16,137 correct negatives. The ring was unmeasurable on 807 images, and only 1,903 had base `round`.
- **Synthetic rings added to real `round` images** (radius 22 px, thickness 2.5 px sigma) show why zero matches says little:

| Peak of the added ring, fraction of full brightness | Ring circuit matches | Final label `ring-candidate` |
| ---: | ---: | ---: |
| 0.1 | 4/1,903 (0.2%) | 4 (0.2%) |
| 0.2 | 147/1,903 (7.7%) | 118 (6.2%) |
| 0.4 | 1,284/1,903 (67.5%) | 501 (26.3%) |

The detector misses most faint rings on real galaxy light. A bright ring often moves the base label away from `round`. The labelled validation above confirmed this.
