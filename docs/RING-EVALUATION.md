# Testing the ring rule on labelled galaxies

Protocol written 2026-12-23, before any Galaxy Zoo 2 image was opened or measured. It tests the frozen [ring rule](../examples/galaxy/ring-candidate.json) from the [circuit compiler](CIRCUIT-COMPILER.md). The evaluator is [ring_eval.py](../experiments/ring_eval.py).

## Data

- **Images:** the `all/` shards of [mwalmsley/gz2](https://huggingface.co/datasets/mwalmsley/gz2) at `7d1040db6ae5da099c710e3a6114349d846481d4`, CC BY-NC-SA 4.0, matched by SDSS DR7 object ID. This replaced the [original Zenodo archive](https://zenodo.org/records/3565489), which downloaded at about 40 KB/s. SDSS colour JPEGs, 424 px wide, at 0.02 × Petrosian R90 per pixel ([Willett et al. 2013](https://doi.org/10.1093/mnras/stt1458)). Cite Hart et al. 2016 for the vote table.
- **Ring types:** [Buta 2017](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/MNRAS/471/4027), matched to GZ2 within 2 arcsec. The sample was preselected from GZ2 ring votes, so recall applies to rings that volunteers had already noticed.

| Group | Definition | Use |
| --- | --- | --- |
| `ring` | Outer variety exactly `(R)`, `(R1)` or `(R2)`, or inner variety `(r)`, optionally with a nuclear feature or barlens | Positive |
| `pseudoring` | No closed ring, but an outer type containing `P` or an inner type containing `rs` | Reported separately, never scored as positive or negative |
| `non-ring` | Not within 5 arcsec of a Buta galaxy, no GZ2 ring vote, odd fraction at most 0.1, at least 20 votes on that question. The 4,000 lowest salted object hashes | Negative, by volunteers only |

Uncertain and lens-only types are excluded. Later images within 5 arcsec of an earlier object, and identical JPEGs, are dropped. A salted hash of the object ID puts half of the objects in validation and half in the holdout. **The holdout is hashed to remove duplicates and otherwise stays closed.**

## Views

| View | Pixels | R90 after resizing to 96 px |
| --- | --- | ---: |
| `half` (primary) | Central 212 × 212 | 22.6 px |
| `full` | All 424 × 424 | 11.3 px |

The smallest ring radius the circuit can resolve is about 9 px. That is 0.4 R90 in `half` and 0.8 R90 in `full`, so `full` should miss most inner rings. Both are always reported.

## Measurements and decision

Report the ring circuit alone and the final label after `parent: "round"`: recall on `ring`, false positive rate on `non-ring`, and match rate on `pseudoring`, with 95% Wilson intervals. Precision depends on the chosen group sizes and is not reported as a property of the sky. Also report base labels, unmeasurable images, which condition fails first, and the area under the ROC curve for each measurement.

No threshold, constant or rule changes in this step. Decision, using the circuit alone in the `half` view on validation:

1. **Keep the measurement** if recall is at least 50% and the false positive rate at most 5%.
2. Otherwise, **try subtracting the smooth galaxy light** if inner contrast is a failing condition in at least half of the missed, measurable rings.
3. Otherwise, redesign around whichever condition fails most.

## Second measurement

Declared 2026-12-23 after the first rule matched 0 of 543 validation rings, and before this version was run on any real image. Step 2 of the decision above applies: compare the light with the galaxy's own smooth trend.

A ring on a fading disk is a **dip followed by a ridge**. For the logarithm of mean brightness in four contiguous elliptical bands *a, b, c, d* of equal width, from the inside out:

- `ring_dip` = (a + c)/2 − b, how far the band inside the ring falls below the straight line through its neighbours.
- `ring_ridge` = c − (b + d)/2, how far the ring band rises above the line through its neighbours.
- `ring_closure` = fraction of 16 sectors where dip + ridge is at least 0.1.

An exponential disk is a straight line in the logarithm, so both bends are 0. A Gaussian or a truncated disk bends down only: its ridge is positive and its dip negative. A steep bulge bends up only. None has both.

| Constant | Value | Reason |
| --- | --- | --- |
| Limits on dip and ridge | ≥ 0.05 each | Together the same 10% contrast as before, split evenly |
| Closure | ≥ 0.75 | Same 270° as before. It is a fraction because one noisy sector would break an unbroken run |
| Centre and shape | Brightest core within 12 px, then second moments of the point-symmetric contour at 15% of peak | Same constructions as the original circuit. A neighbour no longer moves the ellipse |
| Band width | 0.224 × radius, at least 2 px on the minor axis | Same as the middle band before |
| Radii | From the smallest resolved radius in steps of √1.25 until the outer edge reaches 40 px | Same step and limits as before |
| Floor | 8/255, applied before the logarithm | Same as before |

The [rule](../examples/galaxy/ring-shoulder.json) uses `"parent": "*"` in this experiment so that final labels show every match. The same view, groups and targets apply: circuit recall at least 50% and false positives at most 5% on validation. Limits are not adjusted to reach them.

## Third measurement

Declared 2026-12-23 after the second version found 106 of 543 validation rings and 1 of 1,815 non-rings, and before this version was run on any real image. A fixed 10% limit ignores that a bright, smooth galaxy shows a weaker ring clearly while a faint one does not. This version keeps the bands, radii, centre and shape, and compares each bend with the image's own scatter.

- `ring_dip` and `ring_ridge` = mean bend over the 16 sectors divided by its standard error. The scatter of one sector is at least one grey level. The rule requires **≥ 3** for each, the usual three-sigma convention.
- `ring_closure` = fraction of sectors where dip + ridge is at least half its mean over all sectors. The limit stays at 0.75. A first draft counted any value above 0. A synthetic 150° arc passed it, because about half of the empty sectors are above 0 by chance, so it was replaced before any real image was run.

The reported radius has the largest `min(dip, ridge)`. This is the second design revision made after seeing validation results, so its validation score is optimistic. The targets stay the same. If it misses them, no further limit is changed in this round.

## Holdout

Declared 2026-12-23 before scoring any holdout image. The candidate is the third measurement with its rule, unchanged since validation. The holdout has 574 closed rings, 943 pseudorings and 1,760 non-rings.

- **Primary result:** ring circuit alone, `half` view.
- **Pass:** at least 287 of 574 closed rings matched (50%) **and** at most 88 of 1,760 non-rings matched (5%). These are the validation targets, applied to the counts themselves. Intervals are reported and do not decide.
- **Fail:** report the rule as below target. Do not revise it on this holdout.
- **Secondary, never deciding:** outer and inner rings, pseudorings, the `full` view, base labels and failing conditions.

`evaluate` checks `holdout.lock`, refuses a changed file, and refuses to run once any holdout result exists.
