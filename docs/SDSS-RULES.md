# Star, galaxy or quasar from published colour cuts

Protocol written 2026-12-23, before any prediction was made. It tests the [rule compiler](RULE-COMPILER.md) on real data outside Galaxy Zoo: can fixed, published limits on SDSS photometry reproduce the class later measured from a spectrum? There is no training and no limit is adjusted.

## Data

- **Source:** SDSS DR16, [VizieR V/154](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=V/154), from the CfA mirror. Primary objects with a spectroscopic class.
- **Area:** an 8° × 8° region centred on RA 192.86, Dec +27.0, next to the north Galactic pole. The table has no dust correction, which the cuts assume. Dust is thin here, but the colours are still slightly too red.
- **Rows:** drop duplicate objects and spectra with a redshift warning (`f_zsp` not 0). Keep the 20,000 lowest salted hashes of the object ID, or every row if there are fewer. A second salted hash gives half to validation and half to the holdout. **The holdout is written to its own file and not scored in this step.**
- **Label:** `spCl`, the class from the spectrum. Redshift, spectral subclass, sky position and IDs are not measurements.

## Rules

From [Richards et al. 2002](https://arxiv.org/abs/astro-ph/0202251), in this order. The first match wins. See the [domain file](../examples/domains/sdss.json).

| Class | Rule | Source |
| --- | --- | --- |
| GALAXY | SDSS morphology is extended | § 3.1, PSF minus model magnitude above 0.145, as recorded in the SDSS `type` |
| STAR | Point source in the white dwarf, A star, or white dwarf + M dwarf box | eq. 2, 3 and 4 |
| QSO | Point source with u − g < 0.6 and errors under 0.1 mag in u and g | § 3.5.2, UVX cut |
| QSO | Point source in the gri, riz or ugr high-redshift region | eq. 6, 7 and 8 |
| STAR | Any other point source | Default |

Colours use PSF magnitudes, as in the paper. A diagonal cut such as r − i < 0.44(g − r) − 0.358 becomes one column holding the margin, because a rule can only test ranges. Limits are inclusive here and strict in the paper, at 0.001 mag precision.

**Left out:** the main stellar-locus outlier search, which is not a set of ranges, the mid-redshift box, which needs that search, and the survey's magnitude limits.

## Scoring

Validation only: accuracy, and precision and recall per class with 95% Wilson intervals. Compare with always answering the most common class, and with morphology alone (extended = GALAXY, otherwise STAR). Rows with a missing measurement count as wrong.

**Success:** quasar precision and recall both at least 50%, and accuracy above both comparisons. No limit changes if this fails.

## Known bias

SDSS chose many of its quasar targets **with these same cuts**, so quasars that the cuts miss are less likely to have a spectrum. Recall here is therefore higher than it would be for all quasars. Later programmes added other selection methods and fainter objects, which lowers it. The mix of classes is that of the spectroscopic survey, not the sky.
