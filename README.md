# Crack width screening

Measure a surface opening from a grayscale image or a binary mask, then compare two outcomes for each view of a crack.

- **Coverage** asks whether the lower prediction bound lies at or below the reference width.
- **Alert** asks whether that same bound exceeds an inspection limit.

Consider an estimate of 0.46 mm and a calibration offset of 0.16 mm. The lower bound is 0.30 mm. It covers a reference of 0.40 mm, yet it only equals the example limit of 0.30 mm. This view goes to manual review.

## Try the example

Use Python 3.10 or later. Run these commands from the repository root. Screening and table reconstruction use the standard library.

```sh
python -m crackwidth examples/synthetic.csv decisions.csv
```

Expected output with the **synthetic** input:

```text
Covered 11/12 measurable views. Alerts 5/13. Manual reviews 8/13.
```

Each command writes to a new file or directory. Use a fresh name when repeating a run.

### Use your observations

Create a UTF-8 CSV with one row per view and one method per file. See [the artificial example](examples/synthetic.csv).

| Column | Meaning |
| --- | --- |
| `crack` | Identifier for a physical crack. All its sites and distances share a fold. |
| `site` | Location on the crack. The combination of crack, site and distance must be unique. |
| `distance_m` | Positive camera distance in metres. |
| `fold` | Held-out group. Assign at least two groups before analysis. |
| `reference_mm` | Nonnegative reference reading in millimetres. Used for fitting on other folds and for evaluation. |
| `estimate_mm` | Nonnegative estimated width in millimetres. Leave blank for measurement failure. |

```sh
python -m crackwidth observations.csv results.csv --limit-mm 0.30 --calibration-m 0.50 --coverage 0.90
```

For each held-out fold, calibration uses only other cracks measured at the specified distance. Each eligible crack contributes its largest positive estimation error, or zero if all errors are nonpositive. With *n* such cracks, the offset is the error at ascending rank `ceil((n + 1) × coverage)`. When this exceeds *n*, the offset is infinite and every measurable view in the fold has a zero lower bound. At 90% at least nine calibration cracks are needed for a finite offset. The CSV reports the count, rank and offset for each view.

The lower bound is `max(0, estimate − offset)`. The implementation rounds errors and differences to seven decimal places in millimetres before comparisons. An alert requires a bound **strictly above** the limit. All remaining views go to manual review. Missing estimates have blank bounds and `measured=0`. To calculate empirical coverage, divide the sum of `covered` by the sum of `measured` when that denominator is positive. Count alerts and reviews over all views.

The default limit is illustrative. Repeated views share a crack, and observed coverage at one distance gives no guarantee at a different distance or close to the limit. This research tool makes no automatic clearance or structural safety decision.

## Measure an image

Install the optional imaging dependencies in an isolated environment with `python -m pip install ".[imaging]"`. The example creates a 6-pixel dark stripe and measures its width at a supplied location.

```python
import numpy as np
from crackwidth.measurement import measure_fwhm, measure_mask, otsu_mask

gray = np.full((192, 192), 190, dtype=np.uint8)
gray[:, 93:99] = 90
scale = {"s_mm_px": 0.05, "u_s_mm_px": 0.0001}
mask = otsu_mask(gray, scale["s_mm_px"])
for row in (measure_mask(mask, 96, 96, scale), measure_fwhm(gray, 96, 96, scale)):
    print(row["w_hat_mm"], row["failure_reason"])  # 0.3 None
```

- Supply a native-resolution foreground mask or an 8-bit grayscale image and a site in (column, row) coordinates. A supplied mask may come from a separate segmenter. Both methods estimate a local tangent on the component skeleton and take the median of at least three valid normal profiles out of nine.
- `measure_mask` measures the foreground run. `measure_fwhm` finds the width at half the local intensity drop. Each method retains its own search window and component-selection parameters. Use `w_hat_mm` for the input estimate and leave failures blank.
- Supply the scale and its standard uncertainty in mm per pixel. `compute_scale_and_uncertainty` implements a specific 150 mm square model with assumed half-tolerances of 0.50 mm and 10 pixels. The local expanded uncertainty `U95_mm` accounts for scale, profile variability and edge quantization. The screening offset is fitted separately.
- [Optics](crackwidth/optics.py) implements a Gaussian-blurred slit, pixel integration and simulated image formation on supplied backgrounds. These functions work in pixels. See [the imaging tests](tests/test_imaging.py) for runnable examples.

## Reconstruct the analysis tables

For a complete demonstration using **generated test data**, run

```sh
python examples/synthetic_bundle.py toy-bundle
python -m crackwidth.replay toy-bundle toy-results
```

This creates 22 CSV tables. The fixture uses invented widths and simulated method outputs to exercise the data layout. No neural networks run in the example. Its numbers have no empirical interpretation.

The [fixed analysis](crackwidth/replay.py) supports a separately supplied, compatible bundle containing `SHA256SUMS.txt` and six CSV inputs in `data/`. It checks the required file hashes, reads only those inputs and writes a fresh directory. A checksum verifies consistency with the supplied manifest. Use a trusted source for the bundle. Run Python without `-O` to preserve consistency checks.

| Input | Analyses |
| --- | --- |
| `folds.csv`, `estimates.csv` | Grouped calibration, point decisions, conditional counts, operating points and limit sweeps |
| `profiles.csv` | Profile subsets, orientation, common calibration sets and offset-setting sites |
| `manual.csv` | Alternative mask measurements and paired rankings |
| `ensemble_pairs.csv` | Ordinary and normalized scores with fixed, matched or pooled distance calibration |
| `screening.csv` | Counts from a separately coded literature sample |

The fixed protocol expects a specific observation grid, fold allocation, model labels and sensitivity scenarios. For new datasets use the general screening command above. The public repository includes analysis and measurement code, tests and synthetic inputs. Original observations, images, coded records, model weights and network training infrastructure are outside this distribution.

## Tests

```sh
python -m unittest discover -s tests -v
```

The imaging tests run when all optional dependencies are available. The remaining tests cover grouped calibration, ties, missing measurements, malformed inputs, checksum failure and a complete synthetic replay.

## License

[MIT](LICENSE) for the code and synthetic examples in this repository. External datasets, model weights and dependencies retain their own terms.
