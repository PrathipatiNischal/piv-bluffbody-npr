# piv-bluffbody-npr

[![tests](https://github.com/PrathipatiNischal/piv-bluffbody-npr/actions/workflows/tests.yml/badge.svg)](https://github.com/PrathipatiNischal/piv-bluffbody-npr/actions/workflows/tests.yml)

Particle image velocimetry (PIV), written to be read and checked. The pipeline uses
FFT cross-correlation, multi-pass window offsetting, sub-pixel Gaussian peak fitting and
normalised-median validation. It is tested on synthetic image pairs where the exact
answer is known, including flow past a cylinder, the simplest bluff body.

![Synthetic particle image, measured displacement and error around a cylinder](figures/cylinder_validation.png)

## Results on synthetic images

Each case renders a particle-image pair from an analytic displacement field and compares
the processed vectors with that exact field at every window centre. Full table:
[`results/validation_summary.md`](results/validation_summary.md).

| Flow | Windows (px) | RMS error (px) | Vectors replaced |
| --- | --- | ---: | ---: |
| Uniform shift (3.3, 1.7) px | 64 → 32 | 0.054 | 0.0% |
| Lamb–Oseen vortex, 6 px peak | 64 | 0.333 | 1.3% |
| Lamb–Oseen vortex, 6 px peak | 64 → 32 → 16 | 0.139 | 0.4% |
| Cylinder, potential flow, U = 4 px | 64 | 0.461 | 2.5% |
| Cylinder, potential flow, U = 4 px | 64 → 32 → 16 | 0.113 | 0.6% |

What the numbers show:

- **Gradients need smaller windows.** In the vortex and around the cylinder, one 64 px pass
  averages the velocity gradient across the window. Two more passes with window offsetting
  cut the RMS error by 58% for the vortex and 75% for the cylinder.
- **Uniform flow does not.** With no gradient, smaller windows only hold fewer particles,
  so the random error rises from 0.04 px to 0.10 px.
- **The errors that remain sit next to the body**, where windows are partly masked and the
  flow turns fastest.

![RMS error by number of correlation passes](figures/error_by_passes.png)

### Peak locking

Sweeping the sub-pixel part of a uniform shift shows the classic bias towards whole
pixels. With 1.0 px particle images the mean error reaches 0.17 px. With 2.6 px images it
stays within ±0.04 px, which is why 2 to 3 px particle images are the usual target.

![Mean error against sub-pixel displacement for two particle-image sizes](figures/peak_locking.png)

### Cross-check with OpenPIV

`scripts/openpiv_tutorial.py` processes the same cylinder pair with
[OpenPIV](https://github.com/OpenPIV/openpiv-python). Away from the body, OpenPIV
(single pass, 32 px) gives an RMS error of 0.058 px and this code (64 → 32 px) gives 0.043 px,
so the two agree.

## Method

| Step | What happens |
| --- | --- |
| Correlation | Mean-subtracted windows are cross-correlated with FFTs (`piv/correlation.py`). |
| Sub-pixel peak | A three-point Gaussian fit in x and y around the integer peak. |
| Signal-to-noise | Ratio of the highest to the second-highest correlation peak. |
| Multi-pass | Each pass interpolates the previous field to a finer grid, rounds it to whole pixels and offsets window B by it. |
| Validation | Normalised median test on the 3 × 3 neighbourhood, threshold 2, ε = 0.1 px (Westerweel and Scarano, 2005). Flagged vectors are replaced by their neighbours' median. |
| Masking | Windows more than half inside a solid body are skipped. |
| Synthetic images | Gaussian particle images, about 0.02 particles per pixel, moved through the field with a midpoint step, plus 2% noise (`piv/synthetic.py`). |

The analytic fields are in `piv/flows.py`: a uniform shift, a Lamb–Oseen vortex, and inviscid
potential flow past a cylinder, with velocity

u = U [1 − R² (x² − y²) / r⁴],  v = −2 U R² x y / r⁴

## Run it

```bash
pip install -r requirements.txt
python scripts/run_validation.py   # figures/ and results/validation_summary.md
pytest -q                          # 7 tests, about a second
pip install openpiv && python scripts/openpiv_tutorial.py   # optional cross-check
```

To process your own pair, `python scripts/openpiv_tutorial.py frame_a.tif frame_b.tif`, or
call `piv.piv_multipass(a, b, windows=(64, 32, 16))` on two NumPy arrays.

## Repository layout

```
piv/                 the PIV code: flows, synthetic images, correlation, validation, metrics
scripts/             validation run and OpenPIV cross-check
tests/               unit tests (run on every push by GitHub Actions)
figures/, results/   outputs of scripts/run_validation.py
docs/                processing recipe and an uncertainty-note template
```

## Limits

- **Synthetic images only.** Real images add out-of-plane motion, uneven illumination and
  background noise, so these errors are a lower bound.
- **Potential flow has no wake.** The cylinder case has no separation or vortex shedding;
  it tests the processing near a body, not the physics of a bluff-body wake.
- **Window offsetting, not window deformation.** Strong gradients within a window still
  bias the result; image deformation is the next step.
- **Errors are measured, not predicted.** The code does not yet estimate the uncertainty of
  each vector from the correlation itself.

## References

- Westerweel, J. and Scarano, F. (2005) Universal outlier detection for PIV data. *Experiments in Fluids* 39, 1096–1100.
- Westerweel, J. (1997) Fundamentals of digital particle image velocimetry. *Measurement Science and Technology* 8, 1379–1392.
- Raffel, M., Willert, C. E., Scarano, F., Kähler, C. J., Wereley, S. T. and Kompenhans, J. (2018) *Particle Image Velocimetry: A Practical Guide*, 3rd edn. Springer.

## Licence

MIT. See [LICENSE](LICENSE).
