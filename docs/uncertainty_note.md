# Uncertainty note (template)

One page per processed run.

| Item | Value |
| --- | --- |
| Run identifier | |
| Magnification (m/px) and dt (s) | |
| Final window size and overlap | |
| Vectors replaced by validation (%) | |
| Random error estimate (px), from synthetic tests at matching density and diameter | |
| Bias from peak locking (px), from the particle-image diameter | |
| Converted to velocity (m/s): error (px) × magnification / dt | |
| Known limitations | |

The synthetic results in `results/validation_summary.md` give a lower bound on the error: real images add out-of-plane motion, uneven illumination and background noise.
