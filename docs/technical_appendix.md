# Technical appendix: processing recipe

How this repository processes an image pair, and what to record when the images come from a real experiment.

## Processing pipeline

1. **Pre-processing.** Synthetic images need none. For real images: subtract a background (minimum or mean over the run), apply a high-pass filter, and mask solid bodies and reflections.
2. **First pass.** 64 px interrogation windows with 50% overlap. Each window pair is cross-correlated with FFTs after removing its mean; the displacement is the correlation peak, refined with a three-point Gaussian fit in each direction.
3. **Validation.** Normalised median test on the 3 × 3 neighbourhood (threshold 2, ε = 0.1 px). Flagged vectors are replaced by the median of their valid neighbours.
4. **Further passes.** The validated field is interpolated to the next, finer grid and rounded to whole pixels; window B is offset by that amount, so only a small residual is left to correlate. Windows shrink 64 → 32 → 16 px.
5. **Masking.** Windows more than half inside a solid body are not processed and are reported as masked.
6. **Post-processing.** Mean and RMS fields, vorticity and Q-criterion from the validated field, and phase averaging if the flow is periodic.

## Acquisition metadata to record for real images

- Camera model, resolution and pixel pitch
- Lens focal length, aperture and working distance (gives the magnification, m/px)
- Frame rate, exposure time and the inter-frame time dt
- Laser sheet thickness, pulse energy and timing jitter
- Seeding particle type and the particle-image density (particles per pixel)
- Geometry, free-stream velocity and Reynolds number

## Rules of thumb used in the synthetic tests

- Particle-image diameter 2 to 3 px avoids peak locking (see `figures/peak_locking.png`).
- About 0.02 particles per pixel gives roughly 20 particles in a 32 px window.
- Keep the in-plane displacement below a quarter of the window size on the first pass.
