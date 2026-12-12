# E2: Parameter study σd × σr (Tomasi & Manduchi 1998, Fig. 3)

Reproduce with `python -m src.param_experiments` (no randomness, about 20 seconds). Numbers: `e2_results.md`.

**Detail kept** (mean gradient of output / input; 1 = all fine structure kept):

| σd \ σr | 10 | 30 | 100 | 300 | Gaussian (σr → ∞) |
|---|---|---|---|---|---|
| 1 | 0.90 | 0.82 | 0.73 | 0.71 | 0.71 |
| 3 | 0.84 | 0.69 | 0.49 | 0.44 | 0.43 |
| 10 | **0.85** | **0.68** | 0.34 | 0.23 | 0.22 |

**Contrast** (standard deviation of output / input; below 1 = squeezed histogram):

| σd \ σr | 10 | 30 | 100 | 300 | Gaussian (σr → ∞) |
|---|---|---|---|---|---|
| 1 | 1.00 | 1.00 | 0.99 | 0.98 | 0.98 |
| 3 | 1.00 | 0.99 | 0.96 | 0.95 | 0.95 |
| 10 | 1.00 | 0.99 | 0.92 | 0.88 | 0.88 |

**Setup.**
- **Image:** skimage `camera`, 256 × 256 crop (the photographer and his camera), no noise.
- **Parameters:** the paper's Fig. 3 values, σd ∈ {1, 3, 10} pixels and σr ∈ {10, 30, 100, 300} gray levels. The extra Gaussian column is the bilateral filter with σr = 10⁶, where s = 1 everywhere.
- **Figures:**
  - `e2_grid.png`: the grid
  - `e2_grid_zoom.png`: the same grid, zoomed on the camera
  - `e2_detail_curves.png`: detail kept as σd grows
  - `e2_histograms.png`: gray-level histograms at σr = 100

**Interpretation.**
- **σr → ∞ is the Gaussian.** The σr = 300 column is almost identical to the Gaussian column (detail 0.23 vs 0.22 at σd = 10). Even the largest possible difference, 255 gray levels, still gets s = exp(−½ (255/300)²) ≈ 0.70, so nothing counts as an edge.
- **A wider window does not always blur more.** With σr = 10 or 30, raising σd from 3 to 10 leaves the detail unchanged (0.84 → 0.85, 0.69 → 0.68); `e2_detail_curves.png` shows these two lines flattening out. The far pixels that a wider window adds have a different gray value, so their range weight s is close to zero and they cannot blur the edges. With a large σr there is no such stop, and the curves keep falling with the Gaussian.
- **"Hazy" means a squeezed histogram.** At σd = 10 the window is almost flat (c ≈ 0.84 even 6 pixels away), so the filter behaves like a range filter: every pixel is pulled toward the gray levels that are common around it. The darkest and brightest tones move toward the middle (`e2_histograms.png`), so the contrast drops (0.92 at σr = 100, 0.88 at σr = 300) and the image looks hazy. With a small σr this effect is tiny (0.99–1.00).
- **σr decides what counts as an edge, σd only how far we look.** A neighbor with a difference above 3σr is ignored whatever σd is. The test `test_small_sigma_r_keeps_step_for_any_sigma_d` checks exactly this: a 150-level step stays untouched with σr = 10 for σd = 1, 3 and 6.

**Limits.**
- **Clean image only.** With noise, a small σr also keeps the noise (see E6, where the best σr is about 2–3 × the noise σ).
- **Our own measures.** "Detail" and "contrast" are simple measures we chose; the paper describes Fig. 3 only in words.
- **Window size.** The window radius is ⌈2σd⌉ as in the rest of the project, so σd = 10 uses a 41 × 41 window.
