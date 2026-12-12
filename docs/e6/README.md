# E6: Denoising comparison (bilateral vs Gaussian vs median)

Reproduce with `python -m src.denoise_experiments` (fixed seed, about 1 minute). Full table: `e6_results.md`.

| Noise σ | Filter | Best parameters | PSNR (dB) | SSIM | Edge PSNR (dB) |
|---|---|---|---|---|---|
| 10 | (noisy input) | – | 28.23 | 0.610 | 28.18 |
| 10 | Gaussian | σd = 0.5 | 31.03 | 0.744 | 28.49 |
| 10 | Median 3×3 | | 29.27 | 0.753 | 24.58 |
| 10 | Median 5×5 | | 27.68 | 0.753 | 21.21 |
| 10 | **Bilateral** | σd = 2, σr = 20 | **32.84** | **0.872** | **28.64** |
| 20 | (noisy input) | – | 22.40 | 0.367 | 22.22 |
| 20 | Gaussian | σd = 1 | 27.98 | 0.697 | 22.19 |
| 20 | Median 3×3 | | 26.95 | 0.574 | 23.03 |
| 20 | Median 5×5 | | 26.85 | 0.661 | 20.80 |
| 20 | **Bilateral** | σd = 2, σr = 40 | **29.14** | **0.727** | **24.67** |
| 30 | (noisy input) | – | 19.13 | 0.253 | 18.78 |
| 30 | Gaussian | σd = 1 | 26.54 | 0.589 | 21.69 |
| 30 | Median 3×3 | | 24.79 | 0.440 | 21.59 |
| 30 | Median 5×5 | | 25.79 | 0.563 | 20.23 |
| 30 | **Bilateral** | σd = 2, σr = 90 | **27.17** | **0.686** | **21.86** |

**Setup.**
- **Image and noise:** skimage `camera` (512×512, gray), additive Gaussian noise with σ = 10, 20 and 30, seed 0.
- **Parameter choice:** every filter gets its best parameters per noise level, chosen by PSNR on a small grid:
  - Gaussian: σd ∈ {0.5, 1, 1.5, 2, 3}
  - Median: 3×3 and 5×5
  - Bilateral: σd ∈ {1, 2, 3}, σr ∈ {1, 2, 3, 4} × noise σ
- **Edge PSNR** is the PSNR measured only on the 10 % of pixels with the largest gradient in the clean image. It answers "did the filter keep the edges?".

**Interpretation.**
- **Bilateral wins everywhere.** It has the highest PSNR, SSIM and edge PSNR at every noise level. The gap to the best Gaussian is about 1.8 dB at σ = 10, 1.2 dB at σ = 20 and 0.6 dB at σ = 30.
- **The Gaussian removes noise but not at the edges.** At σ = 20 the Gaussian raises the PSNR by 5.6 dB, yet its edge PSNR stays exactly at the noisy level (22.2 dB): what it gains in flat areas it loses by blurring the edges. The bilateral filter gains 2.5 dB on the edges, because neighbors across an edge get a range weight close to zero. `e6_edge_crops.png` shows the same thing: the hair outline and the camera keep their sharpness only with the bilateral filter.
- **The median is the weakest here.** It is designed for impulse (salt-and-pepper) noise, not Gaussian noise. On this image it also hurts the edges: thin structures such as the tripod legs and the grass are only one or two pixels wide, so they are never the median of the window. The 5×5 median has the lowest edge PSNR at every noise level.
- **σr must grow with the noise** (`e6_sigma_r_curve.png`, σd = 3):
  - The best σr is about 2–3 times the noise σ (20 for σ = 10, about 45 for σ = 20, about 60 for σ = 30).
  - If σr is too small, noise differences count as "edges" and the noise stays.
  - If σr is too large, every curve falls to the same value: the filter has become a Gaussian (paper: σr → ∞).
- **The edge advantage shrinks at strong noise.** At σ = 30 the best bilateral needs σr = 90 to remove the noise. That is close to the contrast of many real edges in the image, so the range weight no longer separates them well (edge PSNR 21.9 vs 21.7 dB for the Gaussian).

**Limits.**
- **Oracle parameter choice.** The parameters are chosen with the clean image, which real data does not have. The rule is the same for every filter, so the comparison is fair, but the absolute numbers are optimistic.
- **One image, one noise type.** With salt-and-pepper noise the median would win (see `tests/test_baselines.py::test_median_removes_salt_pixel`). A single salt pixel survives the bilateral filter, because it is similar to no neighbor.
- **Our own edge metric.** The edge PSNR definition (top 10 % gradients, `np.gradient`) is ours; the paper gives no number.
