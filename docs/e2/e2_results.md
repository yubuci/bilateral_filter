Detail kept (mean gradient of output / input):

| sigma_d \ sigma_r | 10 | 30 | 100 | 300 | Gaussian (sigma_r -> inf) |
|---|---|---|---|---|---|
| 1 | 0.90 | 0.82 | 0.73 | 0.71 | 0.71 |
| 3 | 0.84 | 0.69 | 0.49 | 0.44 | 0.43 |
| 10 | 0.85 | 0.68 | 0.34 | 0.23 | 0.22 |

Contrast (std of output / input; below 1 = squeezed histogram):

| sigma_d \ sigma_r | 10 | 30 | 100 | 300 | Gaussian (sigma_r -> inf) |
|---|---|---|---|---|---|
| 1 | 1.00 | 1.00 | 0.99 | 0.98 | 0.98 |
| 3 | 1.00 | 0.99 | 0.96 | 0.95 | 0.95 |
| 10 | 1.00 | 0.99 | 0.92 | 0.88 | 0.88 |

Image: skimage 'camera', crop rows 40:296, cols 150:406, no noise.
Gaussian column = bilateral with sigma_r = 1e+06 (s = 1 everywhere).
