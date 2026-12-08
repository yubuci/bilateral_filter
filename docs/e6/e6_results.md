| Noise sigma | Filter | Best parameters | PSNR (dB) | SSIM | Edge PSNR (dB) |
|---|---|---|---|---|---|
| 10 | (noisy input) | - | 28.23 | 0.610 | 28.18 |
| 10 | Gaussian | sigma_d=0.5 | 31.03 | 0.744 | 28.49 |
| 10 | Median 3x3 | size=3 | 29.27 | 0.753 | 24.58 |
| 10 | Median 5x5 | size=5 | 27.68 | 0.753 | 21.21 |
| 10 | Bilateral | sigma_d=2, sigma_r=20 | 32.84 | 0.872 | 28.64 |
| 20 | (noisy input) | - | 22.40 | 0.367 | 22.22 |
| 20 | Gaussian | sigma_d=1.0 | 27.98 | 0.697 | 22.19 |
| 20 | Median 3x3 | size=3 | 26.95 | 0.574 | 23.03 |
| 20 | Median 5x5 | size=5 | 26.85 | 0.661 | 20.80 |
| 20 | Bilateral | sigma_d=2, sigma_r=40 | 29.14 | 0.727 | 24.67 |
| 30 | (noisy input) | - | 19.13 | 0.253 | 18.78 |
| 30 | Gaussian | sigma_d=1.0 | 26.54 | 0.589 | 21.69 |
| 30 | Median 3x3 | size=3 | 24.79 | 0.440 | 21.59 |
| 30 | Median 5x5 | size=5 | 25.79 | 0.563 | 20.23 |
| 30 | Bilateral | sigma_d=2, sigma_r=90 | 27.17 | 0.686 | 21.86 |

Image: skimage 'camera' (512x512), Gaussian noise, seed=0.
Best parameters = highest PSNR on a grid: Gaussian sigma_d in (0.5, 1.0, 1.5, 2.0, 3.0); median size in (3, 5); bilateral sigma_d in (1, 2, 3), sigma_r = (1, 2, 3, 4) x noise sigma.
Edge PSNR = PSNR on the 10 % of pixels with the largest gradient in the clean image.
