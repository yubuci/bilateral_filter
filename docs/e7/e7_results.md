Gray: skimage 'camera' 512x512, 8-bit noise sigma=15, sigma_d=3, sigma_r=40, d=13

| Our version | Reference | MAE | Max | PSNR between them (dB) |
|---|---|---|---|---|
| ours, square window (bilateral_gray) | OpenCV uint8 | 0.3569 | 4.689 | 54.9 |
| ours, square window (bilateral_gray) | OpenCV float32 | 0.2565 | 5.059 | 57.2 |
| ours, circular window | OpenCV uint8 | 0.2503 | 0.500 | 58.9 |
| ours, circular window | OpenCV float32 | 0.0000 | 0.000 | 136.5 |

PSNR against the clean image:

| Output | PSNR (dB) |
|---|---|
| noisy input | 24.79 |
| ours, square window (bilateral_gray) | 30.02 |
| ours, circular window | 30.08 |
| OpenCV uint8 | 30.07 |
| OpenCV float32 | 30.08 |

Color: skimage 'astronaut' crop (0, 256, 0, 256), 8-bit noise sigma=10, same sigma_d / sigma_r (RGB)

| Our version | Reference | MAE | Max | PSNR between them (dB) |
|---|---|---|---|---|
| ours, L2 distance, square | OpenCV uint8 | 1.5279 | 27.568 | 40.9 |
| ours, L1 distance, square | OpenCV uint8 | 0.3024 | 4.519 | 56.7 |
| ours, L1 distance, circular | OpenCV uint8 | 0.2496 | 0.500 | 58.9 |

Run time in seconds (best of 3; naive: 1 run, only up to 128x128):

| Size | naive | fast | fast + LUT | cv2.bilateralFilter | OpenCV vs fast |
|---|---|---|---|---|---|
| 128x128 | 0.179 | 0.026 | 0.012 | 0.0007 | 39x |
| 256x256 | - | 0.102 | 0.058 | 0.0023 | 45x |
| 512x512 | - | 0.996 | 0.713 | 0.0098 | 101x |
