# E7: Why does cv2.bilateralFilter differ from ours?

Reproduce with `python -m src.opencv_experiments` (fixed seed, about 15 seconds). All numbers: `e7_results.md`.

The notebook (section 9) shows that our filter and `cv2.bilateralFilter` give almost the same image. Here we find **where the small remaining difference comes from**: we change our filter one step at a time until it matches OpenCV. `cv2.bilateralFilter` is only a reference; our results never come from it.

**Gray** (`camera`, 512 × 512, 8-bit noise σ = 15, σd = 3, σr = 40, d = 13):

| Our version | Reference | MAE | Max | PSNR between them |
|---|---|---|---|---|
| square window (`bilateral_gray`) | OpenCV, uint8 | 0.357 | 4.69 | 54.9 dB |
| square window (`bilateral_gray`) | OpenCV, float32 | 0.257 | 5.06 | 57.2 dB |
| circular window | OpenCV, uint8 | 0.250 | 0.50 | 58.9 dB |
| **circular window** | **OpenCV, float32** | **0.0000** | **0.000** | **136.5 dB** |

**Color** (`astronaut` 256 × 256 crop, 8-bit noise σ = 10, same σd and σr in RGB):

| Our version | Reference | MAE | Max |
|---|---|---|---|
| Euclidean (L2) color distance, square | OpenCV, uint8 | 1.528 | 27.57 |
| L1 color distance, square | OpenCV, uint8 | 0.302 | 4.52 |
| **L1 color distance, circular** | **OpenCV, uint8** | **0.250** | **0.50** |

**Run time** (seconds, best of 3; naive measured only on 128 × 128):

| Size | naive | fast | fast + LUT | cv2.bilateralFilter |
|---|---|---|---|---|
| 128 × 128 | 0.179 | 0.026 | 0.012 | 0.0007 |
| 256 × 256 | – | 0.102 | 0.058 | 0.0023 |
| 512 × 512 | – | 0.996 | 0.713 | 0.0098 |

Times depend on the computer; the ratios are what matters.

**Interpretation.**
- **The gray difference comes only from the window shape.**
  - OpenCV uses only the offsets inside a circle of radius r; we use the full (2r + 1)² square.
  - After we drop the square's corners, our output equals OpenCV's float32 output to within float32 precision (PSNR 136.5 dB between them).
  - With 8-bit input, OpenCV rounds its output to whole gray levels, so the difference is at most 0.5. Rounding is the only difference left.
  - This also checks our implementation: an independent C++ implementation gives the same numbers.
- **For color, OpenCV uses the L1 distance in RGB, not Euclidean and not Lab.**
  - With our Euclidean RGB distance, the difference reaches 27.6 gray levels at edges (`e7_color_diff.png`).
  - With |ΔR| + |ΔG| + |ΔB|, the difference falls to 4.5, and with the circular window to 0.5 (rounding only).
  - So OpenCV's color filter is neither the paper's CIE-Lab version nor its RGB-separate version: it uses one weight for all three channels, but measures the distance in RGB.
- **Borders match.** BORDER_REFLECT_101 is the same as `np.pad(mode="reflect")`. With the circular window the difference is ~0 on the border too, so no extra border error exists.
- **Quality is the same.** Against the clean image, the square window gives 30.02 dB and the circular window 30.08 dB. The corner pixels carry very small weights (c ≈ 0.02 at the corners), so the window shape barely changes the result.
- **Why OpenCV is 40–100× faster.**
  - It is written in C++ and uses lookup tables for both c and s.
  - It runs on several CPU cores with SIMD instructions.
  - It skips the window corners (113 instead of 169 offsets for r = 6, a third fewer).
  - Our LUT version is about 1.4–2.2× faster than our fast version, so the remaining gap is mostly compiled code and parallelism, not the algorithm.

**Limits.**
- **Not checked from the source.** We did not read OpenCV's source code line by line. The reasons above are confirmed by experiment (the difference goes to the rounding level), which is what the plan asked for.
- **One parameter set.** The timing is for σd = 3 (13 × 13 window); larger windows make our filter slower in proportion to the window area.
