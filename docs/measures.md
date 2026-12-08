# Timing (gray bilateral filter, σd = 3, σr = 40, 8-bit noisy camera image, best of 3 runs)

| Size    | naive   | fast (vectorized) | fast + LUT | LUT speedup |
|---------|---------|-------------------|------------|-------------|
| 128x128 | 0.131 s | 0.019 s           | 0.011 s    | 1.68x       |
| 512x512 | –       | 0.770 s           | 0.556 s    | 1.38x       |

- fast vs. naive (128x128): about 7x faster
- naive on 512x512 was not measured (too slow)
- LUT output is identical to the fast version (max difference 0)