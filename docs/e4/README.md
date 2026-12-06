# E4: Color edge (Tomasi & Manduchi 1998, Fig. 6)

Reproduce with `python -m src.color_experiments` (fixed seed). Numbers: `e4_band_widths.md`.

| Filter | Band width (px) |
|---|---|
| (a) input | 5.7 |
| (b) Gaussian | 10.0 |
| (c) bilateral, RGB separate | 5.6 |
| (d) bilateral, CIE-Lab | 4.3 |

Setup: 64×96 red/blue edge, blur σ = 2, noise σ = 8. All filters use σd = 3; σr = 50 gray levels (RGB-separate) and σr = 10 ΔE (Lab). A pixel counts as "band" if its ΔE to both pure red and pure blue is above 10, within ±15 px of the edge.

**Interpretation.** The Gaussian filter almost doubles the pink/purple transition band (5.7 → 10 px), because it averages red and blue pixels across the edge. Filtering R, G and B separately with the bilateral filter removes the noise and keeps the edge sharp, but the band stays the same width (5.6 px): each channel judges "similarity" on its own, so the mixed pixels are kept. Filtering in CIE-Lab with one ΔE-based weight narrows the band to 4.3 px, since half-purple pixels are now treated as dissimilar to both sides and get pulled toward one of them. On the astronaut crop, the Gaussian blurs away the mission patch's text, while both bilateral versions keep it readable.

**Limits.** The RGB-separate vs Lab difference is modest (about 1.3 px) at these settings. The band width depends on our own threshold definition (the paper gives no number) and on σr.
