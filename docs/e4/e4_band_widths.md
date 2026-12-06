| Filter | Band width (px) |
|---|---|
| (a) input | 5.7 |
| (b) Gaussian | 10.0 |
| (c) bilateral, RGB separate | 5.6 |
| (d) bilateral, CIE-Lab | 4.3 |

Parameters: sigma_d=3, sigma_r_rgb=50, sigma_r_lab=10, edge_blur=2.0, edge_noise=8.0, astro_noise=10.0, seed=0
Band = pixels with Delta E > 10 from both pure red and pure blue, within +-15 px of the edge, averaged over rows.
