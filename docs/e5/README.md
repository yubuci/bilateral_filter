# E5: Iteration (Tomasi & Manduchi 1998, Fig. 7)

Reproduce with `python -m src.color_experiments e5`. Numbers: `e5_color_counts.md`.

Setup: Lab bilateral filter with the paper's parameters (σd = 3, σr = 10 ΔE), applied 5 times in a row. For contrast, a Gaussian filter (σd = 3) is also applied 5 times.

| Image | Distinct colors: input | 1 pass | 5 passes | Change |
|---|---|---|---|---|
| astronaut | 113,382 | 78,485 | 57,531 | −49 % |
| coffee | 94,478 | 49,641 | 32,432 | −66 % |

Time: about 1 s per pass on a 512×512 image.

**Interpretation.** Each pass averages pixels only with neighbours of similar color, so the inside of every region gets flatter, while pixels across an edge keep a near-zero weight. Since flatter regions look even more similar on the next pass, the effect builds up: after 5 passes the face, hair and background of the astronaut are uniform color patches with sharp borders, the cartoon-like look of the paper's Fig. 7. The number of distinct colors falls with every pass, quickly at first and then more slowly. Applying the Gaussian 5 times is equivalent to one Gaussian with σ·√5, so it only blurs further and the edges disappear. The bilateral filter cannot be collapsed this way, because its weights depend on the image, which changes every pass (it is nonlinear).

**Limits.** Fine detail inside a region is lost (the mouth and freckles fade). Curved edges become jagged and stair-stepped after several passes (visible on the hair outline and the cup rim). Each pass costs a full filter run. The color count also drops under plain blurring, so it has to be read together with the pictures, which show whether the edges survived.
