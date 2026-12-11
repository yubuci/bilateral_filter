# Bilateral Filtering for Gray and Color Images

**INF605 Image Processing, Final Project, Group 2**
Türk-Alman Üniversitesi, Winter Semester 2026

A from-scratch Python implementation of:

> C. Tomasi and R. Manduchi, "Bilateral Filtering for Gray and Color Images,"
> *Proceedings of the Sixth International Conference on Computer Vision (ICCV)*, 1998, pp. 839–846.

The bilateral filter smooths an image while keeping its edges sharp. Every pixel is replaced by a
weighted average of its neighbors, and each weight is the product of two parts:

- **closeness** *c*: how near the neighbor is in position (controlled by σd, in pixels)
- **similarity** *s*: how close the neighbor is in value (controlled by σr, in gray levels or ΔE)

Neighbors on the other side of an edge have very different values, so their weight is almost zero
and the edge is not blurred.

![Figure 1 reproduction](docs/fig1a_and_fig1c.png)

## What we implemented

All filters are written by us with NumPy. Library functions are used only for general tasks
(loading images, color conversion, metrics) and `cv2.bilateralFilter` only for comparison.

| Part | Content |
| --- | --- |
| Gray filter | Domain kernel *c*, naive bilateral filter (direct formula), vectorized version, lookup-table (LUT) version |
| Color filter | Bilateral filter per RGB channel and in CIE-Lab with one ΔE weight for all three channels; repeated filtering |
| Paper results | Figure 1 (step edge and weights), Figure 6 (color edge), Figure 7 (iteration) |
| Own images | Noisy photo of our cat: Gaussian vs. bilateral |
| Comparison | `cv2.bilateralFilter`: difference map, PSNR, run time |
| Tests | Constant image, unbiasedness (f + a → h + a), naive = fast, LUT = fast, color tests |

## How to run

**1. Clone the repository**

```bash
git clone https://github.com/yubuci/bilateral_filter.git
cd bilateral_filter
```

**2. Create a virtual environment and install the packages**

```bash
python -m venv .venv
```

Activate it:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

Then install:

```bash
pip install -r requirements.txt
```

**3. Run the notebook**

Open `bilateral_filter.ipynb` in Jupyter or VS Code and choose **Restart & Run All**.
The notebook runs from top to bottom without errors and saves its figures to `docs/`.

Optional, the unit tests:

```bash
python -m pytest
```

## Results

**Figure 1b: weights next to an edge.** On the bright side the weights have the bell shape of *c*;
on the dark side they are almost zero.

![Bilateral weights](docs/fig1b_weights.png)

**Why both parts? Our own photo** with Gaussian noise (σ = 15). Closeness only (Gaussian blur)
removes the whiskers together with the noise; closeness × similarity (σd = 3, σr = 40) keeps them.

![Cat comparison](docs/why_both_parts_cat.png)

**Comparison with OpenCV.** Mean difference 0.36 gray levels, nearly the same PSNR
(ours 26.75 dB, OpenCV 26.82 dB, noisy input 24.59 dB). The small differences come from
the window shape (square vs. circular) and OpenCV's quantized range weights.

![OpenCV comparison](docs/opencv_comparison.png)

**Run time** (gray filter, σd = 3, σr = 40, best of 3 runs):

| Size | naive | vectorized | vectorized + LUT |
| --- | --- | --- | --- |
| 128 × 128 | 0.131 s | 0.019 s | 0.011 s |
| 512 × 512 | – | 0.770 s | 0.556 s |

**Color.** Filtering in CIE-Lab gives the narrowest band at a red/blue edge (4.3 px, vs. 10.0 px
for a Gaussian), and applying the Lab filter 5 times gives the cartoon-like look of the paper's
Figure 7. Details: [`docs/e4/`](docs/e4/README.md) and [`docs/e5/`](docs/e5/README.md).

## Repository structure

```
bilateral_filter/
├── bilateral_filter.ipynb   # main notebook: method, experiments, results
├── requirements.txt         # packages
├── images/                  # our own test images (cat.jpeg)
├── src/                     # filter functions used by the notebook
├── tests/                   # unit tests (pytest)
└── docs/                    # saved figures and result tables
```

## Test images

- `images/cat.jpeg`: our own photo
- `camera`, `astronaut`, `coffee`: from `skimage.data`, included with scikit-image (no download needed)
- Synthetic images (noisy step, red/blue edge) are generated in the notebook

## Team

| Member | Work |
| --- | --- |
|Yusuf Burak Cinoğlu ([@yubuci](https://github.com/yubuci)) | Gray filter: kernel, naive, vectorized and LUT versions; tests; Figure 1; cat experiment; OpenCV comparison |
|Yusuf Canbaş ([@Scribebash](https://github.com/Scribebash))| Color filter: RGB-separate and CIE-Lab versions, iteration; color tests; experiments E4 and E5 |
|Yavuz Selim Satır ([@yavuzselimsatr](https://github.com/yavuzselimsatr))| Baselines (Gaussian, median), PSNR/SSIM, parameter experiments, notebook integration |

The use of AI tools is disclosed in detail in our final report.

## License

[MIT](LICENSE)
