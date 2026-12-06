"""E4 - Color edge experiment (Ogrenci 2). Paper: Tomasi & Manduchi 1998, Fig. 6, Section 5.

Question: at a red/blue edge, which filter keeps the in-between "purple band" narrow?
    (a) input  (b) Gaussian  (c) bilateral on R, G, B separately  (d) bilateral in CIE-Lab

How to run (from the repo root, inside .venv):
    python -m src.color_experiments          -> saves figures + table into docs/e4/
In the notebook (Ogrenci 3 merges it):
    from src.color_experiments import run_e4
    results = run_e4()                       # shows the figures and prints the table

Every number in the slides/report comes from run_e4(), so it is reproducible (fixed seeds).
"""
import os

import cv2  # only cv2.filter2D (generic convolution, allowed by the brief)
import matplotlib.pyplot as plt
import numpy as np
from skimage import data
from skimage.color import rgb2lab

from .bilateral import gaussian_kernel, bilateral_rgb_separate, bilateral_lab
from .utils import make_color_edge

# ---------------------------------------------------------------------------
# Parameters: one place, so slides, report and figures always agree.
# sigma_r is in DIFFERENT units for the two bilateral versions:
#   RGB-separate -> gray levels (0-255),  Lab -> Delta E (L is 0-100).
# ---------------------------------------------------------------------------
PARAMS = {
    "sigma_d": 3,             # pixels, same for all three filters (fair comparison)
    "sigma_r_rgb": 50,        # gray levels
    "sigma_r_lab": 10,        # Delta E
    "edge_blur": 2.0,         # soft edge, like a real photo -> a band exists in the input
    "edge_noise": 8.0,        # mild noise on every channel
    "astro_noise": 10.0,
    "seed": 0,
}

RED = (255, 0, 0)
BLUE = (0, 0, 255)


def gaussian_rgb(img_rgb, sigma_d, radius=None):
    """Plain Gaussian smoothing of each channel (the domain filter alone, Eq. 1-2).

    Built from OUR gaussian_kernel (normalized to sum 1) + cv2.filter2D, not
    cv2.GaussianBlur. TODO: switch to Ogrenci 3's baselines.py when it exists,
    so the whole project uses one Gaussian baseline.
    """
    k = gaussian_kernel(sigma_d, radius)
    k = k / k.sum()  # weights must sum to 1, otherwise brightness changes
    return cv2.filter2D(img_rgb, -1, k, borderType=cv2.BORDER_REFLECT_101)


def _rgb_to_lab(img_rgb):
    """Our images are [0, 255]; rgb2lab wants [0, 1]."""
    return rgb2lab(np.clip(img_rgb, 0, 255) / 255.0)


def band_width(img_rgb, left=RED, right=BLUE, threshold=10.0, half_window=15):
    """Average width (pixels) of the transition band at a vertical edge in the middle.

    Our definition (the paper gives none, so we state ours in the report):
    a pixel is "in the band" if its color differs by more than `threshold` Delta E
    from BOTH pure sides, i.e. it looks like neither red nor blue (pink/purple).
    Delta E < ~10 is roughly "looks like the same color" to a person.

    We only count within +-half_window pixels of the edge, so a stray noisy pixel
    far away in a flat region is not counted as "band". Result = mean over rows.
    """
    lab = _rgb_to_lab(img_rgb)
    lab_left = _rgb_to_lab(np.array([[left]], dtype=np.float64))[0, 0]
    lab_right = _rgb_to_lab(np.array([[right]], dtype=np.float64))[0, 0]

    d_left = np.linalg.norm(lab - lab_left, axis=2)    # Delta E to pure left color
    d_right = np.linalg.norm(lab - lab_right, axis=2)  # Delta E to pure right color
    in_band = (d_left > threshold) & (d_right > threshold)

    mid = img_rgb.shape[1] // 2
    window = in_band[:, mid - half_window: mid + half_window]
    return window.sum(axis=1).mean()


def apply_all_filters(img_rgb, p=PARAMS):
    """The four panels of Fig. 6: input, Gaussian, RGB-separate, Lab."""
    return {
        "(a) input": img_rgb,
        "(b) Gaussian": gaussian_rgb(img_rgb, p["sigma_d"]),
        "(c) bilateral, RGB separate": bilateral_rgb_separate(
            img_rgb, p["sigma_d"], p["sigma_r_rgb"]),
        "(d) bilateral, CIE-Lab": bilateral_lab(
            img_rgb, p["sigma_d"], p["sigma_r_lab"]),
    }


def plot_panels(results, title, zoom=None):
    """1x4 panel figure. zoom=(r0, r1, c0, c1) shows a magnified crop instead."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, (name, img) in zip(axes, results.items()):
        shown = img if zoom is None else img[zoom[0]:zoom[1], zoom[2]:zoom[3]]
        # 'nearest' = no smoothing by matplotlib, so we see the real pixels
        ax.imshow(np.clip(shown, 0, 255).astype(np.uint8), interpolation="nearest")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_ab_profiles(results, row):
    """a* and b* along one row across the edge. Red has a* > 0, blue has b* < 0.

    A steep jump = sharp edge with a narrow band; a slow ramp = wide band.
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 4))
    for name, img in results.items():
        lab = _rgb_to_lab(img)
        ax_a.plot(lab[row, :, 1], label=name)
        ax_b.plot(lab[row, :, 2], label=name)
    ax_a.set_title(f"a* along row {row}")
    ax_b.set_title(f"b* along row {row}")
    for ax in (ax_a, ax_b):
        ax.set_xlabel("column (pixels)")
        ax.grid(alpha=0.3)
    ax_a.legend(fontsize=8)
    fig.tight_layout()
    return fig


def run_e4(save_dir="docs/e4", show=True):
    """Run the whole E4 experiment. Returns a dict {filter name: band width in px}."""
    p = PARAMS
    os.makedirs(save_dir, exist_ok=True)

    # 1) Synthetic red/blue edge -> exact, measurable, like the paper's Fig. 6
    edge = make_color_edge(64, 96, RED, BLUE, blur_sigma=p["edge_blur"],
                           noise_sigma=p["edge_noise"], seed=p["seed"])
    edge_results = apply_all_filters(edge, p)
    widths = {name: band_width(img) for name, img in edge_results.items()}

    fig1 = plot_panels(edge_results, "E4: red/blue edge (zoomed around the edge)",
                       zoom=(16, 48, 32, 64))
    fig2 = plot_ab_profiles(edge_results, row=32)

    # 2) Real image: purple mission patch on the orange suit (astronaut)
    rng = np.random.default_rng(p["seed"])
    astro = data.astronaut().astype(np.float64)[330:460, 120:250]
    astro = np.clip(astro + rng.normal(0, p["astro_noise"], astro.shape), 0, 255)
    fig3 = plot_panels(apply_all_filters(astro, p),
                       "E4: astronaut, mission patch on suit (noise sigma = 10)")

    fig1.savefig(os.path.join(save_dir, "e4_edge_panels.png"), dpi=120)
    fig2.savefig(os.path.join(save_dir, "e4_ab_profiles.png"), dpi=120)
    fig3.savefig(os.path.join(save_dir, "e4_astronaut_panels.png"), dpi=120)

    # 3) Table as Markdown, so it can be pasted into the report/README as-is
    lines = ["| Filter | Band width (px) |", "|---|---|"]
    lines += [f"| {name} | {w:.1f} |" for name, w in widths.items()]
    lines += ["", "Parameters: " + ", ".join(f"{k}={v}" for k, v in p.items()),
              "Band = pixels with Delta E > 10 from both pure red and pure blue, "
              "within +-15 px of the edge, averaged over rows."]
    table = "\n".join(lines)
    with open(os.path.join(save_dir, "e4_band_widths.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(table)

    if show:
        plt.show()
    else:
        plt.close("all")
    return widths


if __name__ == "__main__":
    # Running as a script: just save, don't open windows.
    run_e4(show=False)
