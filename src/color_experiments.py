"""E4 - Color edge experiment (Ogrenci 2). Paper: Tomasi & Manduchi 1998, Fig. 6, Section 5.

Question: at a red/blue edge, which filter keeps the in-between "purple band" narrow?
    (a) input  (b) Gaussian  (c) bilateral on R, G, B separately  (d) bilateral in CIE-Lab

How to run (from the repo root, inside .venv):
    python -m src.color_experiments          -> runs E4 and E5, saves into docs/e4/ and docs/e5/
    python -m src.color_experiments e5       -> only E5
In the notebook (Ogrenci 3 merges it):
    from src.color_experiments import run_e4
    results = run_e4()                       # shows the figures and prints the table

Every number in the slides/report comes from run_e4(), so it is reproducible (fixed seeds).
"""
import os
import sys
import time

import cv2  # only cv2.filter2D (generic convolution, allowed by the brief)
import matplotlib.pyplot as plt
import numpy as np
from skimage import data
from skimage.color import rgb2lab

from .bilateral import gaussian_kernel, bilateral_rgb_separate, bilateral_lab, iterate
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


# =============================================================================
# E5 - Iteration (paper Fig. 7): repeating the Lab bilateral filter flattens
# regions into uniform color patches while edges stay sharp -> cartoon look.
# =============================================================================

PARAMS_E5 = {
    "sigma_d": 3,          # same values as the paper's Fig. 7
    "sigma_r_lab": 10,     # Delta E
    "n_iter": 5,
}

# Images and crops. Crop = (row0, row1, col0, col1), a zoom for the slides.
E5_IMAGES = {
    "astronaut": (30, 230, 140, 340),   # the face: flat patches are easiest to see here
    "coffee": (60, 260, 130, 330),      # cup rim + saucer + wood texture
}


def count_colors(img_rgb):
    """Number of distinct colors, after rounding to 8-bit (like a saved image).

    Fewer colors = more pixels share exactly the same color = flatter patches.
    Note: plain blurring ALSO lowers this number (it averages noise away), so
    always read it together with the pictures, which show whether edges survived.
    """
    pixels = np.clip(np.round(img_rgb), 0, 255).astype(np.uint8).reshape(-1, 3)
    # unique ROWS (axis=0) = unique (R, G, B) triples, not unique single numbers
    return len(np.unique(pixels, axis=0))


def run_e5(save_dir="docs/e5", show=True):
    """Run E5 on astronaut and coffee. Returns {image: [colors after 0..n passes]}."""
    p = PARAMS_E5
    os.makedirs(save_dir, exist_ok=True)
    counts = {}
    seconds_per_pass = {}

    for name, (r0, r1, c0, c1) in E5_IMAGES.items():
        img = getattr(data, name)().astype(np.float64)   # e.g. data.astronaut()

        # Apply the filter one pass at a time (this is exactly what iterate()
        # does), so we can record the color count and keep the result after
        # pass 1 and after pass n.
        history = [count_colors(img)]
        out = img
        start = time.perf_counter()
        for k in range(1, p["n_iter"] + 1):
            out = bilateral_lab(out, p["sigma_d"], p["sigma_r_lab"])
            history.append(count_colors(out))
            if k == 1:
                one_pass = out
        seconds_per_pass[name] = (time.perf_counter() - start) / p["n_iter"]
        counts[name] = history

        # Contrast: Gaussian applied n times = one Gaussian with sigma_d * sqrt(n).
        # It only gets blurrier; edges disappear. Here iterate() does the loop.
        gauss_n = iterate(gaussian_rgb, img, p["n_iter"], sigma_d=p["sigma_d"])

        panels = {
            "input": img,
            "bilateral Lab, 1 pass": one_pass,
            f"bilateral Lab, {p['n_iter']} passes": out,
            f"Gaussian, {p['n_iter']} passes": gauss_n,
        }
        fig = _plot_row(panels, f"E5: {name} (sigma_d={p['sigma_d']}, sigma_r={p['sigma_r_lab']} Delta E)")
        fig.savefig(os.path.join(save_dir, f"e5_{name}.png"), dpi=120)

        zoom = {k: v[r0:r1, c0:c1] for k, v in panels.items()}
        fig = _plot_row(zoom, f"E5: {name}, zoomed")
        fig.savefig(os.path.join(save_dir, f"e5_{name}_zoom.png"), dpi=120)

    # Color count vs number of passes, one line per image.
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, history in counts.items():
        ax.plot(range(len(history)), history, marker="o", label=name)
    ax.set_xlabel("number of bilateral passes")
    ax.set_ylabel("distinct colors (8-bit RGB)")
    ax.set_title("E5: colors left after each pass")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "e5_color_count.png"), dpi=120)

    # Table in Markdown, ready for the report.
    n = p["n_iter"]
    lines = ["| Image | " + " | ".join(f"{k} passes" for k in range(n + 1)) + " | change | s/pass |",
             "|---|" + "---|" * (n + 3)]
    for name, history in counts.items():
        change = 100 * (history[-1] - history[0]) / history[0]
        lines.append(f"| {name} | " + " | ".join(f"{c:,}" for c in history)
                     + f" | {change:+.0f} % | {seconds_per_pass[name]:.1f} |")
    lines += ["", "Parameters: " + ", ".join(f"{k}={v}" for k, v in p.items())
              + ". Colors = unique (R,G,B) after rounding to 8-bit."]
    table = "\n".join(lines)
    with open(os.path.join(save_dir, "e5_color_counts.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(table)

    if show:
        plt.show()
    else:
        plt.close("all")
    return counts


def _plot_row(panels, title):
    """Helper: one row of images with titles (used by E5)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.4))
    for ax, (name, img) in zip(axes, panels.items()):
        ax.imshow(np.clip(img, 0, 255).astype(np.uint8))
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # Running as a script: just save, don't open windows.
    # "python -m src.color_experiments e5" runs only E5; no argument runs both.
    which = sys.argv[1:] or ["e4", "e5"]
    if "e4" in which:
        run_e4(show=False)
    if "e5" in which:
        run_e5(show=False)
