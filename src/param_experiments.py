"""E2 - Parameter study sigma_d x sigma_r (Ogrenci 3). Paper: Tomasi & Manduchi 1998, Fig. 3.

Question: what do the two parameters do, alone and together?
    rows    = sigma_d (how far we look):              1, 3, 10 pixels
    columns = sigma_r (what difference is "similar"): 10, 30, 100, 300 gray levels
Same values as the paper's Fig. 3, on a clean (noise-free) gray image.

The paper only describes Fig. 3 in words. Here we also measure two numbers per cell:
    detail   = mean gradient of the output / mean gradient of the input
               1.0 = all fine structure kept, small = blurred
    contrast = standard deviation of the output / of the input
               1.0 = same gray-level spread, below 1 = histogram squeezed ("hazy")

How to run (from the repo root, inside .venv):
    python -m src.param_experiments          -> saves figures + tables into docs/e2/
In the notebook:
    from src.param_experiments import run_e2
    results = run_e2()

Every number in the slides/report comes from run_e2() (no randomness), so it is reproducible.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from .bilateral import bilateral_gray
from .utils import load_gray

# ---------------------------------------------------------------------------
# Parameters: one place, so slides, report and figures always agree.
# ---------------------------------------------------------------------------
PARAMS = {
    "image": "camera",
    "crop": (40, 296, 150, 406),          # 256 x 256: the photographer and his camera
    "sigma_d": (1, 3, 10),                # pixels (rows of Fig. 3)
    "sigma_r": (10, 30, 100, 300),        # gray levels (columns of Fig. 3)
    "gaussian_sigma_r": 1e6,              # "sigma_r -> infinity": the plain Gaussian
    "curve_sigma_d": (1, 2, 3, 5, 7, 10), # x axis of the detail curve
    "hist_sigma_r": 100,                  # sigma_r used for the histogram figure
    "zoom": (60, 140, 100, 180),          # small part shown magnified (inside the crop)
}


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def mean_gradient(img):
    """Average gradient magnitude (np.gradient = central differences).

    Large on edges and fine texture, zero on flat areas, so it is a simple
    measure of "how much detail" an image has.
    """
    gy, gx = np.gradient(img.astype(np.float64))
    return np.hypot(gx, gy).mean()


def detail_ratio(original, filtered):
    """How much of the original detail survives (1.0 = all of it)."""
    return mean_gradient(filtered) / mean_gradient(original)


def contrast_ratio(original, filtered):
    """Spread of gray levels after / before (1.0 = same, < 1 = squeezed histogram)."""
    return filtered.std() / original.std()


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def run_grid(img, sigma_ds, sigma_rs):
    """Filter img with every (sigma_d, sigma_r) pair.

    Returns {(sigma_d, sigma_r): {"output", "detail", "contrast"}}.
    """
    results = {}
    for sd in sigma_ds:
        for sr in sigma_rs:
            out = bilateral_gray(img, sd, sr)
            results[(sd, sr)] = {"output": out,
                                 "detail": detail_ratio(img, out),
                                 "contrast": contrast_ratio(img, out)}
    return results


def make_table(results, sigma_ds, sigma_rs, key, gaussian=None):
    """Markdown table, rows = sigma_d, columns = sigma_r (+ Gaussian column)."""
    head = "| sigma_d \\ sigma_r | " + " | ".join(str(sr) for sr in sigma_rs)
    head += " | Gaussian (sigma_r -> inf) |" if gaussian else " |"
    lines = [head, "|---" * (len(sigma_rs) + 1 + (1 if gaussian else 0)) + "|"]
    for sd in sigma_ds:
        row = f"| {sd} | " + " | ".join(f"{results[(sd, sr)][key]:.2f}" for sr in sigma_rs)
        row += f" | {gaussian[sd][key]:.2f} |" if gaussian else " |"
        lines.append(row)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_grid(results, sigma_ds, sigma_rs, zoom=None, title="E2: Fig. 3 grid"):
    """3 x 4 grid like the paper's Fig. 3, with detail/contrast under every panel."""
    fig, axes = plt.subplots(len(sigma_ds), len(sigma_rs),
                             figsize=(3.1 * len(sigma_rs), 3.3 * len(sigma_ds)))
    for i, sd in enumerate(sigma_ds):
        for j, sr in enumerate(sigma_rs):
            r = results[(sd, sr)]
            img = r["output"] if zoom is None else r["output"][zoom[0]:zoom[1], zoom[2]:zoom[3]]
            ax = axes[i, j]
            ax.imshow(np.clip(img, 0, 255), cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"detail {r['detail']:.2f}, contrast {r['contrast']:.2f}", fontsize=8)
            if i == 0:
                ax.set_title(f"σr = {sr}")
            if j == 0:
                ax.set_ylabel(f"σd = {sd}", fontsize=11)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_detail_curves(img, curve_sigma_d, sigma_rs, gaussian_sigma_r):
    """Detail ratio as sigma_d grows, one line per sigma_r (+ the Gaussian).

    Small sigma_r: the line flattens out - a wider window does not blur any more,
    because far pixels with a different value still get s = 0.
    Large sigma_r: the line keeps falling like the Gaussian.
    """
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for sr in list(sigma_rs) + [gaussian_sigma_r]:
        ys = [detail_ratio(img, bilateral_gray(img, sd, sr)) for sd in curve_sigma_d]
        label = "Gaussian (σr → ∞)" if sr == gaussian_sigma_r else f"σr = {sr}"
        style = "k--" if sr == gaussian_sigma_r else "o-"
        ax.plot(curve_sigma_d, ys, style, label=label)
    ax.set_xlabel("σd (pixels)")
    ax.set_ylabel("detail kept (mean gradient ratio)")
    ax.set_title("E2: does a wider window always blur more?")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_histograms(img, results, sigma_ds, sr):
    """Gray-level histograms of the input and of every sigma_d at one sigma_r.

    A squeezed histogram (both ends move toward the middle) is what makes the
    large-sigma_d image look hazy.
    """
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = np.arange(0, 257, 4)
    ax.hist(img.ravel(), bins=bins, histtype="step", color="k", lw=1.5, label="input")
    for sd in sigma_ds:
        ax.hist(results[(sd, sr)]["output"].ravel(), bins=bins, histtype="step",
                lw=1.2, label=f"σd = {sd}, σr = {sr}")
    ax.set_xlabel("gray level")
    ax.set_ylabel("pixels")
    ax.set_title(f"E2: histograms at σr = {sr}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Whole experiment
# ---------------------------------------------------------------------------

def run_e2(save_dir="docs/e2", show=True, p=PARAMS):
    """Run the whole E2 experiment. Returns the grid results dict."""
    os.makedirs(save_dir, exist_ok=True)

    r0, r1, c0, c1 = p["crop"]
    img = load_gray(p["image"])[r0:r1, c0:c1]

    results = run_grid(img, p["sigma_d"], p["sigma_r"])
    gaussian = {sd: v for (sd, _), v in
                run_grid(img, p["sigma_d"], (p["gaussian_sigma_r"],)).items()}

    fig1 = plot_grid(results, p["sigma_d"], p["sigma_r"],
                     title="E2: Fig. 3 grid (camera, no noise)")
    fig2 = plot_grid(results, p["sigma_d"], p["sigma_r"], zoom=p["zoom"],
                     title="E2: Fig. 3 grid, zoom (detail/contrast of the whole crop)")
    fig3 = plot_detail_curves(img, p["curve_sigma_d"], p["sigma_r"], p["gaussian_sigma_r"])
    fig4 = plot_histograms(img, results, p["sigma_d"], p["hist_sigma_r"])

    fig1.savefig(os.path.join(save_dir, "e2_grid.png"), dpi=110)
    fig2.savefig(os.path.join(save_dir, "e2_grid_zoom.png"), dpi=110)
    fig3.savefig(os.path.join(save_dir, "e2_detail_curves.png"), dpi=120)
    fig4.savefig(os.path.join(save_dir, "e2_histograms.png"), dpi=120)

    # Tables as Markdown (ASCII only in what we print: Windows consoles may not show sigma)
    text = ["Detail kept (mean gradient of output / input):", "",
            make_table(results, p["sigma_d"], p["sigma_r"], "detail", gaussian), "",
            "Contrast (std of output / input; below 1 = squeezed histogram):", "",
            make_table(results, p["sigma_d"], p["sigma_r"], "contrast", gaussian), "",
            f"Image: skimage '{p['image']}', crop rows {r0}:{r1}, cols {c0}:{c1}, no noise.",
            f"Gaussian column = bilateral with sigma_r = {p['gaussian_sigma_r']:g} (s = 1 everywhere)."]
    text = "\n".join(text)
    with open(os.path.join(save_dir, "e2_results.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)

    if show:
        plt.show()
    else:
        plt.close("all")
    return results


if __name__ == "__main__":
    # Running as a script: just save, don't open windows.
    run_e2(show=False)
