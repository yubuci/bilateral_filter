"""E6 - Denoising comparison (Ogrenci 3). Paper: Tomasi & Manduchi 1998.

Question: on a noisy gray photo, does the bilateral filter remove noise better
than the classic baselines, and does it keep the edges?
    Gaussian (linear)  vs  median 3x3 / 5x5 (nonlinear)  vs  bilateral

The paper only shows its results visually. Here we measure them:
    PSNR      - pixel error over the whole image
    SSIM      - local structure (means, contrast, correlation)
    edge PSNR - PSNR only on the strongest edges of the clean image,
                i.e. "did the filter keep the edges?"

Every filter gets its best parameters for every noise level (small grid search),
so no filter loses only because we picked bad settings for it.

How to run (from the repo root, inside .venv):
    python -m src.denoise_experiments        -> saves figures + tables into docs/e6/
In the notebook:
    from src.denoise_experiments import run_e6
    results = run_e6()

Every number in the slides/report comes from run_e6() (fixed seed), so it is reproducible.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from .baselines import gaussian_filter, median_filter
from .bilateral import bilateral_gray
from .utils import add_gaussian_noise, load_gray, psnr, ssim

# ---------------------------------------------------------------------------
# Parameters: one place, so slides, report and figures always agree.
# sigma_r is given as a multiple of the noise sigma: the right sigma_r grows
# with the noise (noise differences must still count as "similar").
# ---------------------------------------------------------------------------
PARAMS = {
    "image": "camera",
    "noise_sigmas": (10, 20, 30),          # gray levels
    "seed": 0,
    "gauss_sigma_d": (0.5, 1.0, 1.5, 2.0, 3.0),
    "median_sizes": (3, 5),
    "bil_sigma_d": (1, 2, 3),
    "bil_sigma_r_factor": (1, 2, 3, 4),    # sigma_r = factor * noise sigma
    "edge_fraction": 0.10,                 # strongest 10 % of gradients = "edges"
    "sigma_r_curve": (5, 10, 20, 30, 45, 60, 90, 150, 300),  # for the curve plot
    "crop": (60, 188, 190, 318),           # rows, cols around the photographer's head
}


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def edge_mask(clean, fraction=0.10):
    """True on the `fraction` of pixels with the largest gradient in the CLEAN image.

    The gradient is computed with np.gradient (central differences), so the mask
    only depends on the clean image and is the same for every filter.
    Pixels with zero gradient are never "edges", so the mask can be smaller than `fraction`.
    """
    gy, gx = np.gradient(clean.astype(np.float64))
    magnitude = np.hypot(gx, gy)
    threshold = np.quantile(magnitude, 1 - fraction)
    # "> 0" matters when fewer than `fraction` pixels have any gradient at all
    # (e.g. a clean step): then the quantile is 0 and flat pixels must not count.
    return (magnitude >= threshold) & (magnitude > 0)


def masked_psnr(clean, test, mask):
    """PSNR computed only on the pixels where mask is True (e.g. the edges)."""
    test = np.clip(test, 0, 255)
    mse = np.mean((clean[mask] - test[mask]) ** 2)
    if mse == 0:
        return np.inf
    return 10 * np.log10(255 ** 2 / mse)


def evaluate(clean, test, mask):
    """All three numbers for one output image."""
    return {"psnr": psnr(clean, test), "ssim": ssim(clean, test),
            "edge_psnr": masked_psnr(clean, test, mask)}


# ---------------------------------------------------------------------------
# Grid search: best parameters per filter (chosen by PSNR)
# ---------------------------------------------------------------------------

def candidates(noise_sigma, p=PARAMS):
    """All (filter, label, function) settings that are tried for one noise level."""
    out = []
    for sd in p["gauss_sigma_d"]:
        out.append(("Gaussian", f"sigma_d={sd}",
                    lambda img, sd=sd: gaussian_filter(img, sd)))
    for size in p["median_sizes"]:
        out.append((f"Median {size}x{size}", f"size={size}",
                    lambda img, size=size: median_filter(img, size)))
    for sd in p["bil_sigma_d"]:
        for k in p["bil_sigma_r_factor"]:
            sr = k * noise_sigma
            out.append(("Bilateral", f"sigma_d={sd}, sigma_r={sr}",
                        lambda img, sd=sd, sr=sr: bilateral_gray(img, sd, sr)))
    return out


def best_per_filter(clean, noisy, noise_sigma, mask, p=PARAMS):
    """Try every candidate, keep the best one (highest PSNR) of each filter.

    Returns {filter name: {"params": str, "output": array, "psnr":..., "ssim":..., "edge_psnr":...}}.
    Note: choosing by PSNR uses the clean image ("oracle" choice). It is the same
    rule for every filter, so the comparison stays fair, but real data has no
    clean image - we say this in the report.
    """
    best = {}
    for name, label, fn in candidates(noise_sigma, p):
        out = fn(noisy)
        scores = evaluate(clean, out, mask)
        if name not in best or scores["psnr"] > best[name]["psnr"]:
            best[name] = {"params": label, "output": out, **scores}
    return best


# ---------------------------------------------------------------------------
# Figures and tables
# ---------------------------------------------------------------------------

def make_table(all_results, noisy_scores):
    """One Markdown table: rows = noise level x filter."""
    lines = ["| Noise sigma | Filter | Best parameters | PSNR (dB) | SSIM | Edge PSNR (dB) |",
             "|---|---|---|---|---|---|"]
    for sigma, best in all_results.items():
        n = noisy_scores[sigma]
        lines.append(f"| {sigma} | (noisy input) | - | {n['psnr']:.2f} | "
                     f"{n['ssim']:.3f} | {n['edge_psnr']:.2f} |")
        for name, r in best.items():
            lines.append(f"| {sigma} | {name} | {r['params']} | {r['psnr']:.2f} | "
                         f"{r['ssim']:.3f} | {r['edge_psnr']:.2f} |")
    return "\n".join(lines)


def plot_panels(clean, noisy, best, title, crop=None):
    """clean | noisy | best of each filter. crop=(r0, r1, c0, c1) shows a zoomed part."""
    images = {"clean": clean, "noisy": noisy}
    images.update({f"{name}\n{r['params']}": r["output"] for name, r in best.items()})

    fig, axes = plt.subplots(1, len(images), figsize=(3.2 * len(images), 3.8))
    for ax, (name, img) in zip(axes, images.items()):
        shown = img if crop is None else img[crop[0]:crop[1], crop[2]:crop[3]]
        ax.imshow(np.clip(shown, 0, 255), cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_sigma_r_curve(clean, noisy_by_sigma, mask, p=PARAMS, sigma_d=3):
    """PSNR and edge PSNR of the bilateral filter as sigma_r grows (sigma_d fixed).

    Shows the two failure ends: small sigma_r -> noise counts as edges and stays;
    large sigma_r -> the filter becomes a Gaussian and blurs the edges.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    for sigma, noisy in noisy_by_sigma.items():
        scores = [evaluate(clean, bilateral_gray(noisy, sigma_d, sr), mask)
                  for sr in p["sigma_r_curve"]]
        ax1.plot(p["sigma_r_curve"], [s["psnr"] for s in scores], "o-",
                 label=f"noise σ = {sigma}")
        ax2.plot(p["sigma_r_curve"], [s["edge_psnr"] for s in scores], "o-",
                 label=f"noise σ = {sigma}")
    for ax, name in ((ax1, "PSNR (whole image)"), (ax2, "Edge PSNR (strongest 10 %)")):
        ax.set_xscale("log")
        ax.set_xlabel("σr (gray levels, log scale)")
        ax.set_ylabel("dB")
        ax.set_title(f"Bilateral, σd = {sigma_d}: {name}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Whole experiment
# ---------------------------------------------------------------------------

def run_e6(save_dir="docs/e6", show=True, p=PARAMS):
    """Run the whole E6 experiment. Returns {noise sigma: best_per_filter(...)}."""
    os.makedirs(save_dir, exist_ok=True)

    clean = load_gray(p["image"])
    mask = edge_mask(clean, p["edge_fraction"])

    all_results, noisy_scores, noisy_by_sigma = {}, {}, {}
    for sigma in p["noise_sigmas"]:
        noisy = add_gaussian_noise(clean, sigma, seed=p["seed"])
        noisy_by_sigma[sigma] = noisy
        noisy_scores[sigma] = evaluate(clean, noisy, mask)
        all_results[sigma] = best_per_filter(clean, noisy, sigma, mask, p)

    # Figures for the middle noise level (sigma = 20)
    mid = p["noise_sigmas"][len(p["noise_sigmas"]) // 2]
    fig1 = plot_panels(clean, noisy_by_sigma[mid], all_results[mid],
                       f"E6: best result of each filter (noise σ = {mid})")
    fig2 = plot_panels(clean, noisy_by_sigma[mid], all_results[mid],
                       f"E6: zoom on edges (noise σ = {mid})", crop=p["crop"])
    fig3 = plot_sigma_r_curve(clean, noisy_by_sigma, mask, p)

    fig1.savefig(os.path.join(save_dir, "e6_panels.png"), dpi=120)
    fig2.savefig(os.path.join(save_dir, "e6_edge_crops.png"), dpi=120)
    fig3.savefig(os.path.join(save_dir, "e6_sigma_r_curve.png"), dpi=120)

    # Table as Markdown, so it can be pasted into the report/README as-is
    table = make_table(all_results, noisy_scores)
    notes = ["", f"Image: skimage '{p['image']}' (512x512), Gaussian noise, seed={p['seed']}.",
             "Best parameters = highest PSNR on a grid: "
             f"Gaussian sigma_d in {p['gauss_sigma_d']}; median size in {p['median_sizes']}; "
             f"bilateral sigma_d in {p['bil_sigma_d']}, sigma_r = {p['bil_sigma_r_factor']} x noise sigma.",
             f"Edge PSNR = PSNR on the {int(p['edge_fraction'] * 100)} % of pixels with the "
             "largest gradient in the clean image."]
    with open(os.path.join(save_dir, "e6_results.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n" + "\n".join(notes) + "\n")
    print(table)

    if show:
        plt.show()
    else:
        plt.close("all")
    return all_results


if __name__ == "__main__":
    # Running as a script: just save, don't open windows.
    run_e6(show=False)
