"""E7 - Why does cv2.bilateralFilter differ from ours? (Ogrenci 3)

The notebook (section 9) shows that our filter and cv2.bilateralFilter give almost the
same image (mean difference about 0.36 gray levels). Here we find out WHERE the small
difference comes from, by changing our filter one step at a time until it matches:

    (a) window shape   - OpenCV only uses the offsets inside a CIRCLE of radius r,
                         we use the full square (2r+1) x (2r+1)
    (b) color distance - for color images OpenCV uses the L1 distance in RGB
                         (|dR| + |dG| + |dB|), not the Euclidean distance and not Lab
    (c) border         - both use reflect padding (BORDER_REFLECT_101 = np.pad "reflect")

If the difference drops to (almost) zero after (a) and (b), we have verified both the
reason for the difference and our own implementation.

cv2.bilateralFilter is used ONLY as a reference here, never to produce our results.

How to run (from the repo root, inside .venv):
    python -m src.opencv_experiments         -> saves figures + tables into docs/e7/
In the notebook:
    from src.opencv_experiments import run_e7
    results = run_e7()

Fixed seed, so every number in the report can be reproduced.
"""
import os
import time

import cv2  # only cv2.bilateralFilter as a reference (allowed for comparison)
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

from .bilateral import (bilateral_gray, bilateral_gray_lut, bilateral_gray_naive,
                        gaussian_kernel)
from .utils import load_gray, load_rgb

# ---------------------------------------------------------------------------
# Parameters: same values as the notebook's OpenCV section (sigma_d = 3, sigma_r = 40)
# ---------------------------------------------------------------------------
PARAMS = {
    "sigma_d": 3,
    "sigma_r": 40,                       # gray levels (RGB for the color part)
    "gray_image": "camera",
    "gray_noise": 15,
    "color_image": "astronaut",
    "color_crop": (0, 256, 0, 256),      # rows, cols (face and hair)
    "color_noise": 10,
    "seed": 0,
    "timing_sizes": (128, 256, 512),
    "naive_max_size": 128,               # the naive loop is too slow above this
    "repeats": 3,                        # best of 3 runs
}


# ---------------------------------------------------------------------------
# Our filter with the two OpenCV details as options
# ---------------------------------------------------------------------------

def bilateral_window(img, sigma_domain, sigma_range, radius=None,
                     circular=False, color_distance="l2"):
    """Our bilateral filter (Eq. 5-6) with OpenCV's choices as switches.

    Same offset loop as bilateral_gray; only two things can be changed:
      circular=True      : drop the offsets outside the circle of radius r (c = 0 there),
                           as OpenCV does. circular=False is our normal square window.
      color_distance     : for (H, W, 3) images, how the range distance is measured
                           "l2" = sqrt(dR^2 + dG^2 + dB^2)   (Euclidean)
                           "l1" = |dR| + |dG| + |dB|         (what OpenCV uses)
                           One weight is used for all three channels in both cases.

    Input: float64, values 0-255, gray (H, W) or color (H, W, 3).
    sigma_domain in pixels, sigma_range in gray levels. Radius default ceil(2 sigma_d).
    """
    if radius is None:
        radius = int(np.ceil(2 * sigma_domain))
    if color_distance not in ("l1", "l2"):
        raise ValueError("color_distance must be 'l1' or 'l2'")

    img = img.astype(np.float64)
    c = gaussian_kernel(sigma_domain, radius)
    if circular:
        dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        c = c * (np.hypot(dy, dx) <= radius)     # corners get weight 0

    color = img.ndim == 3
    pad = ((radius, radius), (radius, radius)) + (((0, 0),) if color else ())
    padded = np.pad(img, pad, mode="reflect")
    rows, cols = img.shape[:2]

    numerator = np.zeros(img.shape)
    denominator = np.zeros((rows, cols))

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            c_value = c[dy + radius, dx + radius]
            if c_value == 0:
                continue                            # outside the circle: skip
            shifted = padded[radius + dy: radius + dy + rows,
                             radius + dx: radius + dx + cols]
            if color:
                diff = shifted - img
                if color_distance == "l1":
                    dist = np.abs(diff).sum(axis=2)
                else:
                    dist = np.sqrt((diff ** 2).sum(axis=2))
            else:
                dist = np.abs(shifted - img)
            w = c_value * np.exp(-dist ** 2 / (2 * sigma_range ** 2))
            numerator += (w[..., None] if color else w) * shifted
            denominator += w

    return numerator / (denominator[..., None] if color else denominator)


def opencv_bilateral(img, sigma_domain, sigma_range, radius=None, dtype=np.uint8):
    """cv2.bilateralFilter with OUR parameters, returned as float64 (reference only).

    d = 2r + 1 is the window DIAMETER; BORDER_REFLECT_101 = np.pad(mode="reflect").
    dtype: np.uint8 (8-bit image, OpenCV rounds the output to integers)
           or np.float32 (OpenCV keeps the fraction).
    """
    if radius is None:
        radius = int(np.ceil(2 * sigma_domain))
    src = np.clip(img, 0, 255).astype(dtype)
    out = cv2.bilateralFilter(src, d=2 * radius + 1, sigmaColor=sigma_range,
                              sigmaSpace=sigma_domain, borderType=cv2.BORDER_REFLECT_101)
    return out.astype(np.float64)


def compare(a, b):
    """MAE, largest difference and PSNR between two outputs (gray levels)."""
    d = np.abs(a - b)
    mse = np.mean(d ** 2)
    return {"mae": d.mean(), "max": d.max(),
            "psnr": np.inf if mse == 0 else 10 * np.log10(255 ** 2 / mse)}


def best_time(fn, *args, repeats=3):
    """Fastest of `repeats` runs, in seconds (the first run is often slower)."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return min(times)


def _noisy_8bit(img, sigma, seed):
    """Noisy image with integer values 0-255, like a real 8-bit camera image."""
    rng = np.random.default_rng(seed)
    return np.clip(np.rint(img + rng.normal(0, sigma, img.shape)), 0, 255)


def _fmt(x, digits):
    return "inf" if np.isinf(x) else f"{x:.{digits}f}"


# ---------------------------------------------------------------------------
# The three parts
# ---------------------------------------------------------------------------

def gray_part(p=PARAMS):
    """Square vs circular window against OpenCV (uint8 and float32 input)."""
    sd, sr = p["sigma_d"], p["sigma_r"]
    clean = load_gray(p["gray_image"])
    noisy = _noisy_8bit(clean, p["gray_noise"], p["seed"])

    ours = {"ours, square window (bilateral_gray)": bilateral_gray(noisy, sd, sr),
            "ours, circular window": bilateral_window(noisy, sd, sr, circular=True)}
    cv = {"OpenCV uint8": opencv_bilateral(noisy, sd, sr, dtype=np.uint8),
          "OpenCV float32": opencv_bilateral(noisy, sd, sr, dtype=np.float32)}

    rows = [(o, c, compare(ours[o], cv[c])) for o in ours for c in cv]
    quality = {name: peak_signal_noise_ratio(clean, np.clip(img, 0, 255), data_range=255)
               for name, img in {"noisy input": noisy, **ours, **cv}.items()}
    return {"noisy": noisy, "ours": ours, "cv": cv, "rows": rows, "quality": quality}


def color_part(p=PARAMS):
    """Euclidean (L2) vs L1 color distance against OpenCV on an 8-bit RGB image."""
    sd, sr = p["sigma_d"], p["sigma_r"]
    r0, r1, c0, c1 = p["color_crop"]
    clean = load_rgb(p["color_image"])[r0:r1, c0:c1]
    noisy = _noisy_8bit(clean, p["color_noise"], p["seed"])

    cv = opencv_bilateral(noisy, sd, sr, dtype=np.uint8)
    ours = {
        "ours, L2 distance, square": bilateral_window(noisy, sd, sr, color_distance="l2"),
        "ours, L1 distance, square": bilateral_window(noisy, sd, sr, color_distance="l1"),
        "ours, L1 distance, circular": bilateral_window(noisy, sd, sr, circular=True,
                                                        color_distance="l1"),
    }
    rows = [(name, "OpenCV uint8", compare(out, cv)) for name, out in ours.items()]
    return {"noisy": noisy, "ours": ours, "cv": cv, "rows": rows}


def timing_part(p=PARAMS):
    """Run time of naive / fast / LUT / OpenCV on the same 8-bit gray images."""
    sd, sr = p["sigma_d"], p["sigma_r"]
    big = _noisy_8bit(load_gray(p["gray_image"]), p["gray_noise"], p["seed"])
    table = []
    for n in p["timing_sizes"]:
        img = big[:n, :n]
        t = {"size": n}
        t["naive"] = (best_time(bilateral_gray_naive, img, sd, sr, repeats=1)
                      if n <= p["naive_max_size"] else None)
        t["fast"] = best_time(bilateral_gray, img, sd, sr, repeats=p["repeats"])
        t["lut"] = best_time(bilateral_gray_lut, img, sd, sr, repeats=p["repeats"])
        t["opencv"] = best_time(opencv_bilateral, img, sd, sr, repeats=p["repeats"])
        table.append(t)
    return table


# ---------------------------------------------------------------------------
# Figures and tables
# ---------------------------------------------------------------------------

def plot_diff_maps(maps, title, vmax=2.0):
    """|ours - OpenCV| maps side by side, all on the same color scale."""
    fig, axes = plt.subplots(1, len(maps), figsize=(5.2 * len(maps), 5))
    for ax, (name, d) in zip(np.atleast_1d(axes), maps.items()):
        im = ax.imshow(d, cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(f"{name}\nmean {d.mean():.3f}, max {d.max():.2f}", fontsize=10)
        ax.axis("off")
    fig.colorbar(im, ax=axes, fraction=0.025, label="gray levels (clipped at %.0f)" % vmax)
    fig.suptitle(title)
    return fig


def make_tables(gray, color, timing, p=PARAMS):
    def cmp_table(rows):
        out = ["| Our version | Reference | MAE | Max | PSNR between them (dB) |",
               "|---|---|---|---|---|"]
        out += [f"| {o} | {c} | {_fmt(r['mae'], 4)} | {_fmt(r['max'], 3)} | "
                f"{_fmt(r['psnr'], 1)} |" for o, c, r in rows]
        return out

    lines = [f"Gray: skimage '{p['gray_image']}' 512x512, 8-bit noise sigma={p['gray_noise']}, "
             f"sigma_d={p['sigma_d']}, sigma_r={p['sigma_r']}, d={2 * int(np.ceil(2 * p['sigma_d'])) + 1}", ""]
    lines += cmp_table(gray["rows"])
    lines += ["", "PSNR against the clean image:", "", "| Output | PSNR (dB) |", "|---|---|"]
    lines += [f"| {k} | {v:.2f} |" for k, v in gray["quality"].items()]
    lines += ["", f"Color: skimage '{p['color_image']}' crop {p['color_crop']}, "
              f"8-bit noise sigma={p['color_noise']}, same sigma_d / sigma_r (RGB)", ""]
    lines += cmp_table(color["rows"])
    lines += ["", "Run time in seconds (best of 3; naive: 1 run, only up to "
              f"{p['naive_max_size']}x{p['naive_max_size']}):", "",
              "| Size | naive | fast | fast + LUT | cv2.bilateralFilter | OpenCV vs fast |",
              "|---|---|---|---|---|---|"]
    for t in timing:
        naive = "-" if t["naive"] is None else f"{t['naive']:.3f}"
        lines.append(f"| {t['size']}x{t['size']} | {naive} | {t['fast']:.3f} | "
                     f"{t['lut']:.3f} | {t['opencv']:.4f} | {t['fast'] / t['opencv']:.0f}x |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Whole experiment
# ---------------------------------------------------------------------------

def run_e7(save_dir="docs/e7", show=True, p=PARAMS):
    """Run the whole E7 experiment. Returns {"gray", "color", "timing"}."""
    os.makedirs(save_dir, exist_ok=True)

    gray = gray_part(p)
    color = color_part(p)
    timing = timing_part(p)

    fig1 = plot_diff_maps(
        {"square window vs OpenCV float32":
             np.abs(gray["ours"]["ours, square window (bilateral_gray)"] - gray["cv"]["OpenCV float32"]),
         "circular window vs OpenCV float32":
             np.abs(gray["ours"]["ours, circular window"] - gray["cv"]["OpenCV float32"])},
        "E7 gray: the difference disappears with OpenCV's circular window")
    fig2 = plot_diff_maps(
        {name.replace("ours, ", ""): np.abs(out - color["cv"]).max(axis=2)
         for name, out in color["ours"].items()},
        "E7 color: OpenCV uses the L1 color distance (largest channel difference shown)",
        vmax=5.0)

    fig1.savefig(os.path.join(save_dir, "e7_gray_diff.png"), dpi=110, bbox_inches="tight")
    fig2.savefig(os.path.join(save_dir, "e7_color_diff.png"), dpi=110, bbox_inches="tight")

    table = make_tables(gray, color, timing, p)
    with open(os.path.join(save_dir, "e7_results.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(table)

    if show:
        plt.show()
    else:
        plt.close("all")
    return {"gray": gray, "color": color, "timing": timing}


if __name__ == "__main__":
    # Running as a script: just save, don't open windows.
    run_e7(show=False)
