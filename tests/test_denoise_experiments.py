"""Tests for the E6 helpers (Ogrenci 3). Run: python -m pytest"""
import numpy as np
import pytest

from src.denoise_experiments import best_per_filter, edge_mask, masked_psnr
from src.utils import add_gaussian_noise, make_step

SMALL = {  # tiny grid so the tests stay fast
    "gauss_sigma_d": (1.0,),
    "median_sizes": (3,),
    "bil_sigma_d": (1,),
    "bil_sigma_r_factor": (2,),
}


def test_edge_mask_finds_the_step():
    # Clean vertical step: the strongest gradients must sit on the two edge columns.
    img = make_step(20, 20, 50, 200, noise_sigma=0, seed=0)
    mask = edge_mask(img, fraction=0.10)
    assert mask[:, 9:11].all()
    assert not mask[:, :8].any() and not mask[:, 12:].any()


def test_edge_mask_small_step_is_not_all_edges():
    # Only 2 of 32 columns (6 %) have a gradient, less than the 10 % asked for:
    # the flat pixels must still be outside the mask.
    img = make_step(32, 32, 50, 200, noise_sigma=0, seed=0)
    mask = edge_mask(img, fraction=0.10)
    assert mask.sum() == 2 * 32


def test_edge_mask_fraction():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, (50, 50))
    assert edge_mask(img, fraction=0.2).mean() == pytest.approx(0.2, abs=0.01)


def test_masked_psnr_known_value():
    # Error of 10 only inside the mask -> masked PSNR = 10*log10(255^2 / 100)
    clean = np.full((10, 10), 100.0)
    test = clean.copy()
    mask = np.zeros((10, 10), bool)
    mask[:, :5] = True
    test[mask] += 10
    assert masked_psnr(clean, test, mask) == pytest.approx(10 * np.log10(255 ** 2 / 100))


def test_masked_psnr_ignores_pixels_outside_mask():
    clean = np.full((10, 10), 100.0)
    test = clean.copy()
    test[0, 0] = 0  # big error, but outside the mask
    mask = np.zeros((10, 10), bool)
    mask[5:, 5:] = True
    assert masked_psnr(clean, test, mask) == np.inf


def test_bilateral_beats_gaussian_on_noisy_step():
    # The core claim of the paper on the simplest image: a noisy step.
    # Bilateral must keep the edge better than the Gaussian (edge PSNR).
    clean = make_step(32, 32, 50, 200, noise_sigma=0, seed=0)
    noisy = add_gaussian_noise(clean, 10, seed=1)
    mask = edge_mask(clean)
    best = best_per_filter(clean, noisy, 10, mask, SMALL)
    assert set(best) == {"Gaussian", "Median 3x3", "Bilateral"}
    assert best["Bilateral"]["edge_psnr"] > best["Gaussian"]["edge_psnr"]
    # The edge-preserving filters must improve on the noisy input.
    # (The Gaussian may NOT: on a sharp step its blur can cost more than the
    # noise it removes - exactly the paper's point.)
    noisy_psnr = masked_psnr(clean, noisy, np.ones_like(mask))
    assert best["Bilateral"]["psnr"] > noisy_psnr
    assert best["Median 3x3"]["psnr"] > noisy_psnr
