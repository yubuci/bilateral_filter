"""Tests for the baselines and the noise / metric helpers (Ogrenci 3).

Run from the repo root with:   python -m pytest
"""
import numpy as np
import pytest

from src.baselines import gaussian_filter, median_filter
from src.bilateral import bilateral_gray
from src.utils import add_gaussian_noise, psnr, ssim


# --- gaussian_filter -----------------------------------------------------------

def test_gaussian_constant_unchanged():
    # Weights sum to 1, so a constant image must come back unchanged.
    img = np.full((30, 30), 77.0)
    assert np.allclose(gaussian_filter(img, 3), img, atol=1e-9)


def test_gaussian_equals_bilateral_with_huge_sigma_r():
    # Paper: when sigma_r -> infinity, s = 1 everywhere and the bilateral filter
    # becomes the plain Gaussian. Our baseline and Oe1's filter must agree.
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, (40, 40))
    assert np.allclose(gaussian_filter(img, 2), bilateral_gray(img, 2, 1e6), atol=1e-6)


def test_gaussian_keeps_mean():
    # A normalized smoothing filter with reflect borders keeps the mean almost exactly.
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 255, (64, 64))
    assert abs(gaussian_filter(img, 2).mean() - img.mean()) < 1.0


def test_gaussian_color_matches_gray_per_channel():
    rng = np.random.default_rng(2)
    img = rng.uniform(0, 255, (20, 20, 3))
    out = gaussian_filter(img, 1.5)
    for k in range(3):
        assert np.allclose(out[:, :, k], gaussian_filter(img[:, :, k], 1.5), atol=1e-9)


# --- median_filter -------------------------------------------------------------

def _median_loop(img, size):
    """Slow but obvious reference: one pixel at a time."""
    r = size // 2
    p = np.pad(img, r, mode="reflect")
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = np.median(p[i:i + size, j:j + size])
    return out


@pytest.mark.parametrize("size", [3, 5])
def test_median_matches_loop(size):
    rng = np.random.default_rng(3)
    img = rng.uniform(0, 255, (16, 16))
    assert np.allclose(median_filter(img, size), _median_loop(img, size))


def test_median_removes_salt_pixel():
    img = np.full((9, 9), 50.0)
    img[4, 4] = 255.0  # one "salt" pixel
    assert np.allclose(median_filter(img, 3), 50.0)


def test_median_keeps_step_edge():
    # A clean vertical step must stay exactly where it is.
    img = np.zeros((10, 10))
    img[:, 5:] = 100.0
    assert np.array_equal(median_filter(img, 3), img)


def test_median_even_size_rejected():
    with pytest.raises(ValueError):
        median_filter(np.zeros((5, 5)), 4)


# --- add_gaussian_noise --------------------------------------------------------

def test_noise_seed_reproducible():
    img = np.full((32, 32), 128.0)
    assert np.array_equal(add_gaussian_noise(img, 20, seed=5),
                          add_gaussian_noise(img, 20, seed=5))


def test_noise_has_requested_sigma():
    img = np.full((256, 256), 128.0)
    noise = add_gaussian_noise(img, 15, seed=0, clip=False) - img
    assert abs(noise.mean()) < 0.2
    assert abs(noise.std() - 15) < 0.2


def test_noise_clipped_to_range():
    img = np.full((64, 64), 250.0)
    noisy = add_gaussian_noise(img, 30, seed=0)
    assert noisy.min() >= 0 and noisy.max() <= 255


def test_noise_does_not_modify_input():
    img = np.full((8, 8), 100.0)
    add_gaussian_noise(img, 10)
    assert np.all(img == 100.0)


# --- psnr / ssim ----------------------------------------------------------------

def test_psnr_known_value():
    # Every pixel off by 10 -> MSE = 100 -> PSNR = 10*log10(255^2 / 100) = 28.13 dB
    clean = np.full((16, 16), 100.0)
    assert psnr(clean, clean + 10) == pytest.approx(10 * np.log10(255 ** 2 / 100))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # log10(x / 0) is how skimage gets inf
def test_psnr_identical_is_inf():
    clean = np.full((16, 16), 100.0)
    assert psnr(clean, clean.copy()) == np.inf


def test_ssim_identical_is_one():
    rng = np.random.default_rng(4)
    clean = rng.uniform(0, 255, (32, 32))
    assert ssim(clean, clean.copy()) == pytest.approx(1.0)


def test_ssim_color_runs():
    rng = np.random.default_rng(5)
    clean = rng.uniform(0, 255, (32, 32, 3))
    assert ssim(clean, clean.copy()) == pytest.approx(1.0)


def test_filtering_noise_raises_psnr():
    # Sanity check of the whole chain: smoothing a noisy flat image must help.
    clean = np.full((64, 64), 120.0)
    noisy = add_gaussian_noise(clean, 20, seed=0)
    assert psnr(clean, gaussian_filter(noisy, 2)) > psnr(clean, noisy)
    assert psnr(clean, median_filter(noisy, 3)) > psnr(clean, noisy)
