"""K5 tests - color bilateral (Ogrenci 2).

Run from the repo root with:   python -m pytest
("python -m" puts the repo root on the import path, so `from src...` works.)

Each test checks a property the paper's math GUARANTEES, so a failure means
a real bug, not just "the picture looks a bit different".
"""
import numpy as np

from src.bilateral import (bilateral_gray, bilateral_rgb_separate,
                           bilateral_lab, iterate)
from src.utils import make_color_edge


# --- make_color_edge ---------------------------------------------------------

def test_color_edge_shape_and_sides():
    img = make_color_edge(32, 64)
    assert img.shape == (32, 64, 3)
    # Far from the edge the blur has no effect: pure red on the left, pure blue on the right.
    assert np.allclose(img[:, 0], [255, 0, 0])
    assert np.allclose(img[:, -1], [0, 0, 255])


def test_color_edge_seed_reproducible():
    # Same seed -> identical noisy image (the notebook must give the same result every run).
    a = make_color_edge(16, 16, noise_sigma=10, seed=1)
    b = make_color_edge(16, 16, noise_sigma=10, seed=1)
    assert np.array_equal(a, b)


# --- constant image stays constant -------------------------------------------
# On a constant image every neighbour has the same value, so the weighted
# average must return that value, whatever the weights are (they are normalized).

def test_constant_color_unchanged_rgb_separate():
    img = np.full((20, 20, 3), [200.0, 120.0, 30.0])
    out = bilateral_rgb_separate(img, 2, 30)
    assert np.allclose(out, img, atol=1e-9)


def test_constant_color_unchanged_lab():
    img = np.full((20, 20, 3), [200.0, 120.0, 30.0])
    out = bilateral_lab(img, 2, 10)
    # Not 1e-9 here: RGB -> Lab -> RGB conversion itself has tiny float error.
    assert np.allclose(out, img, atol=1e-6)


# --- consistency with the gray filter -----------------------------------------

def test_rgb_separate_matches_gray_per_channel():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, (24, 24, 3))
    out = bilateral_rgb_separate(img, 2, 40)
    for k in range(3):
        assert np.allclose(out[:, :, k], bilateral_gray(img[:, :, k], 2, 40), atol=1e-12)


def test_lab_keeps_gray_image_gray():
    # A gray image (R = G = B) has a* = b* = 0. Averaging zeros gives zero, so the
    # Lab filter must not invent any color: output must still have R = G = B.
    rng = np.random.default_rng(0)
    g = rng.uniform(0, 255, (24, 24))
    img = np.stack([g, g, g], axis=-1)
    out = bilateral_lab(img, 2, 10)
    # Tolerance 0.01 gray levels (invisible): skimage's rgb2lab gives gray pixels
    # a*, b* of about 0.005 instead of exactly 0 (white-point rounding), so the
    # round trip drifts by ~5e-4. A real "invented color" bug would be >> 1.
    assert np.allclose(out[:, :, 0], out[:, :, 1], atol=1e-2)
    assert np.allclose(out[:, :, 1], out[:, :, 2], atol=1e-2)


# --- output sanity -------------------------------------------------------------

def test_lab_output_range_and_shape():
    img = make_color_edge(32, 32, noise_sigma=15, seed=0)
    out = bilateral_lab(img, 2, 10)
    assert out.shape == img.shape
    assert not np.isnan(out).any()
    assert out.min() >= 0 and out.max() <= 255


# --- iterate --------------------------------------------------------------------

def test_iterate_zero_is_copy():
    img = make_color_edge(8, 8)
    out = iterate(bilateral_lab, img, 0, sigma_domain=1, sigma_range_lab=10)
    assert np.array_equal(out, img)
    assert out is not img  # a copy, so later edits can't change the input


def test_iterate_two_equals_applying_twice():
    img = make_color_edge(16, 16, noise_sigma=10, seed=0)
    once = bilateral_lab(img, 1, 10)
    twice = bilateral_lab(once, 1, 10)
    out = iterate(bilateral_lab, img, 2, sigma_domain=1, sigma_range_lab=10)
    assert np.allclose(out, twice)
