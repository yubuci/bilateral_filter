"""Tests for the E7 helpers (Ogrenci 3). Run: python -m pytest"""
import numpy as np
import pytest

from src.bilateral import bilateral_gray
from src.opencv_experiments import bilateral_window, compare, opencv_bilateral


def _random_8bit(shape, seed):
    return np.rint(np.random.default_rng(seed).uniform(0, 255, shape))


def test_square_window_is_our_normal_filter():
    # With both switches off, bilateral_window must be exactly bilateral_gray.
    img = _random_8bit((24, 24), 0)
    assert np.allclose(bilateral_window(img, 2, 30), bilateral_gray(img, 2, 30), atol=1e-9)


def test_constant_image_unchanged_with_circular_window():
    img = np.full((16, 16), 90.0)
    assert np.allclose(bilateral_window(img, 2, 20, circular=True), img)


def test_gray_color_image_l1_and_l2():
    # If R = G = B, then |dR|+|dG|+|dB| = 3|d| and sqrt(dR^2+dG^2+dB^2) = sqrt(3)|d|.
    # So the color filter with sigma_r * 3 (L1) or sigma_r * sqrt(3) (L2) must give
    # exactly the gray filter with sigma_r, on every channel.
    gray = _random_8bit((20, 20), 1)
    rgb = np.stack([gray] * 3, axis=-1)
    expected = bilateral_gray(gray, 2, 25)
    out_l1 = bilateral_window(rgb, 2, 25 * 3, color_distance="l1")
    out_l2 = bilateral_window(rgb, 2, 25 * np.sqrt(3), color_distance="l2")
    for k in range(3):
        assert np.allclose(out_l1[:, :, k], expected, atol=1e-9)
        assert np.allclose(out_l2[:, :, k], expected, atol=1e-9)


def test_bad_color_distance_rejected():
    with pytest.raises(ValueError):
        bilateral_window(np.zeros((5, 5, 3)), 1, 10, color_distance="lab")


def test_circular_window_matches_opencv_gray():
    # The verification of E7: with OpenCV's circular window our filter gives
    # the same numbers as cv2.bilateralFilter (float32 input, so no rounding).
    img = _random_8bit((40, 40), 2)
    ours = bilateral_window(img, 3, 40, circular=True)
    ref = opencv_bilateral(img, 3, 40, dtype=np.float32)
    assert compare(ours, ref)["max"] < 1e-3


def test_l1_circular_matches_opencv_color():
    # 8-bit color: OpenCV rounds its output to integers, so up to 0.5 is expected.
    img = _random_8bit((32, 32, 3), 3)
    ours = bilateral_window(img, 2, 40, circular=True, color_distance="l1")
    ref = opencv_bilateral(img, 2, 40, dtype=np.uint8)
    assert compare(ours, ref)["max"] <= 0.5 + 1e-3


def test_compare_identical():
    a = _random_8bit((8, 8), 4)
    r = compare(a, a.copy())
    assert r["mae"] == 0 and r["max"] == 0 and r["psnr"] == np.inf
