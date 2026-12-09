"""Tests for the E4 helpers (Ogrenci 2). Run: python -m pytest"""
import numpy as np

from src.color_experiments import band_width, gaussian_rgb
from src.utils import make_color_edge


def test_sharp_edge_has_no_band():
    # blur 0 -> the image jumps straight from red to blue: no in-between pixels at all.
    edge = make_color_edge(16, 64, blur_sigma=0)
    assert band_width(edge) == 0


def test_gaussian_widens_band():
    # The whole point of E4: Gaussian smoothing must make the purple band wider.
    edge = make_color_edge(16, 64, blur_sigma=1)
    assert band_width(gaussian_rgb(edge, 3)) > band_width(edge)


def test_gaussian_rgb_keeps_constant_image():
    # Normalized kernel (sums to 1) -> a constant image stays exactly constant.
    img = np.full((12, 12, 3), [10.0, 200.0, 90.0])
    assert np.allclose(gaussian_rgb(img, 2), img)


# --- E5: count_colors -----------------------------------------------------------

from src.color_experiments import count_colors


def test_count_colors_constant_image():
    assert count_colors(np.full((10, 10, 3), [12.0, 34.0, 56.0])) == 1


def test_count_colors_counts_triples_not_values():
    # Two pixels use the SAME three numbers in a different order: still 2 colors.
    img = np.array([[[255.0, 0.0, 0.0], [0.0, 0.0, 255.0]]])
    assert count_colors(img) == 2


def test_count_colors_rounds_like_8bit():
    # 10.2 and 9.8 both round to 10 -> same color once saved as 8-bit.
    img = np.array([[[10.2, 10.2, 10.2], [9.8, 9.8, 9.8]]])
    assert count_colors(img) == 1
