"""Tests for the E2 helpers (Ogrenci 3). Run: python -m pytest"""
import numpy as np
import pytest

from src.bilateral import bilateral_gray
from src.param_experiments import (contrast_ratio, detail_ratio, make_table,
                                   mean_gradient, run_grid)
from src.utils import make_step


def test_mean_gradient_of_flat_image_is_zero():
    assert mean_gradient(np.full((10, 10), 80.0)) == 0


def test_mean_gradient_of_ramp():
    # Gray value grows by 3 per column -> gradient magnitude 3 everywhere.
    ramp = np.tile(np.arange(20) * 3.0, (8, 1))
    assert mean_gradient(ramp) == pytest.approx(3.0)


def test_ratios_of_identical_images_are_one():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, (16, 16))
    assert detail_ratio(img, img.copy()) == pytest.approx(1.0)
    assert contrast_ratio(img, img.copy()) == pytest.approx(1.0)


def test_gaussian_limit_blurs_more_with_larger_sigma_d():
    # sigma_r -> infinity is the plain Gaussian: a wider window must always blur more.
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 255, (32, 32))
    d1 = detail_ratio(img, bilateral_gray(img, 1, 1e6))
    d3 = detail_ratio(img, bilateral_gray(img, 3, 1e6))
    assert d3 < d1 < 1


def test_small_sigma_r_keeps_step_for_any_sigma_d():
    # The paper's point for Fig. 3: with a small sigma_r the edge decision does not
    # depend on sigma_d - pixels across a 150-level step get s ~ 0 even far away.
    step = make_step(24, 24, 50, 200, noise_sigma=0, seed=0)
    for sd in (1, 3, 6):
        assert np.allclose(bilateral_gray(step, sd, 10), step, atol=1e-6)


def test_run_grid_keys_and_table():
    img = make_step(12, 12, 50, 200, noise_sigma=2, seed=0)
    res = run_grid(img, (1, 2), (10, 100))
    assert set(res) == {(1, 10), (1, 100), (2, 10), (2, 100)}
    table = make_table(res, (1, 2), (10, 100), "detail")
    assert table.count("\n") == 3  # header, separator, two rows
