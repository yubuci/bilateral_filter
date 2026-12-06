"""Baselines for the comparison experiments (Ogrenci 3): Gaussian and median.

The bilateral filter is compared against
    - the Gaussian filter: the classic LINEAR smoother (= the domain filter alone, Eq. 1-2)
    - the median filter:   the classic NONLINEAR, edge-preserving filter from the course
                           (Gonzalez & Woods, order-statistic filters)

Library rule (see the plan): the Gaussian kernel is the bilateral filter's own
domain step, so we build it ourselves with gaussian_kernel and only use
cv2.filter2D as a generic convolution. cv2.GaussianBlur and cv2.medianBlur are
NOT used; the median is written with numpy.

Input convention: float64, values in [0, 255], gray (H, W) or color (H, W, 3).
Borders: reflect padding everywhere (np.pad mode="reflect" = cv2.BORDER_REFLECT_101),
so the baselines treat the image border exactly like bilateral_gray does.
"""
import numpy as np
import cv2  # only cv2.filter2D (generic convolution, allowed)
from numpy.lib.stride_tricks import sliding_window_view

from .bilateral import gaussian_kernel


def gaussian_filter(image, sigma_domain, radius=None):
    """Gaussian smoothing with OUR kernel (the domain filter of Eq. 1-2).

    The kernel c is divided by its sum (this is k_d in Eq. 2), so the weights
    add up to 1 and a constant image stays the same.
    Same window as the bilateral filter: radius = ceil(2 * sigma_domain) by default,
    so "Gaussian vs bilateral" compares filters of the same size.

    Works on gray and color images (filter2D filters every channel the same way).
    """
    c = gaussian_kernel(sigma_domain, radius)
    c = c / c.sum()

    return cv2.filter2D(image.astype(np.float64), -1, c,
                        borderType=cv2.BORDER_REFLECT_101)


def median_filter(image, size=3):
    """Median filter with a size x size square window, written with numpy.

    For every pixel: take the size*size neighbours and replace the pixel by their
    median. An outlier (salt-and-pepper pixel) is never the median, so it disappears;
    a straight edge keeps its position because more than half of the window is
    on one side.

    size : odd window width (3 -> 3x3, 5 -> 5x5)
    Color images are filtered channel by channel.
    """
    if size % 2 == 0 or size < 1:
        raise ValueError("size must be an odd positive number (3, 5, 7, ...)")

    image = image.astype(np.float64)

    if image.ndim == 3:
        channels = [median_filter(image[:, :, k], size) for k in range(image.shape[2])]
        return np.stack(channels, axis=-1)

    radius = size // 2
    padded = np.pad(image, radius, mode="reflect")

    # windows[i, j] is the size x size neighbourhood centred on pixel (i, j).
    # sliding_window_view does not copy the data, it only makes a view.
    windows = sliding_window_view(padded, (size, size))

    return np.median(windows, axis=(-2, -1))
