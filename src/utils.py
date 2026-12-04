from skimage import data
from skimage.color import rgb2gray
import numpy as np
import cv2  # only cv2.filter2D (generic convolution, allowed)
from .bilateral import gaussian_kernel  # our own domain kernel

def load_gray(name): # load a image from skimage.data and convert it to grayscale if it is RGB

    x = getattr(data,name)
    image = x()

    if (image.ndim == 3):
        image = rgb2gray(image)*255
    else:
        image = image.astype(np.float64)
    
    return image

def load_rgb(name):

    y = getattr(data,name)
    image = y()

    image = image.astype(np.float64)
    return image

def make_step(r,c,low,high, noise_sigma, seed):

    image = np.full((r,c),low, dtype=np.float64)
    image[:,c//2:] = high

    rng  = np.random.default_rng(seed)
    noise = rng.normal(0, noise_sigma, (r,c))
    image = image + noise

    return image


def make_color_edge(rows, cols, left=(255, 0, 0), right=(0, 0, 255),
                    blur_sigma=1.0, noise_sigma=0.0, seed=0):
    """Synthetic vertical color edge for E4 / Fig. 6 (Oegrenci 2).

    Left half = `left` color, right half = `right` color (default red | blue).
    A light Gaussian blur makes a soft transition, like a real photographed edge:
    those few in-between pixels are the pink/purple band the paper talks about.

    Returns float64 (rows, cols, 3) in [0, 255], same convention as load_rgb.
    blur_sigma  : pixels, 0 = perfectly sharp edge
    noise_sigma : gray levels, Gaussian noise added to every channel (0 = none)
    seed        : fixed seed so every run of the notebook gives the same image
    """
    image = np.zeros((rows, cols, 3), dtype=np.float64)
    image[:, :cols // 2] = left    # broadcasting: the 3-tuple fills every pixel
    image[:, cols // 2:] = right

    if blur_sigma > 0:
        # Our own Gaussian kernel, normalized so it sums to 1 (otherwise it
        # would brighten the image). We do NOT use cv2.GaussianBlur (see plan).
        k = gaussian_kernel(blur_sigma)
        k = k / k.sum()
        # filter2D works on all 3 channels at once; BORDER_REFLECT_101 is the
        # same border rule as np.pad(mode="reflect") used in our filters.
        image = cv2.filter2D(image, -1, k, borderType=cv2.BORDER_REFLECT_101)

    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        image = image + rng.normal(0, noise_sigma, image.shape)

    return np.clip(image, 0, 255)
