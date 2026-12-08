import numpy as np
from skimage.color import rgb2lab, lab2rgb  # color conversion: explicitly allowed by the brief

def gaussian_kernel(sigma_domain, radius = None): #if "radius = none" is not given, the funcition was a error 
    # because the if statement was not be executed and the variable "radius" was not be defined.
    
    if radius is None:
        radius = int(np.ceil(2 * sigma_domain))

    size = 2 * radius + 1
    c =np.zeros((size, size))

    for i in range(size):
        for j in range(size):

            x = i-radius
            y = j-radius
            c[i,j] = np.exp(-(x**2 + y**2)/(2*sigma_domain**2))


    return c 

def bilateral_gray_naive(image, sigma_domain, sigma_range, radius = None):
    if radius is None:
        radius = int(np.ceil(2 * sigma_domain))

    c = gaussian_kernel(sigma_domain, radius)

    border_reflect = np.pad(image,radius, mode ="reflect")
    #not zero padding because it will create a black border around the image and it will affect the result of the filter.

    x, y = image.shape
    output = np.zeros_like(image) #empty matrix with the same shape as the input image
    #np.zeros = creates an array of GIVEN SHAPE, filled with zeros.

    for i in range(x):
        for j in range(y):
            window = border_reflect[i : i + 2 * radius + 1, j : j + 2 * radius + 1]
            center = image[i, j]
            s = np.exp(-((window - center)**2)/(2*sigma_range**2))
            bilateral_w = c*s

            output[i,j]= np.sum(bilateral_w *window)/np.sum(bilateral_w) #output with normalization
    
    return output

def bilateral_gray(img, sigma_domain, sigma_range, radius = None):

    if radius is None:
        radius = int(np.ceil(2 * sigma_domain))

    c = gaussian_kernel(sigma_domain, radius)
    padded = np.pad(img, radius, mode = "reflect")
    r, co = img.shape

    numerator = np.zeros((r, co))
    denominator = np.zeros((r, co))

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):

            shifted = padded[radius + dy : radius + dy + r, radius + dx : radius + dx + co]
            s = np.exp(-((shifted - img) ** 2) / (2 * sigma_range ** 2))
            w = c[dy + radius, dx + radius] * s
            numerator += w * shifted
            denominator += w

    return numerator / denominator


# =============================================================================
# K5 - Color versions (Yusuf CANBAŞ)
# Paper: Tomasi & Manduchi (1998), Section 5 "Experiments with color images"
#
# Input convention for every function below:
#   img_rgb : float64 array, shape (H, W, 3), values in [0, 255]  (same as load_rgb)
#   output  : float64 array, shape (H, W, 3), values in [0, 255]
# =============================================================================

def bilateral_rgb_separate(img_rgb, sigma_domain, sigma_range, radius=None):
    """Bilateral filter applied to R, G, B independently.

    Every channel gets its OWN range weight s, so at a red/blue edge the
    R channel and the B channel can decide differently which neighbours are
    similar. The channels get out of sync and mixtures (pink/purple) survive.
    We keep it only as a comparison against bilateral_lab.

    sigma_domain : pixels
    sigma_range  : gray levels (0-255 scale), same as bilateral_gray
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("expected an (H, W, 3) RGB image")

    # Reuse Oe1's fast gray filter on each channel, then stack back to (H, W, 3).
    channels = [bilateral_gray(img_rgb[:, :, k], sigma_domain, sigma_range, radius)
                for k in range(3)]
    return np.stack(channels, axis=-1)


def bilateral_lab(img_rgb, sigma_domain, sigma_range_lab, radius=None):
    """Bilateral filter in CIE-Lab with ONE weight shared by all channels.

    Range distance = Euclidean distance in Lab (Delta E):
        ||f(xi) - f(x)|| = sqrt(dL^2 + da^2 + db^2)
    s = exp(-1/2 * (DeltaE / sigma_range_lab)^2)        (Eq. 5-6, Gaussian case)

    Why Lab: small Euclidean distances in Lab match perceived color differences,
    and because one weight w is used for L, a and b together, the filter only
    averages colors that look alike -> no new (false) colors at edges (Fig. 6d).

    sigma_domain    : pixels
    sigma_range_lab : Delta-E units, NOT gray levels! (L is 0-100, a/b about -128..127)
                      Reasonable values to try: 5, 10, 20.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("expected an (H, W, 3) RGB image")

    if radius is None:
        radius = int(np.ceil(2 * sigma_domain))

    c = gaussian_kernel(sigma_domain, radius)  # domain weights (Eq. 1-2), same as gray

    # rgb2lab expects floats in [0, 1], our images are [0, 255] -> divide first.
    # (This is the "scale trap" from the plan: forgetting /255 gives nonsense Lab.)
    lab = rgb2lab(np.clip(img_rgb, 0, 255) / 255.0)

    # Pad only the two spatial axes; the channel axis gets (0, 0).
    padded = np.pad(lab, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    rows, cols, _ = lab.shape

    numerator = np.zeros_like(lab)          # (H, W, 3): sum of w * f(xi) for L, a, b
    denominator = np.zeros((rows, cols))    # (H, W)   : k(x) = sum of w

    # Same trick as bilateral_gray: loop over the window OFFSETS, not over pixels.
    # For each offset we look at the whole image shifted by (dy, dx) at once.
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = padded[radius + dy: radius + dy + rows,
                             radius + dx: radius + dx + cols, :]

            # Squared Delta E between each pixel and its neighbour at (dy, dx).
            # Summing over axis=2 combines L, a, b into ONE distance per pixel.
            dist2 = np.sum((shifted - lab) ** 2, axis=2)

            s = np.exp(-dist2 / (2 * sigma_range_lab ** 2))      # range weight
            w = c[dy + radius, dx + radius] * s                   # bilateral weight, (H, W)

            # w[..., None] has shape (H, W, 1) -> broadcasts to all 3 channels,
            # i.e. the SAME weight is applied to L, a and b.
            numerator += w[..., None] * shifted
            denominator += w

    # The center offset (0,0) always contributes c=1 * s=1, so denominator >= 1, never 0.
    out_lab = numerator / denominator[..., None]

    # Back to RGB in [0, 255]. An average of Lab colors can fall a hair outside the
    # sRGB gamut; lab2rgb clips it to [0, 1], we clip once more for safety.
    out_rgb = lab2rgb(out_lab) * 255.0
    return np.clip(out_rgb, 0, 255)


def iterate(fn, img, n, **kwargs):
    """Apply a filter n times in a row (Fig. 7: 5 iterations -> cartoon-like image).

    fn     : any filter function, e.g. bilateral_lab
    kwargs : passed to fn on every iteration, e.g. sigma_domain=3, sigma_range_lab=10
    n = 0 returns an unchanged copy.

    Example: iterate(bilateral_lab, img, 5, sigma_domain=3, sigma_range_lab=10)
    """
    out = img.copy()  # copy so the caller's image is never modified
    for _ in range(n):
        out = fn(out, **kwargs)
    return out

#K6 - bilateral filter with lut (look-up table) optimization - Yusuf Burak Cinoğlu
def bilateral_gray_lut(img, sigma_domain, sigma_range, radius=None):
    # The LUT only works if the image has integer gray values in [0, 255]
    assert np.all(img == np.round(img)) and img.min() >= 0 and img.max() <= 255

    if radius is None:
        radius = int(np.ceil(2 * sigma_domain))

    c = gaussian_kernel(sigma_domain, radius)
    padded = np.pad(img, radius, mode="reflect")
    r, co = img.shape

    # Precompute s once for every possible difference (-255 ... 255)
    diffs = np.arange(-255, 256)
    table = np.exp(-(diffs ** 2) / (2 * sigma_range ** 2))

    numerator = np.zeros((r, co))
    denominator = np.zeros((r, co))

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = padded[radius + dy : radius + dy + r, radius + dx : radius + dx + co]
            index = (shifted - img).astype(int) + 255  # difference -> position in the table
            s = table[index]
            w = c[dy + radius, dx + radius] * s
            numerator += w * shifted
            denominator += w

    return numerator / denominator
