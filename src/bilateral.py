import numpy as np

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
