"""NumPy port of the Colab deskew, centering, and HOG transforms."""

import numpy as np


def deskew_centre(pixels):
    rows, cols = np.indices((28, 28))
    mass = pixels.sum() + 1e-12
    cy = (pixels * rows).sum() / mass
    cx = (pixels * cols).sum() / mass
    dy, dx = rows - cy, cols - cx
    mu11 = (pixels * dx * dy).sum() / mass
    mu02 = (pixels * dy ** 2).sum() / mass
    alpha = mu11 / mu02 if mu02 > 1e-6 else 0.0

    r_in = rows - 13.5 + cy
    c_in = cols - 13.5 + cx + alpha * (rows - 13.5)
    r0, c0 = np.floor(r_in).astype(int), np.floor(c_in).astype(int)
    fr, fc = r_in - r0, c_in - c0

    def at(r, c):
        valid = (r >= 0) & (r < 28) & (c >= 0) & (c < 28)
        return pixels[np.clip(r, 0, 27), np.clip(c, 0, 27)] * valid

    return (
        at(r0, c0) * (1 - fr) * (1 - fc)
        + at(r0 + 1, c0) * fr * (1 - fc)
        + at(r0, c0 + 1) * (1 - fr) * fc
        + at(r0 + 1, c0 + 1) * fr * fc
    )


def hog_features(pixels, cell, bins, block, trace=None):
    padded = np.pad(pixels, 1)
    gx = padded[1:-1, 2:] - padded[1:-1, :-2]
    gy = padded[2:, 1:-1] - padded[:-2, 1:-1]
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    pos = np.mod(np.arctan2(gy, gx), np.pi) / np.pi * bins
    floor = np.floor(pos)
    lo = floor.astype(int) % bins
    hi = (lo + 1) % bins
    w_hi = pos - floor
    n_cells = 28 // cell
    hist = np.zeros((n_cells, n_cells, bins))
    for y in range(n_cells):
        for x in range(n_cells):
            area = np.s_[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell]
            mag, lower, upper, weights = (a[area].ravel() for a in (magnitude, lo, hi, w_hi))
            for b in range(bins):
                hist[y, x, b] = (
                    (mag * (1 - weights) * (lower == b)).sum()
                    + (mag * weights * (upper == b)).sum()
                )
    features = []
    for y in range(n_cells - block + 1):
        for x in range(n_cells - block + 1):
            vector = hist[y:y + block, x:x + block].ravel()
            features.append(vector / np.sqrt((vector ** 2).sum() + 1e-6))
    vector = np.concatenate(features)
    if trace is not None:
        trace.update(deskewed=pixels, histograms=hist, hog=vector, cell=cell, bins=bins, block=block)
    return vector
