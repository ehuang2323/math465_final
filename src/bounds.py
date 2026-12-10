#Swap probability for a pair of points and the distance-only bound on expected loss.
import numpy as np
from scipy.stats import f, chi2

def swap_probability(a, b, phi, m):
    gap = b ** 2 - a ** 2
    root = np.sqrt(gap ** 2 + 4 * a ** 2 * b ** 2 * np.sin(phi) ** 2)
    return f.cdf((root - gap) / (root + gap), m, m)

def distance_bound(distances, k, theta, m):
    r = np.sort(distances)
    A = np.sum(chi2.sf(m * theta ** 2 / r[:k] ** 2, m))
    B = np.sum(chi2.cdf(m * theta ** 2 / r[k:] ** 2, m))
    return A + B
