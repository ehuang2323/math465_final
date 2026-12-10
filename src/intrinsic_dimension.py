#Radial growth (MLE) estimate of local intrinsic dimension around a query.
import numpy as np

def lid_estimate(distances, h, corrected=False):
    if h < 3:
        raise ValueError("require h >= 3")
    distances = np.asarray(distances)
    r = np.sort(distances[distances > 0])
    excluded = len(distances) - len(r)
    if len(r) < h:
        raise ValueError("fewer than h positive distances")
    denom = np.sum(np.log(r[h - 1] / r[:h - 1]))
    if denom == 0:
        return np.nan, excluded
    if corrected:
        return (h - 2) / denom, excluded
    return (h - 1) / denom, excluded
