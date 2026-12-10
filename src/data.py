#Gen data set in a unit ball with the query at the origin.
import numpy as np

def gen_data(n, ell, seed=None):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(size=(n, ell))
    direction = g / np.linalg.norm(g, axis=1, keepdims=True)
    r = rng.uniform(size=n) ** (1 / ell)
    points = r[:, None] * direction
    return points, np.zeros(ell)
