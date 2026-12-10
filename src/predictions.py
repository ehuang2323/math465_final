#Gaussian projection matrix and exact / projected nearest neighbor search.
import numpy as np

def make_P(m, d, seed):
    rng = np.random.default_rng(seed)
    P = rng.normal(loc=0.0, scale=1.0 / np.sqrt(m), size=(m, d))
    return P

def k_near(points, query, k):
    distances = np.sum((points - query) ** 2, axis=1)
    return np.argpartition(distances, k - 1)[:k]

def projected_k_near(points, query, P, k):
    X = points - query
    G = P.T @ P
    distances_sq = np.sum((X @ G) * X, axis=1)
    return np.argpartition(distances_sq, k - 1)[:k]

def nearest(docs, queries, k):
    distances_sq = np.sum(queries ** 2, axis=1)[:, None] + np.sum(docs ** 2, axis=1) - 2 * queries @ docs.T
    order = np.argsort(distances_sq, axis=1, kind="stable")[:, :k]
    distances = np.sqrt(np.maximum(np.take_along_axis(distances_sq, order, axis=1), 0))
    return order, distances
