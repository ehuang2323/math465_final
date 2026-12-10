#Distance-only bound compared to the observed loss.
from src.predictions import make_P
from src.data import gen_data
from src.bounds import distance_bound
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

ells = [4, 8, 16, 32]
ms = [2 ** j for j in range(3, 14)]
n, k, trials = 5000, 10, 200
base = 2026
res_dir = Path(__file__).resolve().parent.parent / "results" / "bound"
res_dir.mkdir(parents=True, exist_ok=True)

loss = np.empty((len(ells), len(ms), trials))
count = np.empty((len(ells), len(ms), trials))
bound = np.empty((len(ells), len(ms), trials))

start_time = time.perf_counter()
for a, ell in enumerate(ells):
    for i in range(trials):
        points, query = gen_data(n, ell, seed=[base, 10, ell, i])
        X = points - query
        distances = np.linalg.norm(X, axis=1)
        r = np.sort(distances)
        theta = np.sqrt(r[k - 1] * r[k])
        inside = distances <= r[k - 1]

        for b, m in enumerate(ms):
            P = make_P(m, ell, seed=[base, 11, ell, i, m])
            proj = np.sqrt(np.sum((X @ (P.T @ P)) * X, axis=1))
            cut = np.partition(proj, k - 1)[k - 1]
            loss[a, b, i] = np.sum(inside & (proj > cut))
            count[a, b, i] = np.sum(inside & (proj > theta)) + np.sum(~inside & (proj <= theta))
            bound[a, b, i] = distance_bound(distances, k, theta, m)

    print(f"Completed ell = {ell}")
end_time = time.perf_counter()
print(f"Time passed: {end_time - start_time:.2f}")

print(f"Draws with L > A + B: {int(np.sum(loss > count))} of {loss.size}")
average_loss_frac = np.mean(loss, axis=2) / k
average_count_frac = np.mean(count, axis=2) / k
average_bound_frac = np.mean(bound, axis=2) / k
print("Average loss fraction (rows = ell, cols = m):\n", np.round(average_loss_frac, 3))
print("Average bound fraction (rows = ell, cols = m):\n", np.round(average_bound_frac, 3))
print("Bound / loss (rows = ell, cols = m):\n", np.round(average_bound_frac / average_loss_frac, 2))
print("Observed (A + B) / bound (rows = ell, cols = m):\n", np.round(average_count_frac / average_bound_frac, 3))

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
for a, ell in enumerate(ells):
    ax = axes.flat[a]
    ax.plot(ms, average_loss_frac[a], marker="o", label="Observed loss")
    ax.plot(ms, average_bound_frac[a], marker="o", label="Bound E[A] + E[B]")
    ax.axhline(1, color="k", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title(f"ℓ = {ell}")
    ax.set_xlabel("Projection dimension m")
    ax.set_ylabel("Fraction of k")
    ax.grid(alpha=0.2)
    ax.legend()
fig.suptitle(f"Distance-only bound vs. observed loss (n = {n}, k = {k}, {trials} trials)")
fig.savefig(res_dir / "bound.png", dpi=200, bbox_inches="tight")
plt.close(fig)
