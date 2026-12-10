#Recall loss as a function of the number of neighbors k, reusing one ranking per projection.
from src.predictions import make_P
from src.data import gen_data
from src.metric import index_loss
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

ks = [1, 5, 10, 20, 50, 100]
ells = [4, 8, 16, 32]
ms = [32, 128, 512, 2048]
n, trials = 5000, 100
base = 2026
res_dir = Path(__file__).resolve().parent.parent / "results" / "neighbor_count"
res_dir.mkdir(parents=True, exist_ok=True)

loss = np.empty((len(ells), len(ms), len(ks), trials))

start_time = time.perf_counter()
for a, ell in enumerate(ells):
    for i in range(trials):
        points, query = gen_data(n, ell, seed=[base, 6, ell, i])
        X = points - query
        order = np.argsort(np.sum(X ** 2, axis=1))

        for b, m in enumerate(ms):
            P = make_P(m, ell, seed=[base, 7, ell, i, m])
            proj_order = np.argsort(np.sum((X @ (P.T @ P)) * X, axis=1))
            for c, k in enumerate(ks):
                loss[a, b, c, i] = index_loss(order[:k], proj_order[:k])

    print(f"Completed ell = {ell}")
end_time = time.perf_counter()
print(f"Time passed: {end_time - start_time:.2f}")

frac = loss / np.array(ks)[:, None]
average_loss_frac = np.mean(frac, axis=3)
sem_loss_frac = np.std(frac, axis=3, ddof=1) / np.sqrt(trials)
x = np.array(ells)[:, None] / np.sqrt(ms)
normalized = average_loss_frac / x[:, :, None]
print("Normalized loss (ell, m, k):\n", np.round(normalized, 3))

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
for a, ell in enumerate(ells):
    ax = axes.flat[a]
    for b, m in enumerate(ms):
        ax.errorbar(ks, normalized[a, b],
                    yerr=1.96 * sem_loss_frac[a, b] / x[a, b], marker="o",
                    capsize=3, label=f"m = {m}")
    ax.set_xscale("log")
    ax.set_title(f"ℓ = {ell}")
    ax.set_xlabel("Number of neighbors k")
    ax.set_ylabel("Mean recall loss / (ℓ / √m)")
    ax.grid(alpha=0.2)
    ax.legend()
fig.suptitle(f"Normalized loss vs. k (n = {n}, {trials} trials)")
fig.savefig(res_dir / "normalized_loss_vs_k.png", dpi=200, bbox_inches="tight")
plt.close(fig)
