#Recall loss as the database grows, using nested prefixes of one large dataset per trial.
from src.predictions import make_P, k_near, projected_k_near
from src.data import gen_data
from src.metric import index_loss
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

ns = [1000, 5000, 10000, 100000, 1000000]
ells = [4, 8, 16, 32]
ms = [32, 128, 512]
k, trials = 10, 100
base = 2026
res_dir = Path(__file__).resolve().parent.parent / "results" / "database_size"
res_dir.mkdir(parents=True, exist_ok=True)

loss = np.empty((len(ells), len(ns), len(ms), trials))

start_time = time.perf_counter()
for a, ell in enumerate(ells):
    for i in range(trials):
        all_points, query = gen_data(ns[-1], ell, seed=[base, 2, ell, i])
        Ps = [make_P(m, ell, seed=[base, 3, ell, i, m]) for m in ms]

        for c, n in enumerate(ns):
            points = all_points[:n]
            T = k_near(points, query, k)

            for b, m in enumerate(ms):
                T_hat = projected_k_near(points, query, Ps[b], k)
                loss[a, c, b, i] = index_loss(T, T_hat)

    print(f"Completed ell = {ell}")
end_time = time.perf_counter()
print(f"Time passed: {end_time - start_time:.2f}")

frac = loss / k
average_loss_frac = np.mean(frac, axis=3)
sem_loss_frac = np.std(frac, axis=3, ddof=1) / np.sqrt(trials)
for a, ell in enumerate(ells):
    print(f"ell = {ell}, average loss fraction (rows = n, cols = m):\n", average_loss_frac[a])

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
for a, ell in enumerate(ells):
    ax = axes.flat[a]
    for b, m in enumerate(ms):
        ax.errorbar(ns, average_loss_frac[a, :, b],
                    yerr=1.96 * sem_loss_frac[a, :, b], marker="o",
                    capsize=3, label=f"m = {m}")
    ax.set_xscale("log")
    ax.set_title(f"ℓ = {ell}")
    ax.set_xlabel("Number of points n")
    ax.set_ylabel("Mean recall loss")
    ax.grid(alpha=0.2)
    ax.legend()
fig.suptitle(f"Recall loss vs. dataset size (k = {k}, {trials} trials)")
fig.savefig(res_dir / "loss_vs_n.png", dpi=200, bbox_inches="tight")
plt.close(fig)

diff = frac - frac[:, :1]
average_diff = np.mean(diff, axis=3)
sem_diff = np.std(diff, axis=3, ddof=1) / np.sqrt(trials)

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
for a, ell in enumerate(ells):
    ax = axes.flat[a]
    for b, m in enumerate(ms):
        ax.errorbar(ns, average_diff[a, :, b],
                    yerr=1.96 * sem_diff[a, :, b], marker="o",
                    capsize=3, label=f"m = {m}")
    ax.axhline(0, color="k", lw=1)
    ax.set_xscale("log")
    ax.set_title(f"ℓ = {ell}")
    ax.set_xlabel("Number of points n")
    ax.set_ylabel(f"Loss minus loss at n = {ns[0]}")
    ax.grid(alpha=0.2)
    ax.legend()
fig.suptitle("Paired difference from the smallest database (same P)")
fig.savefig(res_dir / "diff_from_baseline.png", dpi=200, bbox_inches="tight")
plt.close(fig)
