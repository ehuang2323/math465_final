#Normalized loss against ell/sqrt(m) on fresh datasets, with ell = 1 as a negative control.
from src.predictions import make_P, k_near, projected_k_near
from src.data import gen_data
from src.metric import index_loss
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

ells = [1, 4, 8, 16, 32]
ms = [2 ** j for j in range(3, 15)]
n, k, trials = 5000, 10, 500
base = 2026
res_dir = Path(__file__).resolve().parent.parent / "results" / "sharpness"
res_dir.mkdir(parents=True, exist_ok=True)

loss = np.empty((len(ells), len(ms), trials))

start_time = time.perf_counter()
for a, ell in enumerate(ells):
    for i in range(trials):
        points, query = gen_data(n, ell, seed=[base, 4, ell, i])
        T = k_near(points, query, k)

        for b, m in enumerate(ms):
            P = make_P(m, ell, seed=[base, 5, ell, i, m])
            T_hat = projected_k_near(points, query, P, k)
            loss[a, b, i] = index_loss(T, T_hat)

    print(f"Completed ell = {ell}")
end_time = time.perf_counter()
print(f"Time passed: {end_time - start_time:.2f}")

frac = loss / k
average_loss_frac = np.mean(frac, axis=2)
sem_loss_frac = np.std(frac, axis=2, ddof=1) / np.sqrt(trials)
nonzero = np.sum(loss > 0, axis=2)
print("Trials with nonzero loss (rows = ell, cols = m):\n", nonzero)
print(f"Negative control ell = 1: total nonzero losses = {nonzero[0].sum()}")

fig, ax = plt.subplots(figsize=(8, 5))
for a, ell in enumerate(ells):
    x = ell / np.sqrt(ms)
    ax.errorbar(x, average_loss_frac[a] / x,
                yerr=1.96 * sem_loss_frac[a] / x, marker="o",
                capsize=3, label=f"ℓ = {ell}")
ax.set_xscale("log")
ax.set_ylim(bottom=0)
ax.set_xlabel("ℓ / √m")
ax.set_ylabel("Mean recall loss / (ℓ / √m)")
ax.set_title(f"Normalized loss (n = {n}, k = {k}, {trials} trials)")
ax.legend()
ax.grid(alpha=0.2)
fig.savefig(res_dir / "sharpness.png", dpi=200, bbox_inches="tight")
plt.close(fig)
