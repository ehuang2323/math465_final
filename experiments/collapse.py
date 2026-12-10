#Recall loss over intrinsic dimension and projection dimension, plotted against ell/sqrt(m).
from src.predictions import make_P, k_near, projected_k_near
from src.data import gen_data
from src.metric import index_loss
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

ells = [4, 8, 16, 32]
ms = [2 ** j for j in range(3, 14)]
n, k, trials = 5000, 10, 200
base = 2026
res_dir = Path(__file__).resolve().parent.parent / "results" / "collapse"
res_dir.mkdir(parents=True, exist_ok=True)

loss = np.empty((len(ells), len(ms), trials))

start_time = time.perf_counter()
for a, ell in enumerate(ells):
    for i in range(trials):
        points, query = gen_data(n, ell, seed=[base, 0, ell, i])
        T = k_near(points, query, k)

        for b, m in enumerate(ms):
            P = make_P(m, ell, seed=[base, 1, ell, i, m])
            T_hat = projected_k_near(points, query, P, k)
            loss[a, b, i] = index_loss(T, T_hat)

    print(f"Completed ell = {ell}")
end_time = time.perf_counter()
print(f"Time passed: {end_time - start_time:.2f}")

frac = loss / k
average_loss_frac = np.mean(frac, axis=2)
sem_loss_frac = np.std(frac, axis=2, ddof=1) / np.sqrt(trials)
print("Average loss fraction (rows = ell, cols = m):\n", average_loss_frac)

fig, ax = plt.subplots()
for a, ell in enumerate(ells):
    ax.errorbar(ms, average_loss_frac[a],
                yerr=1.96 * sem_loss_frac[a], marker="o",
                capsize=3, label=f"ℓ = {ell}")
ax.set_xscale("log", base=2)
ax.set_xlabel("Projection dimension m")
ax.set_ylabel("Mean recall loss")
ax.set_title(f"Recall loss vs. m (n = {n}, k = {k}, {trials} trials)")
ax.legend()
ax.grid(alpha=0.2)
fig.savefig(res_dir / "raw_loss.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots()
for a, ell in enumerate(ells):
    x = ell / np.sqrt(ms)
    ax.errorbar(x, average_loss_frac[a],
                yerr=1.96 * sem_loss_frac[a], marker="o",
                capsize=3, label=f"ℓ = {ell}")
ax.set_xscale("log")
ax.set_xlabel("ℓ / √m")
ax.set_ylabel("Mean recall loss")
ax.set_title("Collapse of recall loss on ℓ / √m")
ax.legend()
ax.grid(alpha=0.2)
fig.savefig(res_dir / "collapse.png", dpi=200, bbox_inches="tight")
plt.close(fig)
