#Swap probability formula checked against Monte Carlo.
from src.bounds import swap_probability
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

ms = [8, 32, 128]
phis = np.linspace(0, np.pi / 2, 13)
ratios = np.linspace(1, 2, 11)
fixed_ratio, fixed_phi = 1.1, np.pi / 2
draws = 100000
base = 2026
res_dir = Path(__file__).resolve().parent.parent / "results" / "swap"
res_dir.mkdir(parents=True, exist_ok=True)

def simulate(a, b, phi, m, seed):
    rng = np.random.default_rng(seed)
    P = rng.normal(loc=0.0, scale=1.0 / np.sqrt(m), size=(draws, m, 2))
    u = np.array([a, 0.0])
    v = b * np.array([np.cos(phi), np.sin(phi)])
    return np.mean(np.sum((P @ u) ** 2, axis=1) > np.sum((P @ v) ** 2, axis=1))

mc_phi = np.empty((len(ms), len(phis)))
mc_ratio = np.empty((len(ms), len(ratios)))

start_time = time.perf_counter()
for j, m in enumerate(ms):
    for i, phi in enumerate(phis):
        mc_phi[j, i] = simulate(1.0, fixed_ratio, phi, m, seed=[base, 8, m, i])
    for i, ratio in enumerate(ratios):
        mc_ratio[j, i] = simulate(1.0, ratio, fixed_phi, m, seed=[base, 9, m, i])
    print(f"Completed m = {m}")
end_time = time.perf_counter()
print(f"Time passed: {end_time - start_time:.2f}")

formula_phi = np.array([swap_probability(1.0, fixed_ratio, phis, m) for m in ms])
formula_ratio = np.array([swap_probability(1.0, ratios, fixed_phi, m) for m in ms])
error = max(np.max(np.abs(mc_phi - formula_phi)), np.max(np.abs(mc_ratio - formula_ratio)))
print(f"Max absolute error: {error:.4f}")
print("phi = 0 (formula, Monte Carlo):\n", formula_phi[:, 0], mc_phi[:, 0])
print("a = b (formula, Monte Carlo):\n", formula_ratio[:, 0], mc_ratio[:, 0])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for j, m in enumerate(ms):
    line, = axes[0].plot(phis, formula_phi[j], label=f"m = {m}")
    axes[0].plot(phis, mc_phi[j], "o", color=line.get_color())
    line, = axes[1].plot(ratios, formula_ratio[j], label=f"m = {m}")
    axes[1].plot(ratios, mc_ratio[j], "o", color=line.get_color())
axes[0].set_xlabel("Angle φ")
axes[0].set_title(f"b / a = {fixed_ratio}")
axes[1].set_xlabel("b / a")
axes[1].set_title("φ = π / 2")
for ax in axes:
    ax.set_ylabel("Swap probability")
    ax.grid(alpha=0.2)
    ax.legend()
fig.suptitle(f"Swap probability: formula (lines) vs. Monte Carlo (points, {draws} draws)")
fig.savefig(res_dir / "swap.png", dpi=200, bbox_inches="tight")
plt.close(fig)
