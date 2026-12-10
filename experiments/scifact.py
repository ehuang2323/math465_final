#Per-query recall loss on SciFact embeddings under Gaussian projections, against query LID.
from src.predictions import make_P, nearest
from src.metric import index_loss
from src.intrinsic_dimension import lid_estimate
from src.embeddings import scifact_embeddings
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path
import time

ms = [16, 32, 64, 128, 256, 384]
k, h, trials = 10, 20, 50
base = 2026
res_dir = Path(__file__).resolve().parent.parent / "results" / "scifact"
res_dir.mkdir(parents=True, exist_ok=True)

docs, queries = scifact_embeddings()
n_docs, d = docs.shape
nq = len(queries)
print(f"SciFact: {n_docs} documents, {nq} test queries, d = {d}")

T, dist = nearest(docs, queries, h + 10)
lid = np.array([lid_estimate(dist[q], h, corrected=True)[0] for q in range(nq)])

loss = np.empty((len(ms), nq, trials))

start_time = time.perf_counter()
for b, m in enumerate(ms):
    for t in range(trials):
        P = make_P(m, d, seed=[base, 14, m, t])
        T_hat = nearest(docs @ P.T, queries @ P.T, k)[0]
        for q in range(nq):
            loss[b, q, t] = index_loss(T[q, :k], T_hat[q])
    print(f"Completed m = {m}")
end_time = time.perf_counter()
print(f"Time passed: {end_time - start_time:.2f}")

frac = loss / k
query_loss = np.mean(frac, axis=2)
average_loss_frac = np.mean(query_loss, axis=1)
sem_loss_frac = np.std(np.mean(frac, axis=1), axis=1, ddof=1) / np.sqrt(trials)
rho = [spearmanr(lid, query_loss[b]).correlation for b in range(len(ms))]
for b, m in enumerate(ms):
    print(f"m = {m}: mean loss {average_loss_frac[b]:.4f} +/- {1.96 * sem_loss_frac[b]:.4f}, "
          f"Spearman(LID, loss) = {rho[b]:.3f}")

fig, ax = plt.subplots()
ax.errorbar(ms, average_loss_frac, yerr=1.96 * sem_loss_frac, marker="o", capsize=3)
ax.set_xscale("log", base=2)
ax.set_xlabel("Projection dimension m")
ax.set_ylabel("Mean recall loss")
ax.set_title(f"SciFact recall loss vs. m (k = {k}, {trials} projections, d = {d})")
ax.grid(alpha=0.2)
fig.savefig(res_dir / "raw_loss.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, m in zip(axes, [32, 128]):
    b = ms.index(m)
    ax.scatter(lid, query_loss[b], s=8, alpha=0.6)
    ax.set_title(f"m = {m}: Spearman ρ = {rho[b]:.3f}")
    ax.set_xlabel(f"Query LID (h = {h})")
    ax.set_ylabel("Query mean recall loss")
    ax.grid(alpha=0.2)
fig.savefig(res_dir / "loss_vs_lid.png", dpi=200, bbox_inches="tight")
plt.close(fig)

group = np.searchsorted(np.quantile(lid, [0.2, 0.4, 0.6, 0.8]), lid)
fig, ax = plt.subplots()
for g in range(5):
    x = np.median(lid[group == g]) / np.sqrt(ms)
    ax.plot(x, np.mean(query_loss[:, group == g], axis=1), marker="o", label=f"LID quintile {g + 1}")
x = np.geomspace(lid.min() / np.sqrt(ms[-1]), lid.max() / np.sqrt(ms[0]), 100)
ax.plot(x, np.minimum(0.3 * x, 1), "k:", label="0.3 * x (uniform ball)")
ax.set_xscale("log")
ax.set_xlabel("Group median LID / √m")
ax.set_ylabel("Mean recall loss")
ax.set_title("SciFact collapse by LID group")
ax.legend()
ax.grid(alpha=0.2)
fig.savefig(res_dir / "collapse.png", dpi=200, bbox_inches="tight")
plt.close(fig)
