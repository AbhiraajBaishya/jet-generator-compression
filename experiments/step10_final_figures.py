"""Step 10: two clean poster figures from results you already saved.

Needs (made by earlier steps, in the same folder):
  control_results.npz   (step 6)  -> decomposition_bars.png
  seeds_results.npz     (step 8)  -> sparsity_two_panel.png
Run: python step10_final_figures.py     (no GPU, no data download)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- Figure 1: decomposition of the apparent Pythia -> Herwig drop ----------
c = np.load("control_results.npz")
pp, ph = c["pythia_pythia"][:, 0], c["pythia_herwig"][:, 0]      # Pythia-trained model
hh = c["herwig_herwig"][:, 0]                                    # Herwig-trained model
n = len(pp)
parts = {
    "Apparent drop\n(Pythia-trained model,\ntest Pythia → test Herwig)": pp - ph,
    "Test-sample effect\n(matched models,\nPythia vs Herwig test jets)": pp - hh,
    "Training mismatch\n(Herwig- vs Pythia-trained,\nsame Herwig test jets)": hh - ph,
}
fig, ax = plt.subplots(figsize=(7, 4.5))
means = [v.mean() for v in parts.values()]
sems = [v.std(ddof=1) / np.sqrt(n) for v in parts.values()]
bars = ax.bar(range(3), means, yerr=sems, capsize=5, color=["gray", "C0", "C1"])
for i, (m, s) in enumerate(zip(means, sems)):
    ax.text(i, m + s + 0.002, f"{m:.3f}", ha="center")
ax.set_xticks(range(3))
ax.set_xticklabels(list(parts.keys()), fontsize=8)
ax.set_ylabel("AUC difference")
ax.set_title(f"Where the Pythia→Herwig AUC drop comes from\n(error bars: SE over {n} seeds, initialisation only)",
             fontsize=10)
ax.set_ylim(0, 0.08)
ax.axhline(0, color="black", lw=0.8)
fig.tight_layout()
fig.savefig("decomposition_bars.png", dpi=200)
print("saved decomposition_bars.png")

# ---------- Figure 2: AUC vs pruned fraction, both test sets ----------
s = np.load("seeds_results.npz")
levels = s["levels"]
sem = lambda x: x.std(ddof=1, axis=0) / np.sqrt(x.shape[0])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k, t in enumerate(["herwig", "pythia"]):
    for fam, style in [("pythia", "-o"), ("herwig", "--s")]:
        a = s[f"auc_{fam}_{t}"]
        ax[k].errorbar(levels, a.mean(0), yerr=sem(a), fmt=style, capsize=3,
                       label=f"trained on {fam.title()}")
    ax[k].set_title(f"Tested on {t.title()} jets (global pruning)")
    ax[k].set_xlabel("Fraction of weights pruned (no retraining)")
    ax[k].set_ylabel("AUC")
    ax[k].legend()
fig.tight_layout()
fig.savefig("sparsity_two_panel.png", dpi=200)
print("saved sparsity_two_panel.png")
