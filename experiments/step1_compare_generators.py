"""Step 1: how different are Pythia and Herwig jets?


Setup:  pip install energyflow numpy matplotlib scikit-learn
Run:    python step1_compare_generators.py
The first run downloads the datasets, so it needs internet.
"""
import numpy as np
import matplotlib.pyplot as plt
from energyflow.datasets import qg_jets
from sklearn.metrics import roc_auc_score

N = 100_000  # jets per generator
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
bins = np.arange(0.5, 100.5, 2)

for gen, style in [("pythia", "-"), ("herwig", "--")]:
    # X: (jets, particles, [pt, rapidity, phi, pdgid]), zero-padded
    # y: 1 = quark, 0 = gluon
    X, y = qg_jets.load(num_data=N, generator=gen, pad=True)
    multiplicity = (X[:, :, 0] > 0).sum(axis=1)

    for ax, label, name in [(axes[0], 1, "Quark"), (axes[1], 0, "Gluon")]:
        m = multiplicity[y == label]
        ax.hist(m, bins=bins, density=True, histtype="step",
                linestyle=style, label=gen.title())
        ax.set_title(f"{name} jets")
        print(f"{gen:7s} {name}: mean {m.mean():.2f} "
              f"+/- {m.std() / np.sqrt(len(m)):.2f}")

    # Baseline tagger: gluons tend to have more particles
    print(f"{gen:7s} multiplicity-only AUC: "
          f"{roc_auc_score(y, -multiplicity):.3f}")

for ax in axes:
    ax.set_xlabel("Particles per jet")
    ax.legend()
axes[0].set_ylabel("Density")
fig.tight_layout()
fig.savefig("multiplicity.png", dpi=200)
