"""Step 2: are Pythia and Herwig jets comparable apart from multiplicity?
Plots jet pT, jet width and multiplicity with a Herwig/Pythia ratio panel.
Run: python step2_check_samples.py   (needs common.py in the same folder)
"""
import numpy as np
import matplotlib.pyplot as plt
from common import load_jets

N = 100_000
data = {g: load_jets(g, N) for g in ["pythia", "herwig"]}

variables = {
    "jet_pt": ("Jet pT [GeV]", np.linspace(450, 650, 41)),
    "width": ("Jet width", np.linspace(0, 0.4, 41)),
    "mult": ("Particles per jet", np.arange(0.5, 151.5, 3)),
}

for key, (label, bins) in variables.items():
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    centres = 0.5 * (bins[1:] + bins[:-1])
    for col, (cls, name) in enumerate([(1, "Quark"), (0, "Gluon")]):
        counts = {}
        for gen, style in [("pythia", "-"), ("herwig", "--")]:
            d = data[gen]
            c, _ = np.histogram(d[key][d["y"] == cls], bins=bins)
            counts[gen] = c
            ax[0, col].step(centres, c / c.sum(), where="mid",
                            linestyle=style, label=gen.title())
        p, h = counts["pythia"], counts["herwig"]
        ratio = (h / h.sum()) / np.where(p > 0, p / p.sum(), np.nan)
        err = ratio * np.sqrt(1 / np.maximum(h, 1) + 1 / np.maximum(p, 1))
        ax[1, col].errorbar(centres, ratio, yerr=err, fmt="o", ms=3)
        ax[1, col].axhline(1, color="gray", lw=0.8)
        ax[1, col].set_ylim(0.5, 1.5)
        ax[1, col].set_xlabel(label)
        ax[0, col].set_title(f"{name} jets")
        ax[0, col].legend()
    ax[0, 0].set_ylabel("Fraction of jets")
    ax[1, 0].set_ylabel("Herwig / Pythia")
    fig.tight_layout()
    fig.savefig(f"check_{key}.png", dpi=200)
    print("saved", f"check_{key}.png")
