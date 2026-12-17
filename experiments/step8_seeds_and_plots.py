"""Step 8: test the pruning asymmetry properly.

1. Trains extra seeds (resumable: skips any model file that already exists)
   for BOTH families (Pythia-trained, Herwig-trained) up to SEEDS each.
2. Post-hoc global magnitude pruning at several sparsities, AUC on held-out
   Pythia and Herwig jets  ->  sparsity_plot.png
3. Welch t-tests: does the Pythia-trained family lose MORE AUC than the
   Herwig-trained family at the same sparsity?
4. Weight diagnostics: weight scale and per-layer pruning of each family.

Needs common.py and pfn_lib.py (the updated one from step 7), plus the models/ folder.
Run: python step8_seeds_and_plots.py
Colab can reset: download/copy models/ to Google Drive now and then.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score
from common import load_jets
from pfn_lib import PFN, device, train, predict, prune_model

N, SEEDS, EPOCHS = 100_000, 15, 30
LEVELS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8]
a, b = int(0.7 * N), int(0.85 * N)
PATH = {"pythia": "models/kin+type_seed{}.pt", "herwig": "models/herwig_kin+type_seed{}.pt"}
os.makedirs("models", exist_ok=True)
print("device:", device)

data = {}
for gen in PATH:
    d = load_jets(gen, N)
    d["feats"][:, :, 1:3] *= 10
    data[gen] = dict(Xtr=d["feats"][:a], ytr=d["y"][:a], Xva=d["feats"][a:b],
                     yva=d["y"][a:b], Xte=d["feats"][b:], yte=d["y"][b:])
Xte = {g: torch.tensor(data[g]["Xte"]).to(device) for g in data}

# ---- 1. train missing seeds -------------------------------------------------
for fam in PATH:
    for seed in range(SEEDS):
        p = PATH[fam].format(seed)
        if os.path.exists(p):
            continue
        D = data[fam]
        m = train(D["Xtr"], D["ytr"], D["Xva"], D["yva"], seed, EPOCHS)
        torch.save(m.state_dict(), p)
        print(f"trained {fam} seed {seed}", flush=True)


def load(fam, seed):
    m = PFN(d_in=7).to(device)
    m.load_state_dict(torch.load(PATH[fam].format(seed), map_location=device))
    m.eval()
    return m


# ---- 2. pruning sweep -------------------------------------------------------
A = {f: {t: np.zeros((SEEDS, len(LEVELS))) for t in data} for f in PATH}
for fam in PATH:
    for seed in range(SEEDS):
        base = load(fam, seed)
        for i, lev in enumerate(LEVELS):
            m = base if lev == 0 else prune_model(base, lev)
            for t in data:
                s = predict(m, Xte[t]).astype(np.float64)
                A[fam][t][seed, i] = roc_auc_score(data[t]["yte"], s)
    print(f"swept {fam}", flush=True)

sem = lambda x, axis=0: x.std(ddof=1, axis=axis) / np.sqrt(x.shape[axis])
cost_H = A["herwig"]["herwig"] - A["pythia"]["herwig"]     # per seed (arbitrary seed pairing)
cost_P = A["pythia"]["pythia"] - A["herwig"]["pythia"]

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for k, t in enumerate(["herwig", "pythia"]):
    for fam, st in [("pythia", "-o"), ("herwig", "--s")]:
        ax[k].errorbar(LEVELS, A[fam][t].mean(0), yerr=sem(A[fam][t]), fmt=st,
                       capsize=3, label=f"trained on {fam.title()}")
    ax[k].set_title(f"Tested on {t.title()} jets")
    ax[k].set_xlabel("Fraction of weights pruned (no retraining)")
    ax[k].set_ylabel("AUC")
    ax[k].legend()
for c, lab in [(cost_H, "test Herwig: H-trained - P-trained"),
               (cost_P, "test Pythia: P-trained - H-trained")]:
    ax[2].errorbar(LEVELS, c.mean(0), yerr=sem(c), fmt="-o", capsize=3, label=lab)
ax[2].axhline(0, color="gray", lw=0.8)
ax[2].set_title("Training-mismatch cost")
ax[2].set_xlabel("Fraction of weights pruned")
ax[2].set_ylabel("AUC difference")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig("sparsity_plot.png", dpi=200)
print("saved sparsity_plot.png")

# ---- 3. Welch tests ---------------------------------------------------------
print(f"\n=== Extra AUC lost by the Pythia-trained family vs the Herwig-trained family "
      f"(n = {SEEDS} seeds each; Welch t-test) ===")
print(f"{'sparsity':>8s}  {'test':8s}{'loss P-trained':>16s}{'loss H-trained':>16s}"
      f"{'difference':>12s}{'p-value':>10s}")
for i, lev in enumerate(LEVELS[1:], start=1):
    for t in ["herwig", "pythia"]:
        lP = A["pythia"][t][:, 0] - A["pythia"][t][:, i]
        lH = A["herwig"][t][:, 0] - A["herwig"][t][:, i]
        p = stats.ttest_ind(lP, lH, equal_var=False).pvalue
        print(f"{lev:8.1f}  {t:8s}{lP.mean():10.4f}+/-{sem(lP):.4f}"
              f"{lH.mean():10.4f}+/-{sem(lH):.4f}{lP.mean() - lH.mean():+12.4f}{p:10.4f}")
print("(12 tests: expect roughly one p<0.05 by chance; look for a consistent trend)")

# ---- 4. weight diagnostics --------------------------------------------------
print("\n=== Weight diagnostics (mean over seeds) ===")
names = [n for n, m in load("pythia", 0).named_modules() if isinstance(m, nn.Linear)]
mean_abs = {f: np.zeros((SEEDS, len(names))) for f in PATH}
spars70 = {f: np.zeros((SEEDS, len(names))) for f in PATH}
for fam in PATH:
    for seed in range(SEEDS):
        mdl = load(fam, seed)
        pr = prune_model(mdl, 0.7)
        for j, ((_, l), (_, lp)) in enumerate(zip(
                [(n, m) for n, m in mdl.named_modules() if isinstance(m, nn.Linear)],
                [(n, m) for n, m in pr.named_modules() if isinstance(m, nn.Linear)])):
            mean_abs[fam][seed, j] = l.weight.abs().mean().item()
            spars70[fam][seed, j] = (lp.weight == 0).float().mean().item()
print(f"{'layer':8s}{'mean|w| Pythia-tr':>20s}{'mean|w| Herwig-tr':>20s}"
      f"{'pruned@70% Pythia-tr':>24s}{'pruned@70% Herwig-tr':>24s}")
for j, n in enumerate(names):
    print(f"{n:8s}{mean_abs['pythia'][:, j].mean():14.4f}+/-{sem(mean_abs['pythia'][:, j]):.4f}"
          f"{mean_abs['herwig'][:, j].mean():14.4f}+/-{sem(mean_abs['herwig'][:, j]):.4f}"
          f"{spars70['pythia'][:, j].mean():14.3f}+/-{sem(spars70['pythia'][:, j]):.3f}"
          f"{spars70['herwig'][:, j].mean():14.3f}+/-{sem(spars70['herwig'][:, j]):.3f}")

np.savez("seeds_results.npz", levels=LEVELS,
         **{f"auc_{f}_{t}": A[f][t] for f in A for t in A[f]})
