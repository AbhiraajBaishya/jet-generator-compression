"""Step 9: is the pruning asymmetry just an artefact of GLOBAL pruning?

Global pruning ranks all weights together, so it cuts layers unevenly (and the
two families have different weight scales per layer). Here we ALSO prune
LAYER-WISE: every Linear layer loses the same fraction of its smallest weights.
If the Pythia-trained family still loses more AUC than the Herwig-trained
family, the effect is not an artefact of how global pruning allocates cuts.

Uses the 15 seeds per family already in models/ (from steps 4, 6 and 8).
Output: loss_plot.png and printed tables.   Run: python step9_layerwise_control.py
Note: uniform layer-wise pruning also prunes the tiny 7-input first layer at the
same rate; that is deliberate (uniform control), not a recommended practice.
"""
import copy
import numpy as np
import torch
import torch.nn.utils.prune as prune
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score
from common import load_jets
from pfn_lib import PFN, device, predict, prune_model, linears

N, SEEDS = 100_000, 15
LEVELS = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8]
b = int(0.85 * N)
PATH = {"pythia": "models/kin+type_seed{}.pt", "herwig": "models/herwig_kin+type_seed{}.pt"}
print("device:", device)


def prune_layerwise(model, amount):
    m = copy.deepcopy(model)
    for l in linears(m):
        prune.l1_unstructured(l, "weight", amount=amount)
        prune.remove(l, "weight")
    return m


SCHEMES = {"global": prune_model, "layer-wise": prune_layerwise}

test = {}
for gen in PATH:
    d = load_jets(gen, N)
    d["feats"][:, :, 1:3] *= 10
    test[gen] = (torch.tensor(d["feats"][b:]).to(device), d["y"][b:])


def auc(model, gen):
    X, y = test[gen]
    return roc_auc_score(y, predict(model, X).astype(np.float64))


# loss[scheme][family][test_gen] -> (SEEDS, len(LEVELS)): AUC lost vs the same unpruned model
loss = {s: {f: {t: np.zeros((SEEDS, len(LEVELS))) for t in test} for f in PATH} for s in SCHEMES}
for fam in PATH:
    for seed in range(SEEDS):
        base = PFN(d_in=7).to(device)
        base.load_state_dict(torch.load(PATH[fam].format(seed), map_location=device))
        base.eval()
        a0 = {t: auc(base, t) for t in test}
        for sname, fn in SCHEMES.items():
            for i, lev in enumerate(LEVELS):
                m = fn(base, lev)
                for t in test:
                    loss[sname][fam][t][seed, i] = a0[t] - auc(m, t)
    print(f"done {fam}", flush=True)

sem = lambda x: x.std(ddof=1, axis=0) / np.sqrt(x.shape[0])

# ---- tables ----
for sname in SCHEMES:
    print(f"\n=== {sname} pruning: AUC lost vs own unpruned model ({SEEDS} seeds/family, Welch t-test) ===")
    print(f"{'sparsity':>8s}  {'test':8s}{'P-trained':>16s}{'H-trained':>16s}{'ratio P/H':>11s}{'p-value':>10s}")
    for i, lev in enumerate(LEVELS):
        for t in test:
            lP, lH = loss[sname]["pythia"][t][:, i], loss[sname]["herwig"][t][:, i]
            ratio = lP.mean() / lH.mean() if lH.mean() > 0 else float("nan")
            p = stats.ttest_ind(lP, lH, equal_var=False).pvalue
            print(f"{lev:8.1f}  {t:8s}{lP.mean():10.4f}+/-{lP.std(ddof=1)/np.sqrt(SEEDS):.4f}"
                  f"{lH.mean():10.4f}+/-{lH.std(ddof=1)/np.sqrt(SEEDS):.4f}{ratio:11.2f}{p:10.4f}")

# ---- plot: rows = scheme, cols = test Herwig, test Pythia, ratio ----
fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
for r, sname in enumerate(SCHEMES):
    for c, t in enumerate(["herwig", "pythia"]):
        for fam, st in [("pythia", "-o"), ("herwig", "--s")]:
            y = loss[sname][fam][t]
            ax[r, c].errorbar(LEVELS, y.mean(0), yerr=sem(y), fmt=st, capsize=3,
                              label=f"trained on {fam.title()}")
        ax[r, c].set_title(f"{sname} pruning, tested on {t.title()}")
        ax[r, c].set_ylabel("AUC lost vs unpruned")
        ax[r, c].legend()
    for t, col in [("herwig", "C0"), ("pythia", "C1")]:
        mP, mH = loss[sname]["pythia"][t].mean(0), loss[sname]["herwig"][t].mean(0)
        sP, sH = sem(loss[sname]["pythia"][t]), sem(loss[sname]["herwig"][t])
        ok = (mP > 0) & (mH > 0) & (np.array(LEVELS) >= 0.4)
        rr = mP / np.where(mH > 0, mH, np.nan)
        err = rr * np.sqrt((sP / np.where(mP > 0, mP, np.nan)) ** 2 +
                           (sH / np.where(mH > 0, mH, np.nan)) ** 2)
        ax[r, 2].errorbar(np.array(LEVELS)[ok], rr[ok], yerr=err[ok], fmt="-o",
                          capsize=3, color=col, label=f"test {t.title()}")
    ax[r, 2].axhline(1, color="gray", lw=0.8)
    ax[r, 2].set_title(f"{sname}: loss ratio (Pythia-trained / Herwig-trained)")
    ax[r, 2].set_ylabel("ratio of AUC losses")
    ax[r, 2].legend()
for a_ in ax[1]:
    a_.set_xlabel("Fraction of weights pruned (no retraining)")
fig.tight_layout()
fig.savefig("loss_plot.png", dpi=200)
print("\nsaved loss_plot.png")
np.savez("layerwise_results.npz", levels=LEVELS,
         **{f"{s}_{f}_{t}": loss[s][f][t] for s in loss for f in loss[s] for t in loss[s][f]})
