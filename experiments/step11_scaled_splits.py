"""Step 11: the confirmatory study (see PREREGISTRATION.md; commit that file first).

300,000 jets per generator, SPLITS independent random 70/15/15 splits. Per split:
one Pythia-trained and one Herwig-trained PFN, evaluated on that split's test jets
of both generators, then pruned (global and layer-wise, no retraining).
Resumable: finished splits are stored in results_big/, models in models_big/.
Needs bigdata.py and pfn_lib.py (the updated one from step 7) in the same folder.
Run: python step11_scaled_splits.py
"""
import copy
import os
import shutil
import numpy as np
import torch
import torch.nn.utils.prune as prune
from scipy import stats
from sklearn.metrics import roc_auc_score
from bigdata import load_big
from pfn_lib import PFN, device, train, predict, prune_model, linears

N, SPLITS, EPOCHS = 300_000, 6, 30
LEVELS = [0.4, 0.5, 0.6, 0.7, 0.8]
GENS = ["pythia", "herwig"]
SCHEMES = ["global", "layer-wise"]
ALPHA = 0.05 / 4                      # four primary tests, Bonferroni
os.makedirs("models_big", exist_ok=True)
os.makedirs("results_big", exist_ok=True)
print("device:", device)

# Automatic Google Drive backup. In a Colab cell, run BEFORE this script:
#   from google.colab import drive; drive.mount('/content/drive')
DRIVE = "/content/drive/MyDrive"
BACKUP = f"{DRIVE}/jet_backup"


def backup():
    if not os.path.isdir(DRIVE):
        print("Drive not mounted: no backup made", flush=True)
        return
    for d in ("models_big", "results_big"):
        shutil.copytree(d, f"{BACKUP}/{d}", dirs_exist_ok=True)
    print("backed up to", BACKUP, flush=True)


def restore():
    for d in ("models_big", "results_big"):
        if os.path.isdir(f"{BACKUP}/{d}"):
            shutil.copytree(f"{BACKUP}/{d}", d, dirs_exist_ok=True)
            print("restored", d, "from Drive", flush=True)


restore()


def prune_layerwise(model, amount):
    m = copy.deepcopy(model)
    for l in linears(m):
        prune.l1_unstructured(l, "weight", amount=amount)
        prune.remove(l, "weight")
    return m


PRUNERS = {"global": prune_model, "layer-wise": prune_layerwise}


def split_idx(k):
    p = np.random.RandomState(1000 + k).permutation(N)
    a, b = int(0.7 * N), int(0.85 * N)
    return p[:a], p[a:b], p[b:]


todo = [k for k in range(SPLITS) if not os.path.exists(f"results_big/split{k}.npz")]
if todo:
    data = {g: load_big(g, N) for g in GENS}
    for k in todo:
        tr, va, te = split_idx(k)
        models = {}
        for fam in GENS:
            path = f"models_big/{fam}_split{k}.pt"
            if os.path.exists(path):
                m = PFN(d_in=7).to(device)
                m.load_state_dict(torch.load(path, map_location=device))
                m.eval()
            else:
                X, y = data[fam]
                m = train(X[tr], y[tr], X[va], y[va], seed=k, epochs=EPOCHS)
                torch.save(m.state_dict(), path)
            models[fam] = m
            print(f"split {k}: {fam}-trained model ready", flush=True)
        Xte = {g: torch.tensor(data[g][0][te]).to(device) for g in GENS}
        yte = {g: data[g][1][te] for g in GENS}

        def auc(model, g):
            return roc_auc_score(yte[g], predict(model, Xte[g]).astype(np.float64))

        A = np.array([[auc(models[f], g) for g in GENS] for f in GENS])   # [train, test]
        loss = np.zeros((len(SCHEMES), 2, 2, len(LEVELS)))               # [scheme, train, test, level]
        for si, s in enumerate(SCHEMES):
            for fi, f in enumerate(GENS):
                for li, lev in enumerate(LEVELS):
                    pm = PRUNERS[s](models[f], lev)
                    for gi, g in enumerate(GENS):
                        loss[si, fi, gi, li] = A[fi, gi] - auc(pm, g)
        np.savez(f"results_big/split{k}.npz", auc=A, loss=loss)
        del Xte
        torch.cuda.empty_cache()
        print(f"split {k} done: AUC [[P->P, P->H],[H->P, H->H]] =\n{np.round(A, 4)}", flush=True)
        backup()

# ---------------- aggregate ----------------
files = [f"results_big/split{k}.npz" for k in range(SPLITS)
         if os.path.exists(f"results_big/split{k}.npz")]
R = [np.load(f) for f in files]
n = len(R)
auc = np.stack([r["auc"] for r in R])            # (n, train, test)
loss = np.stack([r["loss"] for r in R])          # (n, scheme, train, test, level)
se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
ci95 = lambda x: stats.t.ppf(0.975, len(x) - 1) * se(x)
P, H = 0, 1
print(f"\n=== {n} splits, {N} jets per generator; mean +/- SE ===")
parts = {
    "apparent drop (P-trained: test P minus test H)": auc[:, P, P] - auc[:, P, H],
    "test-sample effect (P->P minus H->H)": auc[:, P, P] - auc[:, H, H],
    "training mismatch on Herwig test (H->H minus P->H)": auc[:, H, H] - auc[:, P, H],
    "training mismatch on Pythia test (P->P minus H->P)": auc[:, P, P] - auc[:, H, P],
}
for name, v in parts.items():
    print(f"{name:55s} {v.mean():+.4f} +/- {se(v):.4f}")

print("\n=== AUC lost by pruning: P-trained vs H-trained (paired by split) ===")
print(f"{'scheme':11s}{'sparsity':>8s}  {'test':8s}{'P-trained':>12s}{'H-trained':>12s}"
      f"{'ratio':>8s}{'diff +/- SE':>20s}{'p (2-sided)':>13s}")
for si, s in enumerate(SCHEMES):
    for li, lev in enumerate(LEVELS):
        for gi, g in enumerate(GENS):
            lp, lh = loss[:, si, P, gi, li], loss[:, si, H, gi, li]
            d = lp - lh
            p = stats.ttest_1samp(d, 0.0).pvalue if n > 2 else float("nan")
            ratio = lp.mean() / lh.mean() if lh.mean() > 0 else float("nan")
            print(f"{s:11s}{lev:8.1f}  {g:8s}{lp.mean():12.4f}{lh.mean():12.4f}"
                  f"{ratio:8.2f}{d.mean():+12.4f}+/-{se(d):.4f}{p:13.4f}")

print(f"\n=== PRE-SPECIFIED PRIMARY TESTS (Bonferroni alpha = {ALPHA:.4f}, n = {n} splits) ===")
if n < 3:
    print("need at least 3 splits")
else:
    L70 = LEVELS.index(0.7)
    tests = [
        ("1. mismatch on Herwig test > 0", parts["training mismatch on Herwig test (H->H minus P->H)"], "greater"),
        ("2. mismatch on Pythia test > 0", parts["training mismatch on Pythia test (P->P minus H->P)"], "greater"),
        ("3. global 70%: P-trained loses more (Herwig test)",
         loss[:, 0, P, H, L70] - loss[:, 0, H, H, L70], "greater"),
        ("4. layer-wise 70%: any difference (Herwig test)",
         loss[:, 1, P, H, L70] - loss[:, 1, H, H, L70], "two-sided"),
    ]
    for name, v, alt in tests:
        p = stats.ttest_1samp(v, 0.0, alternative=alt).pvalue
        verdict = "SIGNIFICANT" if p < ALPHA else "not significant"
        print(f"{name:55s} mean {v.mean():+.4f}  95% CI [{v.mean() - ci95(v):+.4f}, "
              f"{v.mean() + ci95(v):+.4f}]  p = {p:.4f}  {verdict}")
    print("Reminder: a non-significant test 4 is NOT proof of no effect; read its confidence interval.")
