"""Step 12: exploratory round 2 (see PREREGISTRATION_ADDENDUM.md; commit it first).

Reuses models_big/ and the same 6 splits as step 11. Per split:
  A. protected layer-wise pruning (first and output layers left alone), no retraining
  B. global pruning + 3 epochs of fine-tuning with fixed masks
  C. weight-scale and output-confidence diagnostics
Resumable; results in results_ft/, copied to Google Drive after each split.
Run (after mounting Drive in a cell):  python step12_finetune_and_diagnostics.py
Needs bigdata.py and pfn_lib.py (updated one) beside it.
"""
import copy
import os
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from scipy import stats
from sklearn.metrics import roc_auc_score
from bigdata import load_big
from pfn_lib import PFN, device, predict, linears

N, SPLITS = 300_000, 6
GENS = ["pythia", "herwig"]
PROT_LEVELS = [0.3, 0.4, 0.5, 0.6]
FT_LEVELS = [0.5, 0.7, 0.8, 0.9]
FT_EPOCHS, FT_LR, BATCH = 3, 1e-4, 256
PROTECTED = ("phi.0", "F.4")
LAYER_NAMES = ["phi.0", "phi.2", "phi.4", "F.0", "F.2", "F.4"]
os.makedirs("results_ft", exist_ok=True)
print("device:", device)

DRIVE = "/content/drive/MyDrive"
BACKUP = f"{DRIVE}/jet_backup"


def sync(src_names, to_drive):
    if not os.path.isdir(DRIVE):
        if to_drive:
            print("Drive not mounted: no backup made", flush=True)
        return
    for d in src_names:
        a, b = (d, f"{BACKUP}/{d}") if to_drive else (f"{BACKUP}/{d}", d)
        if os.path.isdir(a):
            shutil.copytree(a, b, dirs_exist_ok=True)


sync(["models_big", "results_ft"], to_drive=False)      # restore after a reset
if not os.path.isdir("models_big") or not os.listdir("models_big"):
    raise SystemExit("models_big/ is missing: run step11 first or restore it from Drive.")


def split_idx(k):
    p = np.random.RandomState(1000 + k).permutation(N)
    a, b = int(0.7 * N), int(0.85 * N)
    return p[:a], p[a:b], p[b:]


def load_model(fam, k):
    m = PFN(d_in=7).to(device)
    m.load_state_dict(torch.load(f"models_big/{fam}_split{k}.pt", map_location=device))
    m.eval()
    return m


def prune_protected(model, amount):
    m = copy.deepcopy(model)
    for name, l in m.named_modules():
        if isinstance(l, nn.Linear) and name not in PROTECTED:
            prune.l1_unstructured(l, "weight", amount=amount)
            prune.remove(l, "weight")
    return m


def prune_global_masked(model, amount):
    m = copy.deepcopy(model)
    prune.global_unstructured([(l, "weight") for l in linears(m)],
                              pruning_method=prune.L1Unstructured, amount=amount)
    return m                                              # masks stay active


def finetune(m, Xtr, ytr):
    opt = torch.optim.Adam(m.parameters(), lr=FT_LR)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(FT_EPOCHS):
        m.train()
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(m(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    m.eval()
    for l in linears(m):
        prune.remove(l, "weight")                         # make zeros permanent
    return m


def sparsity(m):
    w = torch.cat([l.weight.flatten() for l in linears(m)])
    return (w == 0).float().mean().item()


todo = [k for k in range(SPLITS) if not os.path.exists(f"results_ft/split{k}.npz")]
if todo:
    data = {g: load_big(g, N) for g in GENS}
    for k in todo:
        tr, va, te = split_idx(k)
        Xte = {g: torch.tensor(data[g][0][te]).to(device) for g in GENS}
        yte = {g: data[g][1][te] for g in GENS}
        auc = lambda m, g: roc_auc_score(yte[g], predict(m, Xte[g]).astype(np.float64))
        base = {f: load_model(f, k) for f in GENS}
        A = np.array([[auc(base[f], g) for g in GENS] for f in GENS])      # [train, test]

        prot_loss = np.zeros((2, 2, len(PROT_LEVELS)))
        prot_sp = np.zeros((2, len(PROT_LEVELS)))
        for fi, f in enumerate(GENS):
            for li, a in enumerate(PROT_LEVELS):
                pm = prune_protected(base[f], a)
                prot_sp[fi, li] = sparsity(pm)
                for gi, g in enumerate(GENS):
                    prot_loss[fi, gi, li] = A[fi, gi] - auc(pm, g)

        noft_loss = np.zeros((2, 2, len(FT_LEVELS)))
        ft_loss = np.zeros((2, 2, len(FT_LEVELS)))
        ft_sp = np.zeros((2, len(FT_LEVELS)))
        for fi, f in enumerate(GENS):
            Xtr = torch.tensor(data[f][0][tr]).to(device)
            ytr = torch.tensor(data[f][1][tr]).to(device)
            for li, a in enumerate(FT_LEVELS):
                pm = prune_global_masked(base[f], a)
                for gi, g in enumerate(GENS):
                    noft_loss[fi, gi, li] = A[fi, gi] - auc(pm, g)
                pm = finetune(pm, Xtr, ytr)
                ft_sp[fi, li] = sparsity(pm)
                for gi, g in enumerate(GENS):
                    ft_loss[fi, gi, li] = A[fi, gi] - auc(pm, g)
            del Xtr, ytr
            torch.cuda.empty_cache()

        wscale = np.zeros((2, len(LAYER_NAMES)))
        logit = np.zeros((2, 2))                                            # [train, test]
        for fi, f in enumerate(GENS):
            mods = dict(base[f].named_modules())
            wscale[fi] = [mods[n].weight.abs().mean().item() for n in LAYER_NAMES]
            for gi, g in enumerate(GENS):
                logit[fi, gi] = np.abs(predict(base[f], Xte[g])).mean()
        np.savez(f"results_ft/split{k}.npz", auc=A, prot_loss=prot_loss, prot_sp=prot_sp,
                 noft_loss=noft_loss, ft_loss=ft_loss, ft_sp=ft_sp, wscale=wscale, logit=logit)
        del Xte
        torch.cuda.empty_cache()
        print(f"split {k} done", flush=True)
        sync(["results_ft"], to_drive=True)

# ---------------- aggregate (EXPLORATORY) ----------------
R = [np.load(f"results_ft/split{k}.npz") for k in range(SPLITS)
     if os.path.exists(f"results_ft/split{k}.npz")]
n = len(R)
get = lambda key: np.stack([r[key] for r in R])
se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
P, H = 0, 1


def table(title, loss, levels, extra=None):
    print(f"\n=== {title} ({n} splits; paired by split; p-values descriptive only) ===")
    print(f"{'level':>6s}{'overall sp.':>12s}  {'test':8s}{'P-trained':>11s}{'H-trained':>11s}"
          f"{'ratio':>7s}{'diff +/- SE':>20s}{'p':>9s}")
    for li, lev in enumerate(levels):
        for gi, g in enumerate(GENS):
            lp, lh = loss[:, P, gi, li], loss[:, H, gi, li]
            d = lp - lh
            ratio = lp.mean() / lh.mean() if lh.mean() > 0 else float("nan")
            sp = extra[:, :, li].mean() if extra is not None else float("nan")
            print(f"{lev:6.1f}{sp:12.2f}  {g:8s}{lp.mean():11.4f}{lh.mean():11.4f}"
                  f"{ratio:7.2f}{d.mean():+12.4f}+/-{se(d):.4f}{stats.ttest_1samp(d, 0.0).pvalue:9.4f}")


table("A. protected layer-wise pruning (levels = per-layer fraction)",
      get("prot_loss"), PROT_LEVELS, get("prot_sp"))
table("B0. global pruning, NO fine-tuning", get("noft_loss"), FT_LEVELS, get("ft_sp"))
table("B1. global pruning + 3 epochs fine-tuning", get("ft_loss"), FT_LEVELS, get("ft_sp"))

W = get("wscale")
print(f"\n=== C. mean |weight| per layer (mean +/- SE over splits) ===")
print(f"{'layer':8s}{'Pythia-trained':>18s}{'Herwig-trained':>18s}{'diff (P-H)':>18s}")
for j, name in enumerate(LAYER_NAMES):
    d = W[:, P, j] - W[:, H, j]
    print(f"{name:8s}{W[:, P, j].mean():12.4f}+/-{se(W[:, P, j]):.4f}"
          f"{W[:, H, j].mean():12.4f}+/-{se(W[:, H, j]):.4f}{d.mean():+12.4f}+/-{se(d):.4f}")
L = get("logit")
print("\nmean |output logit| (confidence), by training family and test set:")
for fi, f in enumerate(GENS):
    print(f"  {f}-trained: test Pythia {L[:, fi, 0].mean():.3f} +/- {se(L[:, fi, 0]):.3f}, "
          f"test Herwig {L[:, fi, 1].mean():.3f} +/- {se(L[:, fi, 1]):.3f}")
