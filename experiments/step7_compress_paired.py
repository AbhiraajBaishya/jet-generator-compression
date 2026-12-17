"""Step 7: does compression change the generator TRAINING-MISMATCH cost?

For every compression setting, the SAME compression is applied to the Pythia-trained
and the Herwig-trained PFNs (5 seeds each, no retraining). On held-out jets of each
generator we then compute

    cost_H = AUC[H-trained -> test H] - AUC[P-trained -> test H]
    cost_P = AUC[P-trained -> test P] - AUC[H-trained -> test P]

and the change of each versus the uncompressed models:  d(cost) = cost(config) - cost(baseline).
d(cost) > 0 : compression makes training on the wrong generator hurt MORE.
d(cost) < 0 : compression makes it hurt LESS.
d(cost) is computed seed by seed (seed s of each family, each against its own
baseline) and reported as mean +/- standard error over the 5 seeds.

Needs common.py, pfn_lib.py, and models/kin+type_seed*.pt (step 4) and
models/herwig_kin+type_seed*.pt (step 6).  Quantisation is simulated (weights only).
Run: python step7_compress_paired.py
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from common import load_jets
from pfn_lib import (PFN, device, predict, bkg_rejection, prune_model,
                     quantize_model, sparsity, ece)

N, SEEDS, EFF = 100_000, 5, 0.7
b = int(0.85 * N)                                   # test = last 15% (as in step 6)
CONFIGS = [("baseline", lambda m: m)]
CONFIGS += [(f"int{k}", (lambda k: lambda m: quantize_model(m, k))(k)) for k in (8, 6, 4, 3)]
CONFIGS += [(f"prune{int(p*100)}", (lambda p: lambda m: prune_model(m, p))(p))
            for p in (0.3, 0.5, 0.6, 0.7)]
FAMILY_PATH = {"pythia": "models/kin+type_seed{}.pt",
               "herwig": "models/herwig_kin+type_seed{}.pt"}

print("device:", device)
test = {}
for gen in ("pythia", "herwig"):
    d = load_jets(gen, N)
    d["feats"][:, :, 1:3] *= 10
    test[gen] = (torch.tensor(d["feats"][b:]).to(device), d["y"][b:])


def metrics(model, gen):
    X, y = test[gen]
    s = predict(model, X).astype(np.float64)
    return roc_auc_score(y, s), bkg_rejection(y, s, EFF), ece(y, 1 / (1 + np.exp(-s)))


# res[family][config][test_gen] -> (seeds, 3) = [AUC, rej@70%, ECE]
res = {f: {c: {g: [] for g in test} for c, _ in CONFIGS} for f in FAMILY_PATH}
spars = {c: [] for c, _ in CONFIGS}
for seed in range(SEEDS):
    for fam, path in FAMILY_PATH.items():
        base = PFN(d_in=7).to(device)
        base.load_state_dict(torch.load(path.format(seed), map_location=device))
        base.eval()
        for cname, make in CONFIGS:
            m = make(base)
            for g in test:
                res[fam][cname][g].append(metrics(m, g))
            if fam == "pythia":
                spars[cname].append(sparsity(m))
    print(f"seed {seed} done")
res = {f: {c: {g: np.array(v) for g, v in gd.items()} for c, gd in cd.items()}
       for f, cd in res.items()}


def sem(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def cost(cname, target, k):
    """per-seed cost on `target` generator for metric column k"""
    other = "pythia" if target == "herwig" else "herwig"
    return res[target][cname][target][:, k] - res[other][cname][target][:, k]


print(f"\n=== Paired compression, {SEEDS} seeds, mean +/- standard error ===")
print("cost = matched-training minus mismatched-training performance on the same test jets;")
print("d(cost) = change versus the uncompressed models (positive = more generator dependence)\n")
hdr = (f"{'config':9s}{'spars':>6s}{'AUC H<-H':>10s}{'AUC H<-P':>10s}"
       f"{'cost_H':>9s}{'d(cost_H)':>17s}{'cost_P':>9s}{'d(cost_P)':>17s}"
       f"{'d(rej cost_H)':>16s}{'ECE H<-P':>10s}")
print(hdr)
for cname, _ in CONFIGS:
    cH, cP = cost(cname, "herwig", 0), cost(cname, "pythia", 0)
    dH, dP = cH - cost("baseline", "herwig", 0), cP - cost("baseline", "pythia", 0)
    dR = cost(cname, "herwig", 1) - cost("baseline", "herwig", 1)
    print(f"{cname:9s}{np.mean(spars[cname]):6.2f}"
          f"{res['herwig'][cname]['herwig'][:,0].mean():10.4f}"
          f"{res['pythia'][cname]['herwig'][:,0].mean():10.4f}"
          f"{cH.mean():9.4f}{dH.mean():+10.4f}+/-{sem(dH):.4f}"
          f"{cP.mean():9.4f}{dP.mean():+10.4f}+/-{sem(dP):.4f}"
          f"{dR.mean():+10.2f}+/-{sem(dR):.2f}"
          f"{res['pythia'][cname]['herwig'][:,2].mean():10.4f}")

np.savez("paired_results.npz", **{f"{f}_{c}_{g}": res[f][c][g]
                                  for f in res for c in res[f] for g in test})
print("\nsaved paired_results.npz")
