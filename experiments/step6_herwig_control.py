"""Step 6: the matched-training control.

Trains PFNs on HERWIG (5 seeds) and compares with the Pythia-trained PFNs from
step 4, on the same held-out test jets of BOTH generators. This separates:
  (a) test-sample effect : the two samples are not equally easy to tag
  (b) training mismatch  : a model trained on the 'wrong' generator does worse
                           than one trained on the 'right' one on the same test set
Run: python step6_herwig_control.py
Needs common.py, pfn_lib.py and models/kin+type_seed{0..4}.pt from step 4.
(If those are missing, the Pythia models are trained here and saved.)
"""
import os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from common import load_jets
from pfn_lib import PFN, device, train, predict, bkg_rejection

N, SEEDS, EPOCHS, EFF = 100_000, 5, 30, 0.7
a, b = int(0.7 * N), int(0.85 * N)          # 70 / 15 / 15 split, both generators
os.makedirs("models", exist_ok=True)
print("device:", device)

data = {}
for gen in ("pythia", "herwig"):
    d = load_jets(gen, N)
    d["feats"][:, :, 1:3] *= 10             # same rescaling as before
    data[gen] = dict(Xtr=d["feats"][:a], ytr=d["y"][:a],
                     Xva=d["feats"][a:b], yva=d["y"][a:b],
                     Xte=d["feats"][b:], yte=d["y"][b:])


def get_model(gen, seed):
    path = (f"models/kin+type_seed{seed}.pt" if gen == "pythia"
            else f"models/herwig_kin+type_seed{seed}.pt")
    if os.path.exists(path):
        m = PFN(d_in=7).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        return m
    D = data[gen]
    m = train(D["Xtr"], D["ytr"], D["Xva"], D["yva"], seed, EPOCHS)
    torch.save(m.state_dict(), path)
    return m


def metrics(model, gen):
    D = data[gen]
    s = predict(model, torch.tensor(D["Xte"]).to(device)).astype(np.float64)
    return roc_auc_score(D["yte"], s), bkg_rejection(D["yte"], s, EFF)


# R[train_gen][test_gen] -> array (seeds, 2) = [AUC, gluon rejection at 70% quark eff]
R = {tr: {te: [] for te in data} for tr in data}
for seed in range(SEEDS):
    for tr in data:
        m = get_model(tr, seed)
        for te in data:
            R[tr][te].append(metrics(m, te))
    print(f"seed {seed} done")
R = {tr: {te: np.array(v) for te, v in d.items()} for tr, d in R.items()}


def ms(x):
    return x.mean(), x.std(ddof=1)


n_test = len(data["pythia"]["yte"])
print(f"\n=== Train x Test, {n_test} test jets per generator, mean +/- std over {SEEDS} seeds ===")
print(f"{'':14s}{'test Pythia':>34s}{'test Herwig':>34s}")
for tr in data:
    row = f"train {tr:8s}"
    for te in data:
        am, asd = ms(R[tr][te][:, 0])
        rm, rsd = ms(R[tr][te][:, 1])
        row += f"   AUC {am:.4f}+/-{asd:.4f}  rej {rm:5.1f}+/-{rsd:.1f}"
    print(row)


def cost(target, matched, mismatched):
    """matched-training minus mismatched-training performance on the same test set"""
    out = []
    for k in (0, 1):
        m1, s1 = ms(R[matched][target][:, k])
        m2, s2 = ms(R[mismatched][target][:, k])
        out.append((m1 - m2, np.hypot(s1, s2), m1, m2))
    return out


print("\n=== Training-mismatch cost (same test set, matched minus mismatched) ===")
for target, matched, mismatched in [("herwig", "herwig", "pythia"),
                                    ("pythia", "pythia", "herwig")]:
    (dA, sA, _, _), (dR, sR, rm, rmm) = cost(target, matched, mismatched)
    print(f"test {target.title():6s}: train {matched.title()} vs train {mismatched.title()}: "
          f"dAUC = {dA:+.4f} +/- {sA:.4f} | d(rej@70%) = {dR:+.2f} +/- {sR:.2f} "
          f"({100 * dR / rm:.0f}% of the matched-model rejection)")

pp, hh = R["pythia"]["pythia"][:, 0].mean(), R["herwig"]["herwig"][:, 0].mean()
ph = R["pythia"]["herwig"][:, 0].mean()
print("\n=== Decomposing the apparent Pythia -> Herwig drop (AUC) ===")
print(f"apparent drop, Pythia-trained model (test P -> test H): {pp - ph:+.4f}")
print(f"  test-sample effect (matched models, P->P minus H->H): {pp - hh:+.4f}")
print(f"  training mismatch on Herwig test (H->H minus P->H):   {hh - ph:+.4f}")
print("(the last two add up to the first)")

print("\nRecovered fraction for a future adapted/compressed model with metric m on Herwig:")
print("  R = (m - AUC[P->H]) / (AUC[H->H] - AUC[P->H])   (as in Bal et al.)")
np.savez("control_results.npz", **{f"{tr}_{te}": R[tr][te]
                                    for tr in data for te in data})
