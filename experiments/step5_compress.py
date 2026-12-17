"""Step 5: shrink the trained PFNs after training and measure the Pythia -> Herwig gap.

Loads models/kin+type_seed{0..4}.pt (made by step4_ablation.py) and applies,
WITHOUT any retraining:
  - global magnitude pruning (zero out the smallest weights)
  - simulated weight quantisation to 8/6/4/3/2 bits
  - FP16
Run: python step5_compress.py   (needs common.py, pfn_lib.py and models/ alongside)

Quantisation here is SIMULATED: weights are rounded to the low-bit grid and
stored back as floats. Activations are not quantised. It shows the accuracy
effect of low precision, not real hardware speed-ups.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from sklearn.metrics import roc_auc_score
from pfn_lib import PFN, device, prepare_data, predict, bkg_rejection

SEEDS = 5
PRUNE_LEVELS = [0.5, 0.8, 0.9, 0.95, 0.98]
QUANT_BITS = [8, 6, 4, 3, 2]


def linears(model):
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


def prune_model(model, amount):
    m = copy.deepcopy(model)
    prune.global_unstructured([(l, "weight") for l in linears(m)],
                              pruning_method=prune.L1Unstructured, amount=amount)
    for l in linears(m):
        prune.remove(l, "weight")      # make the zeros permanent
    return m


def quantize_model(model, bits):
    m = copy.deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for l in linears(m):
            w = l.weight
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
            l.weight.copy_(torch.round(w / scale).clamp(-qmax, qmax) * scale)
    return m


def ece(y, p, bins=15):
    """Expected calibration error: how far predicted probabilities are from truth."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def metrics(model, X, y, half=False):
    Xt = torch.tensor(X).to(device)
    if half:
        model, Xt = copy.deepcopy(model).half(), Xt.half()
    s = predict(model, Xt).astype(np.float64)
    p = 1.0 / (1.0 + np.exp(-s))
    return roc_auc_score(y, s), bkg_rejection(y, s), ece(y, p)


def sparsity(model):
    w = torch.cat([l.weight.flatten() for l in linears(model)])
    return (w == 0).float().mean().item()


CONFIGS = [("baseline", lambda m: (m, False)), ("fp16", lambda m: (m, True))]
CONFIGS += [(f"int{b}", (lambda b: lambda m: (quantize_model(m, b), False))(b))
            for b in QUANT_BITS]
CONFIGS += [(f"prune{int(p * 100)}", (lambda p: lambda m: (prune_model(m, p), False))(p))
            for p in PRUNE_LEVELS]

print("device:", device)
D = prepare_data()
rows = {name: [] for name, _ in CONFIGS}

for seed in range(SEEDS):
    base = PFN(d_in=7).to(device)
    base.load_state_dict(torch.load(f"models/kin+type_seed{seed}.pt",
                                    map_location=device))
    base.eval()
    for name, make in CONFIGS:
        m, half = make(base)
        a_py, r_py, e_py = metrics(m, D["Xpy"], D["ypy"], half)
        a_hw, r_hw, e_hw = metrics(m, D["Xhw"], D["yhw"], half)
        rows[name].append((a_py, a_hw, r_py, r_hw, e_py, e_hw, sparsity(m)))
    print(f"seed {seed} done")

cols = "auc_py,auc_hw,rej_py,rej_hw,ece_py,ece_hw,sparsity"
base_drop = np.array([r[0] - r[1] for r in rows["baseline"]])
print("\n=== Post-hoc compression (mean +/- std over 5 seeds) ===")
print(f"{'config':9s} {'sparsity':>8s} {'AUC py':>8s} {'AUC hw':>14s} "
      f"{'drop':>8s} {'d(drop)':>16s} {'rej hw':>12s} {'ECE hw':>8s}")
for name, _ in CONFIGS:
    r = np.array(rows[name])
    np.savetxt(f"compress_{name}.csv", r, delimiter=",", header=cols)
    drop = r[:, 0] - r[:, 1]
    dd = drop - base_drop              # paired against the same seed's baseline
    print(f"{name:9s} {r[:,6].mean():8.2f} {r[:,0].mean():8.4f} "
          f"{r[:,1].mean():.4f}+/-{r[:,1].std(ddof=1):.4f} {drop.mean():8.4f} "
          f"{dd.mean():+8.4f}+/-{dd.std(ddof=1):.4f} "
          f"{r[:,3].mean():6.1f}+/-{r[:,3].std(ddof=1):.1f} {r[:,5].mean():8.4f}")
