"""Step 13: does global pruning disconnect parts of the Herwig-trained networks?

No data, no training. Loads the 12 models in models_big/ (from step 11), applies the same
global magnitude pruning as before, and inspects the resulting weight matrices:
  - sparsity per layer
  - share of units with NO remaining incoming weights (all-zero rows)
  - share of units with NO remaining outgoing weights (all-zero columns)
  - whether any layer is completely removed
Fine-tuning in step 12 used these same masks, and fixed masks cannot repair a layer
that was pruned away, so this tests one explanation for the reversal seen after fine-tuning.
Run: python step13_dead_layer_check.py   (needs pfn_lib.py; mount Drive first if models_big/ is gone)
"""
import os
import shutil
import numpy as np
import torch
import torch.nn as nn
from pfn_lib import PFN, prune_model

SPLITS = 6
LEVELS = [0.5, 0.7, 0.8, 0.9]
LAYERS = ["phi.0", "phi.2", "phi.4", "F.0", "F.2", "F.4"]
GENS = ["pythia", "herwig"]
DRIVE, BACKUP = "/content/drive/MyDrive", "/content/drive/MyDrive/jet_backup"
if (not os.path.isdir("models_big") or not os.listdir("models_big")) and os.path.isdir(f"{BACKUP}/models_big"):
    shutil.copytree(f"{BACKUP}/models_big", "models_big", dirs_exist_ok=True)
    print("restored models_big from Drive")
if not os.path.isdir("models_big"):
    raise SystemExit("models_big/ not found: run step 11 or mount Drive")


def layer_stats(w):
    """w: numpy weight matrix (out, in) -> sparsity, share of all-zero rows, share of all-zero columns"""
    z = (w == 0)
    return z.mean(), z.all(axis=1).mean(), z.all(axis=0).mean()


def load(fam, k):
    m = PFN(d_in=7)
    m.load_state_dict(torch.load(f"models_big/{fam}_split{k}.pt", map_location="cpu"))
    m.eval()
    return m


# res[fam][level] -> array (splits, layers, 3)
res = {f: {lev: np.zeros((SPLITS, len(LAYERS), 3)) for lev in LEVELS} for f in GENS}
for f in GENS:
    for k in range(SPLITS):
        base = load(f, k)
        for lev in LEVELS:
            mods = dict(prune_model(base, lev).named_modules())
            for j, name in enumerate(LAYERS):
                res[f][lev][k, j] = layer_stats(mods[name].weight.detach().cpu().numpy())

se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
for lev in LEVELS:
    print(f"\n=== global pruning at {lev:.0%} overall sparsity (mean +/- SE over {SPLITS} splits) ===")
    print(f"{'layer':7s}{'sparsity P-tr':>15s}{'sparsity H-tr':>15s}"
          f"{'dead rows P-tr':>16s}{'dead rows H-tr':>16s}{'dead cols P-tr':>16s}{'dead cols H-tr':>16s}")
    for j, name in enumerate(LAYERS):
        cells = []
        for col in (0, 1, 2):
            for f in GENS:
                v = res[f][lev][:, j, col]
                cells.append(f"{v.mean():9.3f}+/-{se(v):.3f}" if col == 0 else f"{v.mean():10.3f}+/-{se(v):.3f}")
        # reorder: sparsity P,H then rows P,H then cols P,H (already in that order)
        print(f"{name:7s}" + "".join(c.rjust(15 if i < 2 else 16) for i, c in enumerate(cells)))
    for f in GENS:
        n_dead = int(sum((res[f][lev][k, :, 0] >= 0.999).any() for k in range(SPLITS)))
        worst = res[f][lev][:, :, 0].max(axis=1)
        print(f"  {f}-trained: models with a layer >= 99.9% pruned: {n_dead}/{SPLITS}; "
              f"max layer sparsity per split: {np.round(worst, 3).tolist()}")
