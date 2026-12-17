"""Step 4: which inputs drive the Pythia -> Herwig gap?

Trains the PFN with different input feature sets (5 seeds each), tests on
held-out Pythia and on Herwig, and saves every model to ./models/.
Run: python step4_ablation.py   (needs common.py and pfn_lib.py alongside)
Takes roughly 3x as long as step 3.
"""
import os
import numpy as np
import torch
from pfn_lib import device, prepare_data, train, evaluate

SEEDS, EPOCHS = 5, 30
# Column 0 (pt fraction) must always be included: it is the PFN weight.
# Columns: 0 pt, 1-2 position (dy, dphi), 3-6 particle type flags
CONFIGS = {
    "kinematics": [0, 1, 2],
    "kin+type": [0, 1, 2, 3, 4, 5, 6],
    "type_only": [0, 3, 4, 5, 6],
}

print("device:", device)
os.makedirs("models", exist_ok=True)
D = prepare_data()
results = {}

for name, cols in CONFIGS.items():
    rows = []
    for seed in range(SEEDS):
        model = train(D["Xtr"][:, :, cols], D["ytr"],
                      D["Xva"][:, :, cols], D["yva"], seed, EPOCHS)
        a_py, r_py = evaluate(model, D["Xpy"][:, :, cols], D["ypy"])
        a_hw, r_hw = evaluate(model, D["Xhw"][:, :, cols], D["yhw"])
        rows.append((a_py, a_hw, r_py, r_hw))
        torch.save(model.state_dict(), f"models/{name}_seed{seed}.pt")
        print(f"{name:11s} seed {seed}: AUC py {a_py:.4f} hw {a_hw:.4f} | "
              f"rej py {r_py:.1f} hw {r_hw:.1f}")
    results[name] = np.array(rows)
    np.savetxt(f"ablation_{name}.csv", results[name], delimiter=",",
               header="auc_pythia,auc_herwig,rej_pythia,rej_herwig")

print("\n=== Summary (mean +/- std over seeds) ===")
print(f"{'inputs':11s} {'AUC Pythia':>14s} {'AUC Herwig':>14s} "
      f"{'drop':>8s} {'rej py':>10s} {'rej hw':>10s}")
for name, r in results.items():
    m, s = r.mean(0), r.std(0, ddof=1)
    print(f"{name:11s} {m[0]:.4f}+/-{s[0]:.4f} {m[1]:.4f}+/-{s[1]:.4f} "
          f"{m[0]-m[1]:8.4f} {m[2]:6.1f}+/-{s[2]:.1f} {m[3]:6.1f}+/-{s[3]:.1f}")
