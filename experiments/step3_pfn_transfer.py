"""Step 3: train a Particle Flow Network on Pythia, test on Pythia AND Herwig.
Run: python step3_pfn_transfer.py   (needs common.py in the same folder)
Use a GPU runtime on Colab (Runtime > Change runtime type > T4 GPU).
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from common import load_jets

N, EPOCHS, BATCH, SEEDS = 100_000, 30, 256, 5
device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)


class PFN(nn.Module):
    def __init__(self, d_in=7, hidden=128, latent=256):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, latent))
        self.F = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                               nn.Linear(hidden, hidden), nn.ReLU(),
                               nn.Linear(hidden, 1))

    def forward(self, x):
        weight = x[:, :, 0:1]          # pt fraction; padding has weight 0
        z = (weight * self.phi(x)).sum(dim=1)
        return self.F(z).squeeze(-1)


def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            out.append(model(X[i:i + 2048]).cpu())
    return torch.cat(out).numpy()


def bkg_rejection(y, s, eff=0.5):
    """Gluon rejection 1/eps_g at the given quark efficiency."""
    fpr, tpr, _ = roc_curve(y, s)
    return 1.0 / max(np.interp(eff, tpr, fpr), 1e-6)


py, hw = load_jets("pythia", N), load_jets("herwig", N)
for d in (py, hw):                     # rescale small coordinates
    d["feats"][:, :, 1:3] *= 10

n_tr, n_va = int(0.7 * N), int(0.15 * N)
tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, N)
T = lambda a: torch.tensor(a).to(device)
Xtr, ytr = T(py["feats"][tr]), T(py["y"][tr])
Xva, yva = T(py["feats"][va]), py["y"][va]
Xpy, ypy = T(py["feats"][te]), py["y"][te]
Xhw, yhw = T(hw["feats"]), hw["y"]

rows = []
for seed in range(SEEDS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PFN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state = 0, None
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        auc = roc_auc_score(yva, predict(model, Xva))
        if auc > best_auc:             # select epoch on PYTHIA validation only
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    s_py, s_hw = predict(model, Xpy), predict(model, Xhw)
    r = (roc_auc_score(ypy, s_py), roc_auc_score(yhw, s_hw),
         bkg_rejection(ypy, s_py), bkg_rejection(yhw, s_hw))
    rows.append(r)
    print(f"seed {seed}: AUC pythia {r[0]:.4f} herwig {r[1]:.4f} | "
          f"1/eps_g@50% pythia {r[2]:.1f} herwig {r[3]:.1f}")

rows = np.array(rows)
m, s = rows.mean(0), rows.std(0, ddof=1)
print(f"\nAUC Pythia: {m[0]:.4f} +/- {s[0]:.4f}")
print(f"AUC Herwig: {m[1]:.4f} +/- {s[1]:.4f}")
print(f"AUC drop:   {m[0]-m[1]:.4f}")
print(f"Gluon rejection @50% quark eff: Pythia {m[2]:.1f}+/-{s[2]:.1f}, "
      f"Herwig {m[3]:.1f}+/-{s[3]:.1f}")
np.savetxt("pfn_results.csv", rows, delimiter=",",
           header="auc_pythia,auc_herwig,rej_pythia,rej_herwig")
