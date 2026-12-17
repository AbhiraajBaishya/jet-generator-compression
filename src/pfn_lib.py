"""Shared PFN code: model, training, evaluation. Used by step4 and later scripts."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from common import load_jets

device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")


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


def prepare_data(n=100_000):
    """Load both generators. Pythia is split 70/15/15; Herwig is test only."""
    py, hw = load_jets("pythia", n), load_jets("herwig", n)
    for d in (py, hw):
        d["feats"][:, :, 1:3] *= 10    # rescale small coordinates
    a, b = int(0.7 * n), int(0.85 * n)
    return dict(
        Xtr=py["feats"][:a], ytr=py["y"][:a],
        Xva=py["feats"][a:b], yva=py["y"][a:b],
        Xpy=py["feats"][b:], ypy=py["y"][b:],
        Xhw=hw["feats"], yhw=hw["y"])


def train(Xtr, ytr, Xva, yva, seed, epochs=30, batch=256):
    """Train a PFN; keep the epoch with the best PYTHIA validation AUC."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr_t = torch.tensor(Xtr).to(device)
    ytr_t = torch.tensor(ytr).to(device)
    Xva_t = torch.tensor(Xva).to(device)
    model = PFN(d_in=Xtr.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state = 0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
        auc = roc_auc_score(yva, predict(model, Xva_t))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def evaluate(model, X, y):
    """Return (AUC, gluon rejection at 50% quark efficiency)."""
    s = predict(model, torch.tensor(X).to(device))
    return roc_auc_score(y, s), bkg_rejection(y, s)


# ---------- compression helpers (used by step7; step5 keeps its own copies) ----------
import copy
import torch.nn.utils.prune as prune


def linears(model):
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


def prune_model(model, amount):
    """Global magnitude pruning of all Linear weights, no retraining."""
    m = copy.deepcopy(model)
    prune.global_unstructured([(l, "weight") for l in linears(m)],
                              pruning_method=prune.L1Unstructured, amount=amount)
    for l in linears(m):
        prune.remove(l, "weight")
    return m


def quantize_model(model, bits):
    """SIMULATED symmetric per-output-channel weight quantisation (weights only)."""
    m = copy.deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for l in linears(m):
            w = l.weight
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
            l.weight.copy_(torch.round(w / scale).clamp(-qmax, qmax) * scale)
    return m


def sparsity(model):
    w = torch.cat([l.weight.flatten() for l in linears(model)])
    return (w == 0).float().mean().item()


def ece(y, p, bins=15):
    """Expected calibration error."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())
