"""Shared data loader. Keep this file in the same folder as the step scripts."""
import numpy as np
from energyflow.datasets import qg_jets

CHARGED_HADRONS = [211, 321, 2212, 3222, 3112, 3312, 3334]
NEUTRAL_HADRONS = [130, 310, 2112, 3122, 3322]


def load_jets(generator, n):
    """Load n jets from 'pythia' or 'herwig'.

    Returns a dict:
      feats : (n, particles, 7) = [pt fraction, dy, dphi, photon, e/mu,
              charged hadron, neutral hadron]; zero-padded
      y     : 1 = quark, 0 = gluon
      jet_pt, width, mult : jet-level variables (used for plots)
    """
    X, y = qg_jets.load(num_data=n, generator=generator, pad=True)
    pt = X[:, :, 0]
    mask = pt > 0
    jet_pt = pt.sum(axis=1)
    w = pt / jet_pt[:, None]

    # centre each jet on its pt-weighted centroid
    yphi = X[:, :, 1:3].astype(np.float64)
    centre = (w[:, :, None] * yphi).sum(axis=1)
    yphi = (yphi - centre[:, None, :]) * mask[:, :, None]
    width = (w * np.sqrt((yphi ** 2).sum(axis=2))).sum(axis=1)

    # particle type as 4 flags; padding and unlisted types are all zeros
    a = np.abs(np.rint(X[:, :, 3]).astype(int))
    pid = np.stack([
        a == 22,
        (a == 11) | (a == 13),
        np.isin(a, CHARGED_HADRONS),
        np.isin(a, NEUTRAL_HADRONS),
    ], axis=2).astype(np.float32)

    feats = np.concatenate([w[:, :, None], yphi, pid], axis=2).astype(np.float32)

    # sanity check: share of real particles that fall in none of the 4 classes
    other = (mask & (pid.sum(axis=2) == 0)).sum() / mask.sum()
    print(f"[{generator}] {len(y)} jets; particles in 'other' class: {other:.1%}")
    if other > 0.05:
        ids, counts = np.unique(a[mask & (pid.sum(axis=2) == 0)],
                                return_counts=True)
        print("  unclassified PDG ids:", dict(zip(ids.tolist(), counts.tolist())))

    return dict(feats=feats, y=y.astype(np.float32), jet_pt=jet_pt,
                width=width, mult=mask.sum(axis=1))
