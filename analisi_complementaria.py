#!/usr/bin/env python3
"""Anàlisi complementària a partir de les prediccions desades pel notebook.

Recalcula, sense tornar a entrenar cap model:
  1. El contrast exploratori de la memòria (secció 4.6): diferència de caigudes
     c23 -> c40 entre models i diferència Xception - ViT-B/16 a c40, amb el mateix
     bootstrap per clústers de vídeo que fa servir el notebook (secció 8).
  2. Una comprovació de robustesa: el mateix bootstrap, però remostrejant
     parelles d'identitats (columna `group`) en lloc de vídeos.

Ús:
    python analisi_complementaria.py results_mitja/predictions/ensemble_frames.csv

El fitxer d'entrada el genera el notebook (columnes: model, quality, uid, frame,
label, method, group, prob, thr). No es publica al repositori perquè deriva de
FaceForensics++.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

B, SEED, ALPHA = 2000, 42, 0.05
MODELS, QUALITIES = ["Xception", "ViT-B/16"], ["c23", "c40"]


def load(path):
    ens = pd.read_csv(path)
    return {(m, q): ens[(ens.model == m) & (ens.quality == q)]
            .sort_values(["uid", "frame"]).reset_index(drop=True)
            for m in MODELS for q in QUALITIES}


def bootstrap(cache, unit):
    """Bootstrap aparellat: la mateixa mostra de clústers per als dos models i les dues qualitats."""
    ref = cache[(MODELS[0], "c23")]
    rng = np.random.default_rng(SEED)
    if unit == "uid":      # vídeos, estratificant per classe (igual que el notebook)
        vids = ref.drop_duplicates("uid")[["uid", "label"]]
        strata = [vids.uid[vids.label == c].values for c in (0, 1)]
    else:                  # parelles: cada parella conté vídeos de les dues classes
        strata = [ref[unit].drop_duplicates().values]
    idx = {k: d.groupby(unit).indices for k, d in cache.items()}
    boots = {k: np.empty(B) for k in cache}
    for b in range(B):
        sample = np.concatenate([rng.choice(v, len(v), replace=True) for v in strata])
        for k, d in cache.items():
            rows = np.concatenate([idx[k][u] for u in sample])
            boots[k][b] = roc_auc_score(d.label.values[rows], d.prob.values[rows])
    return boots, sum(len(v) for v in strata)


def p_two_sided(x):
    return min(1.0, 2 * min((np.sum(x <= 0) + 1) / (len(x) + 1), (np.sum(x >= 0) + 1) / (len(x) + 1)))


def report(cache, unit, name):
    boots, n = bootstrap(cache, unit)
    pt = {k: roc_auc_score(d.label, d.prob) for k, d in cache.items()}
    X, V = MODELS
    print(f"\n== Bootstrap per clústers de {name} ({n} clústers, B = {B}, llavor {SEED}) ==")
    for k in cache:
        lo, hi = np.quantile(boots[k], [ALPHA / 2, 1 - ALPHA / 2])
        print(f"AUC {k[0]:9s} {k[1]}: {pt[k]:.4f}  IC 95%: {lo:.4f} a {hi:.4f}")
    rows = {
        "H2: Xception - ViT-B/16 (c23)": (pt[(X, "c23")] - pt[(V, "c23")], boots[(X, "c23")] - boots[(V, "c23")]),
        "Xception - ViT-B/16 (c40)": (pt[(X, "c40")] - pt[(V, "c40")], boots[(X, "c40")] - boots[(V, "c40")]),
        "Diferència de caigudes": ((pt[(X, "c23")] - pt[(X, "c40")]) - (pt[(V, "c23")] - pt[(V, "c40")]),
                                   (boots[(X, "c23")] - boots[(X, "c40")]) - (boots[(V, "c23")] - boots[(V, "c40")])),
    }
    for label, (est, x) in rows.items():
        lo, hi = np.quantile(x, [ALPHA / 2, 1 - ALPHA / 2])
        print(f"{label}: {est:.4f}  IC 95%: {lo:.4f} a {hi:.4f}  p bilateral: {p_two_sided(x):.4f}")
    for m in MODELS:
        x = boots[(m, "c23")] - boots[(m, "c40")]
        print(f"H3: caiguda {m}: {pt[(m, 'c23')] - pt[(m, 'c40')]:.4f}  "
              f"límit inferior unilateral 95%: {np.quantile(x, ALPHA):.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    data = load(sys.argv[1])
    report(data, "uid", "vídeo")
    report(data, "group", "parella")
