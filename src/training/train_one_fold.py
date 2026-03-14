# -*- coding: utf-8 -*-
"""
Created on Sat Mar 14 12:54:21 2026

@author: Theop
"""

import numpy as np

def build_fixed_val_windows(val_ids, n_windows=2000, window=512, seed=123):
    """
    Retourne une liste fixe de (series_id, start_idx) pour la validation.
    n_windows = nombre de fenêtres fixes total
    """
    rng = np.random.default_rng(seed)
    windows = []

    # cache des longueurs (évite de recharger en boucle)
    lengths = {}

    while len(windows) < n_windows:
        sid = rng.choice(val_ids)

        if sid not in lengths:
            df = load_series_by_id(sid, columns=("step","anglez","enmo"))
            lengths[sid] = len(df)

        L = lengths[sid]
        if L < window:
            continue

        start = int(rng.integers(0, L - window))
        windows.append((sid, start))

    return windows

VAL_WINDOW = 512
VAL_FIXED_LIST = build_fixed_val_windows(val_ids, n_windows=2000, window=VAL_WINDOW, seed=123)
print("Fixed val windows:", len(VAL_FIXED_LIST), "| example:", VAL_FIXED_LIST[0])