"""Ikkala model bir xil sozlamalar bilan yaratiladi, shunda taqqoslash adolatli bo'ladi."""
from sklearn.ensemble import RandomForestClassifier

from scratch_rf import RandomForestScratch

N_TREES, MAX_DEPTH, MIN_SPLIT, N_FEATURES, SEED = 100, 10, 2, 4, 42


def make_scratch():
    return RandomForestScratch(
        n_trees=N_TREES, max_depth=MAX_DEPTH, min_samples_split=MIN_SPLIT,
        n_features=N_FEATURES, random_state=SEED,
    )


def make_sklearn():
    return RandomForestClassifier(
        n_estimators=N_TREES, max_depth=MAX_DEPTH, min_samples_split=MIN_SPLIT,
        max_features=N_FEATURES, random_state=SEED,
    )
