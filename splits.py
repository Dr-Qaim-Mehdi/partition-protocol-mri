"""Slice-level vs patient-disjoint partitioning.

The point of this module is the paper's central methodological claim: on a dataset
where one patient contributes many near-duplicate axial slices, a random slice-level
split leaks the same patient into train and test, and the reported accuracy is an
artefact of that leakage rather than a measure of generalisation.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold, GroupKFold


def slice_level_folds(y, n_splits=5, seed=0):
    """Random stratified split over slices — ignores patient identity (leaky)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def patient_level_folds(y, pid, n_splits=5):
    """Patient-disjoint split — no patient appears in both train and test."""
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(np.zeros(len(y)), y, groups=pid))


def leakage_report(folds, pid):
    """Fraction of test slices whose patient also appears in the training set."""
    out = []
    for tr, te in folds:
        train_pids = set(pid[tr])
        leaked = np.mean([p in train_pids for p in pid[te]])
        out.append(leaked)
    return np.array(out)


def describe(y, pid):
    import collections
    n_pat = len(set(pid))
    per = collections.Counter(pid)
    cls = collections.Counter(y.tolist())
    return dict(n_slices=len(y), n_patients=n_pat,
                slices_per_patient_mean=float(np.mean(list(per.values()))),
                slices_per_patient_max=int(max(per.values())),
                class_counts={int(k): int(v) for k, v in sorted(cls.items())})
