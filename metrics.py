import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             roc_auc_score, confusion_matrix, cohen_kappa_score)


def classification_metrics(y_true, y_pred, y_prob):
    out = dict(
        accuracy=accuracy_score(y_true, y_pred),
        balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
        macro_f1=f1_score(y_true, y_pred, average="macro"),
        weighted_f1=f1_score(y_true, y_pred, average="weighted"),
        kappa=cohen_kappa_score(y_true, y_pred),
    )
    try:
        out["macro_auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except ValueError:
        out["macro_auc"] = float("nan")
    out["confusion"] = confusion_matrix(y_true, y_pred).tolist()
    return out


def dice(pred, gt, eps=1e-7):
    pred, gt = pred.astype(bool), gt.astype(bool)
    s = pred.sum() + gt.sum()
    if s == 0:
        return 1.0
    return 2.0 * np.logical_and(pred, gt).sum() / (s + eps)


def iou(pred, gt, eps=1e-7):
    pred, gt = pred.astype(bool), gt.astype(bool)
    u = np.logical_or(pred, gt).sum()
    if u == 0:
        return 1.0
    return np.logical_and(pred, gt).sum() / (u + eps)


def _surface(m):
    m = m.astype(bool)
    if m.sum() == 0:
        return None
    return m & ~binary_erosion(m)


def hd95(pred, gt, spacing=1.0):
    """95th-percentile symmetric surface distance, in pixels (× spacing)."""
    sp, sg = _surface(pred), _surface(gt)
    if sp is None or sg is None:
        return float("nan")
    dt_g = distance_transform_edt(~sg) * spacing
    dt_p = distance_transform_edt(~sp) * spacing
    d1, d2 = dt_g[sp], dt_p[sg]
    if d1.size == 0 or d2.size == 0:
        return float("nan")
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean of a metric."""
    rng = np.random.default_rng(seed)
    v = np.asarray([x for x in values if np.isfinite(x)])
    if v.size == 0:
        return (float("nan"),) * 3
    boot = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(boot, 100*alpha/2)), float(np.percentile(boot, 100*(1-alpha/2)))


def paired_permutation_test(a, b, n_perm=10000, seed=0):
    """Two-sided paired permutation test on the mean difference (a - b)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    d = d[np.isfinite(d)]
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    return float(obs), float(p)
