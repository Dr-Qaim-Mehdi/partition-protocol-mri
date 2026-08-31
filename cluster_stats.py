"""Subject-level (cluster) inference.

The manuscript's slice-level paired test treated 623 slices as independent when
they are repeated measures on 48 subjects. That is pseudo-replication, and it is
the very non-independence the paper is about. This module redoes the inference
with the subject as the unit of analysis.
"""
import os, sys, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics, analyze

RES = "/root/bt/results"
D = np.load("/root/bt/data/arrays_sim.npz", allow_pickle=True)
PID, Y = D["PID"], D["Y"]
SUBJ = np.array(sorted(set(PID.tolist())))


def per_subject(values_by_index):
    """Mean of a per-slice metric within each subject -> one value per subject."""
    out = np.full(len(SUBJ), np.nan)
    for i, s in enumerate(SUBJ):
        v = values_by_index[PID == s]
        v = v[np.isfinite(v)]
        if v.size: out[i] = v.mean()
    return out


def cluster_permutation(a_subj, b_subj, n_perm=20000, seed=0):
    """Paired permutation with the SUBJECT as the exchangeable unit (n=48)."""
    rng = np.random.default_rng(seed)
    ok = np.isfinite(a_subj) & np.isfinite(b_subj)
    d = (b_subj - a_subj)[ok]
    obs = d.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = (signs * d).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    return float(obs), float(p), int(d.size)


def cluster_bootstrap_ci(subj_vals, n_boot=5000, seed=0):
    """Resample SUBJECTS, not slices."""
    rng = np.random.default_rng(seed)
    v = subj_vals[np.isfinite(subj_vals)]
    boot = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main():
    out = {}
    # --- classification: per-slice correctness -> per-subject accuracy ---
    ca = analyze.cls_correct_by_index("patient_level")
    cb = analyze.cls_correct_by_index("slice_level")
    sa, sb = per_subject(ca), per_subject(cb)
    m_a = cluster_bootstrap_ci(sa); m_b = cluster_bootstrap_ci(sb, seed=1)
    diff, p, n = cluster_permutation(sa, sb)
    out["classification_accuracy"] = dict(
        arm_a=m_a, arm_b=m_b, delta=diff, p=p, n_clusters=n,
        slice_level_p_for_comparison=float(metrics.paired_permutation_test(
            cb[np.isfinite(ca) & np.isfinite(cb)], ca[np.isfinite(ca) & np.isfinite(cb)])[1]))
    # --- segmentation ---
    for met in ("dice", "iou", "hd95"):
        ai = analyze.seg_by_index("patient_level", met)
        bi = analyze.seg_by_index("slice_level", met)
        sa, sb = per_subject(ai), per_subject(bi)
        m_a = cluster_bootstrap_ci(sa); m_b = cluster_bootstrap_ci(sb, seed=1)
        diff, p, n = cluster_permutation(sa, sb)
        ok = np.isfinite(ai) & np.isfinite(bi)
        out[f"segmentation_{met}"] = dict(
            arm_a=m_a, arm_b=m_b, delta=diff, p=p, n_clusters=n,
            slice_level_p_for_comparison=float(metrics.paired_permutation_test(bi[ok], ai[ok])[1]))
    # --- baselines ---
    cnt = np.bincount(Y)
    out["baselines"] = dict(majority_class_rate=float(cnt.max()/cnt.sum()),
                            chance_rate=1.0/len(cnt), class_counts=cnt.tolist())
    json.dump(out, open(f"{RES}/cluster_stats.json", "w"), indent=2)
    return out


if __name__ == "__main__":
    o = main()
    print(f"{'metric':28s} {'ArmA':>18s} {'ArmB':>18s} {'delta':>8s} {'p(subj)':>9s} {'p(slice)':>9s}")
    for k, v in o.items():
        if k == "baselines": continue
        a, b = v["arm_a"], v["arm_b"]
        print(f"{k:28s} {a[0]:6.3f} ({a[1]:.3f}-{a[2]:.3f}) {b[0]:6.3f} ({b[1]:.3f}-{b[2]:.3f}) "
              f"{v['delta']:+8.3f} {v['p']:9.4f} {v['slice_level_p_for_comparison']:9.4f}")
    print("\nbaselines:", o["baselines"])
