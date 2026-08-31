"""Turn results.json + fold .npz files into the numbers, tables and figures used
in the manuscript. Nothing here is hand-entered: every reported value is computed
from the saved experiment outputs."""
import os, json, glob, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics

RES = "/root/bt/results"; FIG = "/root/bt/figs"
A_COL = "#2b6cb0"   # Arm A - patient-disjoint   (CVD-validated pair)
B_COL = "#c05621"   # Arm B - random slice-level
ARM = {"patient_level": ("Patient-disjoint", A_COL), "slice_level": ("Random slice-level", B_COL)}


def load():
    return json.load(open(os.path.join(RES, "results.json")))


def cls_summary(r):
    """Per-arm mean +/- SD across folds, plus paired permutation test on fold means."""
    out = {}
    for scheme in ("patient_level", "slice_level"):
        k = f"cls_{scheme}"
        if k not in r: continue
        out[scheme] = {m: np.array([f[m] for f in r[k]])
                       for m in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "kappa")}
    return out


def seg_by_index(scheme, metric="dice"):
    """Return an array indexed by GLOBAL slice id. Every slice is a test slice in
    exactly one fold under either scheme, so this makes the two arms alignable
    slice-by-slice and the comparison genuinely paired."""
    n = len(np.load("/root/bt/data/arrays_sim.npz", allow_pickle=True)["Y"])
    out = np.full(n, np.nan)
    for f in sorted(glob.glob(os.path.join(RES, f"seg_{scheme}_fold*.npz"))):
        d = np.load(f, allow_pickle=True)
        out[np.asarray(d["test_idx"], int)] = np.asarray(d[metric], float)
    return out


def seg_slicewise(scheme, metric="dice"):
    v = seg_by_index(scheme, metric)
    return v[np.isfinite(v)]


def cls_correct_by_index(scheme):
    """Per-slice correctness (0/1) indexed by global slice id."""
    n = len(np.load("/root/bt/data/arrays_sim.npz", allow_pickle=True)["Y"])
    out = np.full(n, np.nan)
    for f in sorted(glob.glob(os.path.join(RES, f"cls_{scheme}_fold*.npz"))):
        d = np.load(f, allow_pickle=True)
        out[np.asarray(d["test_idx"], int)] = (np.asarray(d["pred"]) == np.asarray(d["ytrue"])).astype(float)
    return out


def fmt(m, lo, hi, dp=3):
    return f"{m:.{dp}f} ({lo:.{dp}f}–{hi:.{dp}f})"


def build_tables():
    r = load(); T = {}
    # --- classification ---
    cs = cls_summary(r)
    rows = []
    if "patient_level" in cs and "slice_level" in cs:
        for m, label in [("accuracy","Accuracy"),("balanced_accuracy","Balanced accuracy"),
                         ("macro_f1","Macro-F1"),("macro_auc","Macro AUC"),("kappa","Cohen's κ")]:
            a, b = cs["patient_level"][m], cs["slice_level"][m]
            am, alo, ahi = metrics.bootstrap_ci(a); bm, blo, bhi = metrics.bootstrap_ci(b)
            diff, p = metrics.paired_permutation_test(b, a)   # slice-level minus patient-level
            rows.append([label, fmt(am,alo,ahi), fmt(bm,blo,bhi), f"{diff:+.3f}",
                         f"{p:.4f}" if p >= 1e-4 else "<0.0001"])
    ca, cb = cls_correct_by_index("patient_level"), cls_correct_by_index("slice_level")
    ok = np.isfinite(ca) & np.isfinite(cb)
    if ok.sum():
        d, p = metrics.paired_permutation_test(cb[ok], ca[ok])
        am, alo, ahi = metrics.bootstrap_ci(ca[ok]); bm, blo, bhi = metrics.bootstrap_ci(cb[ok])
        rows.append(["Accuracy (per-slice paired, n=%d)" % int(ok.sum()),
                     fmt(am, alo, ahi), fmt(bm, blo, bhi), f"{d:+.3f}",
                     f"{p:.4f}" if p >= 1e-4 else "<0.0001"])
    T["classification"] = rows
    T["n_paired"] = int(ok.sum())
    # --- segmentation ---
    rows = []
    for m, label, dp in [("dice","Dice",3),("iou","IoU",3),("hd95","HD95 (px)",2)]:
        ai, bi = seg_by_index("patient_level", m), seg_by_index("slice_level", m)
        ok = np.isfinite(ai) & np.isfinite(bi)
        a, b = ai[ok], bi[ok]                       # same slices, both arms
        if a.size == 0: continue
        am, alo, ahi = metrics.bootstrap_ci(a); bm, blo, bhi = metrics.bootstrap_ci(b)
        diff, p = metrics.paired_permutation_test(b, a)
        rows.append([label, fmt(am,alo,ahi,dp), fmt(bm,blo,bhi,dp), f"{diff:+.{dp}f}",
                     f"{p:.4f}" if p >= 1e-4 else "<0.0001"])
    T["segmentation"] = rows
    # --- leakage ---
    lk = json.load(open(os.path.join(RES, "leakage.json")))
    T["leakage"] = {k: (float(np.mean(v)), float(np.min(v)), float(np.max(v))) for k, v in lk.items()}
    T["dataset"] = json.load(open(os.path.join(RES, "dataset_summary.json")))
    json.dump(T, open(os.path.join(RES, "tables.json"), "w"), indent=2, default=float)
    return T


if __name__ == "__main__":
    T = build_tables()
    print(json.dumps(T, indent=2, default=float)[:2500])
