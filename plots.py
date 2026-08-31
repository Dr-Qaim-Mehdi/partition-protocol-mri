"""Manuscript figures. All values come from the saved experiment outputs."""
import os, sys, json, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics, analyze, lit_tables

RES, FIG = "/root/bt/results", "/root/bt/figs"
A, B = "#2b6cb0", "#c05621"          # CVD-validated categorical pair
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#d8d8d8"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.5,
                     "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.7,
                     "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})

def _tidy(ax, ygrid=True):
    ax.spines[["top", "right"]].set_visible(False)
    if ygrid:
        ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, lw=0.6)

def fig_classification(out="fig3_classification"):
    r = analyze.load(); cs = analyze.cls_summary(r)
    keys  = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "kappa"]
    names = ["Accuracy", "Balanced\naccuracy", "Macro-F1", "Macro AUC", "Cohen's κ"]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    x = np.arange(len(keys)); w = 0.36
    for off, scheme, col, lab in [(-w/2-0.012,"patient_level",A,"Patient-disjoint"),
                                  (+w/2+0.012,"slice_level",  B,"Random slice-level")]:
        v = np.array([cs[scheme][k] for k in keys])                 # metrics × folds
        m = v.mean(1)
        lo = np.array([metrics.bootstrap_ci(row)[1] for row in v])
        hi = np.array([metrics.bootstrap_ci(row)[2] for row in v])
        ax.bar(x+off, m, w, color=col, edgecolor="white", linewidth=1.2, label=lab, zorder=2)
        ax.errorbar(x+off, m, yerr=[m-lo, hi-m], fmt="none", ecolor=INK, elinewidth=0.9,
                    capsize=2.5, capthick=0.9, zorder=4)
        jit = (np.arange(v.shape[1]) - (v.shape[1]-1)/2) * 0.022     # spread folds
        for i in range(len(keys)):                                   # fold-level points
            ax.scatter(x[i]+off+jit, v[i], s=5, color="white",
                       edgecolor=INK, linewidth=0.4, zorder=5)
        for i in range(len(keys)):                                   # labels clear of everything
            top = max(hi[i], v[i].max())
            ax.text(x[i]+off, top+0.028, f"{m[i]:.2f}", ha="center", va="bottom",
                    fontsize=7.2, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score"); _tidy(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), handlelength=1.2)
    fig.tight_layout()
    for e in ("png","pdf"): fig.savefig(f"{FIG}/{out}.{e}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def fig_segmentation(out="fig4_segmentation"):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for ax, met, lab in [(axes[0],"dice","Dice"), (axes[1],"hd95","HD95 (pixels)")]:
        a = analyze.seg_slicewise("patient_level", met); b = analyze.seg_slicewise("slice_level", met)
        a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
        parts = ax.violinplot([a, b], positions=[1,2], widths=0.7, showextrema=False)
        for pc, col in zip(parts["bodies"], [A, B]):
            pc.set_facecolor(col); pc.set_alpha(0.30); pc.set_edgecolor(col); pc.set_linewidth(0.9)
        bp = ax.boxplot([a, b], positions=[1,2], widths=0.16, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.4),
                        whiskerprops=dict(color=INK, lw=0.8), capprops=dict(color=INK, lw=0.8))
        for patch, col in zip(bp["boxes"], [A, B]):
            patch.set_facecolor(col); patch.set_edgecolor(col); patch.set_linewidth(0.8)
        for pos, v in [(1,a),(2,b)]:
            ax.text(pos, ax.get_ylim()[1], f"n={v.size}", ha="center", va="bottom", fontsize=7, color=MUTED)
        ax.set_xticks([1,2]); ax.set_xticklabels(["Patient-\ndisjoint","Random\nslice-level"])
        ax.set_ylabel(lab); _tidy(ax)
    fig.legend(handles=[Patch(facecolor=A, label="Patient-disjoint"),
                        Patch(facecolor=B, label="Random slice-level")],
               frameon=False, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    for e in ("png","pdf"): fig.savefig(f"{FIG}/{out}.{e}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def fig_qualitative(out="fig5_qualitative", n=5):
    """Same slices in both rows. Selecting different slices per arm would compare
    different images and could imply the opposite of the aggregate result."""
    def sampled(arm):
        d = {}
        for f in sorted(glob.glob(f"{RES}/seg_{arm}_fold*.npz")):
            z = np.load(f, allow_pickle=True)
            ti = np.asarray(z["test_idx"], int)[:len(z["pred_sample"])]
            for k, gi in enumerate(ti): d[int(gi)] = (f, k)
        return d
    sa, sb = sampled("patient_level"), sampled("slice_level")
    common = sorted(set(sa) & set(sb))
    # rank by patient-disjoint Dice and take an even spread, so the panel is
    # representative rather than a selection of best or worst cases
    def get(store, gi):
        f, k = store[gi]; z = np.load(f, allow_pickle=True)
        return z["img_sample"][k, 0], z["gt_sample"][k, 0], z["pred_sample"][k, 0]
    scored = sorted(common, key=lambda gi: metrics.dice(get(sa, gi)[2], get(sa, gi)[1]))
    pick = [scored[int(round(q*(len(scored)-1)))] for q in np.linspace(0.1, 0.9, n)]

    fig, axes = plt.subplots(2, n, figsize=(1.45*n, 3.25))
    for j, gi in enumerate(pick):
        img, gt, pa = get(sa, gi)
        _,   _,  pb = get(sb, gi)
        for row, pred, col, lab in [(0, pa, A, "Patient-disjoint"), (1, pb, B, "Random slice-level")]:
            ax = axes[row, j]; ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.contour(gt, levels=[0.5], colors=["#f2f2f2"], linewidths=1.0, linestyles="--")
            ax.contour(pred, levels=[0.5], colors=[col], linewidths=1.2)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0: ax.set_ylabel(lab, fontsize=7.5)
            ax.text(0.03, 0.03, f"Dice {metrics.dice(pred, gt):.2f}", transform=ax.transAxes,
                    fontsize=6.8, color="white", va="bottom",
                    bbox=dict(fc="#00000099", ec="none", pad=1.1))
    fig.suptitle("Identical slices in both rows · dashed = ground truth, solid = prediction",
                 fontsize=7.8, y=1.02, color=INK)
    fig.tight_layout()
    for e in ("png","pdf"): fig.savefig(f"{FIG}/{out}.{e}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_reporting(out="fig6_reporting"):
    counts, total = lit_tables.survey_counts()
    order = ["Not stated", "Patient-disjoint", "Both reported"]
    vals = [counts.get(k, 0) for k in order]
    cols = ["#8a8a8a", A, "#4a7c59"]
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    y = np.arange(len(order))
    ax.barh(y, vals, height=0.55, color=cols, edgecolor="white", linewidth=1.2, zorder=2)
    for i, v in enumerate(vals):
        ax.text(v+0.12, y[i], f"{v} of {total}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(order); ax.invert_yaxis()
    ax.set_xlabel("Number of studies"); ax.set_xlim(0, total*0.85)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.set_axisbelow(True); ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    for e in ("png","pdf"): fig.savefig(f"{FIG}/{out}.{e}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all","cls"): fig_classification(); print("fig3 ok")
    if which in ("all","seg"): fig_segmentation(); print("fig4 ok")
    if which in ("all","qual"): fig_qualitative(); print("fig5 ok")
    if which in ("all","rep"): fig_reporting(); print("fig6 ok")
