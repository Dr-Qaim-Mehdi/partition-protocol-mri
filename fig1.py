"""Figure 1 — study design.

Boxes are sized from the MEASURED extent of the rendered text rather than from
hand-chosen coordinates, so a label can never overflow its box.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, GREY, FILL, ACC, WHITE = "#111111", "#777777", "#f4f4f4", "#dcdcdc", "#ffffff"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"]})

fig, ax = plt.subplots(figsize=(7.2, 8.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_position([0, 0, 1, 1])
R = fig.canvas.get_renderer()
inv = ax.transData.inverted()


def _extent(t):
    """Text bbox in data coordinates."""
    bb = t.get_window_extent(renderer=R)
    (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return x0, y0, x1, y1


def node(cx, cy, title, body=None, fill=FILL, tfs=10, bfs=9, padx=3.0, pady=2.2):
    """Draw a titled box centred at (cx, cy), sized to its own text."""
    parts = []
    if body:
        # title sits above body; both centred on cx
        t = ax.text(cx, cy, title, ha="center", va="bottom", fontsize=tfs,
                    fontweight="bold", color=INK, zorder=3)
        b = ax.text(cx, cy, body, ha="center", va="top", fontsize=bfs,
                    color=INK, linespacing=1.65, zorder=3)
        fig.canvas.draw()
        tx0, ty0, tx1, ty1 = _extent(t)
        bx0, by0, bx1, by1 = _extent(b)
        gap = 1.1
        t.set_position((cx, cy + gap))          # nudge apart around the centre
        b.set_position((cx, cy - gap))
        fig.canvas.draw()
        parts = [t, b]
    else:
        t = ax.text(cx, cy, title, ha="center", va="center", fontsize=tfs,
                    fontweight="bold", color=INK, linespacing=1.65, zorder=3)
        fig.canvas.draw()
        parts = [t]

    xs0 = min(_extent(p)[0] for p in parts); ys0 = min(_extent(p)[1] for p in parts)
    xs1 = max(_extent(p)[2] for p in parts); ys1 = max(_extent(p)[3] for p in parts)
    x0, y0 = xs0 - padx, ys0 - pady
    w, h = (xs1 - xs0) + 2*padx, (ys1 - ys0) + 2*pady
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                boxstyle="round,pad=0,rounding_size=1.4",
                                fc=fill, ec=INK, lw=1.0, zorder=2))
    return dict(cx=cx, cy=(y0 + y0 + h)/2, x0=x0, y0=y0, x1=x0+w, y1=y0+h, texts=parts)


def arrow(a, b):
    """Arrow from box a to box b, anchored on the facing edges."""
    if b["y1"] < a["y0"]:                        # b below a
        sx, sy = a["cx"], a["y0"]
        ex, ey = b["cx"], b["y1"]
        if abs(a["cx"] - b["cx"]) > 12:          # diagonal: leave from the side-ish
            sx = a["cx"] + (14 if b["cx"] > a["cx"] else -14)
    else:
        sx, sy, ex, ey = a["cx"], a["y1"], b["cx"], b["y0"]
    ax.add_patch(FancyArrowPatch((sx, sy), (ex, ey), arrowstyle="-|>",
                                 mutation_scale=11, lw=1.0, color=GREY,
                                 shrinkA=2, shrinkB=2, zorder=1))


n_data = node(50, 93,
              "Cheng et al. brain tumour MRI dataset",
              "3064 T1-CE slices · 233 patients · 3 classes", fill=ACC)

n_prot = node(50, 76,
              "Common experimental protocol",
              "Identical preprocessing, architecture, augmentation,\n"
              "optimiser, schedule and fold count —\nonly the partitioning rule differs")

n_a = node(25, 53, "Arm A — patient-disjoint split",
           "GroupKFold on patient ID.\nNo patient contributes slices\nto both train and test.", fill=WHITE)
n_b = node(75, 53, "Arm B — random slice-level split",
           "StratifiedKFold on slices.\nSlices of one patient may fall\non both sides of the split.", fill=WHITE)

task = "accuracy · macro-F1 · AUC · κ\n\nTask 2 — delineation (U-Net)\nDice · IoU · HD95"
n_ta = node(25, 28, "Task 1 — tumour typing (CNN)", task)
n_tb = node(75, 28, "Task 1 — tumour typing (CNN)", task)

n_cmp = node(50, 7, "Paired comparison of Arm A and Arm B",
             "Bootstrap confidence intervals · paired permutation test\n"
             "→ optimism attributable to the partitioning rule alone", fill=ACC)

for a, b in [(n_data, n_prot), (n_prot, n_a), (n_prot, n_b),
             (n_a, n_ta), (n_b, n_tb), (n_ta, n_cmp), (n_tb, n_cmp)]:
    arrow(a, b)

# containment check: re-measure every text against the box drawn around it
fig.canvas.draw()
bad = []
for name, n in [("data", n_data), ("protocol", n_prot), ("armA", n_a), ("armB", n_b),
                ("taskA", n_ta), ("taskB", n_tb), ("compare", n_cmp)]:
    for t in n["texts"]:
        x0, y0, x1, y1 = _extent(t)
        if x0 < n["x0"] or x1 > n["x1"] or y0 < n["y0"] or y1 > n["y1"]:
            bad.append((name, round(n["x0"]-x0, 2), round(x1-n["x1"], 2),
                        round(n["y0"]-y0, 2), round(y1-n["y1"], 2)))
print("OVERFLOWS:", bad if bad else "none - every label is inside its box")

fig.savefig("/root/bt/figs/fig1_study_design.png", dpi=400, bbox_inches="tight", facecolor="white")
fig.savefig("/root/bt/figs/fig1_study_design.pdf", bbox_inches="tight", facecolor="white")
print("fig1 rebuilt with measured text extents")
