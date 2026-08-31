"""Three additional experiments requested by peer review.

A. Subject-level label-permutation control  (replicates Yagis et al.'s key result)
B. Subject-identifiability probe            (tests the posited nuisance channel directly)
C. Task-difficulty sensitivity analysis     (tests whether effect sizes are design artefacts)
"""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phantom, splits, models, metrics
from run_experiments import train_classifier

RES = "/root/bt/results"; torch.set_num_threads(2)
LOG = open(f"{RES}/extra_log.txt", "a")
def log(m): print(m, flush=True); LOG.write(m + "\n"); LOG.flush()

def save(tag, obj):
    p = f"{RES}/extra_{tag}.json"
    json.dump(obj, open(p, "w"), indent=2, default=float); log(f"  saved {p}")

# ---------------------------------------------------------------- A
def experiment_A(folds=5, epochs=25):
    """Assign each SUBJECT a random label (all its slices inherit it), so subject
    identity still predicts the label but the image content does not. A model that
    generalises should collapse to chance; one that memorises subjects should not."""
    d = np.load("/root/bt/data/arrays_sim.npz", allow_pickle=True)
    X, PID = d["X"], d["PID"]
    rng = np.random.default_rng(2024)
    subs = sorted(set(PID.tolist()))
    fake = {s: int(rng.integers(0, 3)) for s in subs}
    Yr = np.array([fake[s] for s in PID], dtype=np.int64)
    log(f"[A] random-label control: {len(subs)} subjects relabelled, class counts {np.bincount(Yr).tolist()}")
    out = {}
    for scheme, fl in (("patient_level", splits.patient_level_folds(Yr, PID, folds)),
                       ("slice_level",   splits.slice_level_folds(Yr, folds))):
        accs = []
        for fi, (tr, te) in enumerate(fl):
            t0 = time.time()
            r, *_ = train_classifier(X[tr], Yr[tr], X[te], Yr[te], epochs, 16, 1e-3, 3000+fi,
                                     lambda m: None)
            accs.append(r["accuracy"])
            log(f"[A] {scheme} fold {fi+1}/{folds} acc={r['accuracy']:.3f} ({(time.time()-t0)/60:.1f} min)")
        out[scheme] = accs
        save("A_randomlabel", out)
    out["majority_rate"] = float(np.bincount(Yr).max() / len(Yr))
    save("A_randomlabel", out); return out

# ---------------------------------------------------------------- B
def experiment_B(epochs=20):
    """Can a network recognise WHICH subject a slice came from? If yes, the nuisance
    channel the paper posits is demonstrated rather than assumed."""
    d = np.load("/root/bt/data/arrays_sim.npz", allow_pickle=True)
    X, PID = d["X"], d["PID"]
    subs = sorted(set(PID.tolist())); idx = {s: i for i, s in enumerate(subs)}
    Ys = np.array([idx[s] for s in PID], dtype=np.int64)
    rng = np.random.default_rng(11); perm = rng.permutation(len(X))
    cut = int(0.75 * len(X)); tr, te = perm[:cut], perm[cut:]
    log(f"[B] subject-identity probe: {len(subs)} classes, train {len(tr)} test {len(te)}")
    net = models.TumourCNN(n_cls=len(subs), width=32)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lf = torch.nn.CrossEntropyLoss()
    Xt, Yt = torch.from_numpy(X[tr]), torch.from_numpy(Ys[tr])
    for ep in range(epochs):
        net.train(); order = np.random.default_rng(ep).permutation(len(tr)); tot = 0; nb = 0
        for i in range(0, len(tr), 16):
            b = order[i:i+16]
            opt.zero_grad(); loss = lf(net(Xt[b]), Yt[b]); loss.backward(); opt.step()
            tot += float(loss.detach()); nb += 1
        sch.step(); log(f"[B]   ep{ep+1}/{epochs} loss={tot/nb:.3f}")
    net.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            preds.append(net(torch.from_numpy(X[te][i:i+64])).argmax(1).numpy())
    acc = float((np.concatenate(preds) == Ys[te]).mean())
    out = dict(subject_id_accuracy=acc, chance=1.0/len(subs), n_subjects=len(subs))
    log(f"[B] subject-identity accuracy {acc:.3f} (chance {1/len(subs):.3f})")
    save("B_identifiability", out); return out

# ---------------------------------------------------------------- C
def experiment_C(contrasts=(0.5, 1.0, 2.0, 4.0), folds=3, epochs=20):
    """Is the leakage effect a fixed property, or does it depend on how hard the
    legitimate task is? Vary lesion contrast and re-measure the gap."""
    out = {}
    for c in contrasts:
        X, Y, M, P = phantom.build(contrast=c)
        res = {}
        for scheme, fl in (("patient_level", splits.patient_level_folds(Y, P, folds)),
                           ("slice_level",   splits.slice_level_folds(Y, folds))):
            accs = []
            for fi, (tr, te) in enumerate(fl):
                r, *_ = train_classifier(X[tr], Y[tr], X[te], Y[te], epochs, 16, 1e-3, 4000+fi,
                                         lambda m: None)
                accs.append(r["accuracy"])
            res[scheme] = accs
            log(f"[C] contrast x{c} {scheme}: mean acc {np.mean(accs):.3f}")
        res["gap"] = float(np.mean(res["slice_level"]) - np.mean(res["patient_level"]))
        out[str(c)] = res
        save("C_sensitivity", out)
    return out

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "B"): experiment_B()
    if which in ("all", "A"): experiment_A()
    if which in ("all", "C"): experiment_C()
    log("EXTRA EXPERIMENTS COMPLETE")
