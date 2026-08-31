"""Experiment driver: tumour typing and tumour delineation under two partitioning
schemes (random slice-level vs patient-disjoint), on the Cheng et al. dataset."""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models, metrics, splits

DEV = torch.device("cpu")
torch.set_num_threads(2)


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s)


def augment(x, m=None, rng=None):
    """Flips + 90° rotations + mild intensity jitter. Applied identically to mask."""
    if rng.random() < 0.5:
        x = torch.flip(x, [-1]); m = torch.flip(m, [-1]) if m is not None else None
    if rng.random() < 0.5:
        x = torch.flip(x, [-2]); m = torch.flip(m, [-2]) if m is not None else None
    k = int(rng.integers(0, 4))
    if k:
        x = torch.rot90(x, k, [-2, -1]); m = torch.rot90(m, k, [-2, -1]) if m is not None else None
    if rng.random() < 0.5:
        x = torch.clamp(x * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.05, 0.05)), 0, 1)
    return (x, m) if m is not None else (x, None)


def iterate(n, bs, rng, shuffle):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i+bs]


def train_classifier(Xtr, Ytr, Xte, Yte, epochs, bs, lr, seed, log):
    seed_all(seed); rng = np.random.default_rng(seed)
    net = models.TumourCNN(width=32).to(DEV)
    cnt = np.bincount(Ytr, minlength=3).astype(np.float32)
    w = torch.tensor((cnt.sum() / (3 * np.maximum(cnt, 1))), dtype=torch.float32)
    lf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    hist = []
    for ep in range(epochs):
        net.train(); tot = 0.0; nb = 0
        for b in iterate(len(Xtr), bs, rng, True):
            xb, _ = augment(Xtr_t[b], None, rng)
            opt.zero_grad(); loss = lf(net(xb), Ytr_t[b]); loss.backward(); opt.step()
            tot += float(loss.detach()); nb += 1
        sch.step()
        hist.append(tot / max(nb, 1))
        log(f"    ep{ep+1}/{epochs} loss={hist[-1]:.4f}")
    net.eval(); probs = []
    with torch.no_grad():
        for b in iterate(len(Xte), 64, rng, False):
            probs.append(torch.softmax(net(torch.from_numpy(Xte[b])), 1).numpy())
    prob = np.concatenate(probs); pred = prob.argmax(1)
    return metrics.classification_metrics(Yte, pred, prob), prob, pred, hist


def train_segmenter(Xtr, Mtr, Xte, Mte, epochs, bs, lr, seed, log):
    seed_all(seed); rng = np.random.default_rng(seed)
    net = models.UNet(base=16).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xtr_t, Mtr_t = torch.from_numpy(Xtr), torch.from_numpy(Mtr.astype(np.float32))
    hist = []
    for ep in range(epochs):
        net.train(); tot = 0.0; nb = 0
        for b in iterate(len(Xtr), bs, rng, True):
            xb, mb = augment(Xtr_t[b], Mtr_t[b], rng)
            opt.zero_grad(); loss = models.bce_dice(net(xb), mb); loss.backward(); opt.step()
            tot += float(loss.detach()); nb += 1
        sch.step(); hist.append(tot / max(nb, 1))
        log(f"    ep{ep+1}/{epochs} loss={hist[-1]:.4f}")
    net.eval(); preds = []
    with torch.no_grad():
        for b in iterate(len(Xte), 32, rng, False):
            preds.append((torch.sigmoid(net(torch.from_numpy(Xte[b]))).numpy() > 0.5).astype(np.uint8))
    P = np.concatenate(preds)
    ds = [metrics.dice(P[i, 0], Mte[i, 0]) for i in range(len(P))]
    js = [metrics.iou(P[i, 0], Mte[i, 0]) for i in range(len(P))]
    hs = [metrics.hd95(P[i, 0], Mte[i, 0]) for i in range(len(P))]
    return dict(dice=ds, iou=js, hd95=hs), P, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/root/bt/data/arrays_128.npz")
    ap.add_argument("--out", default="/root/bt/results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cls-epochs", type=int, default=25)
    ap.add_argument("--seg-epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--task", default="both", choices=["cls", "seg", "both"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "train_log.txt"), "a")
    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    d = np.load(a.cache, allow_pickle=True)
    X, Y, M, PID = d["X"], d["Y"], d["M"], d["PID"]
    log(f"data: {X.shape} labels={np.bincount(Y)} patients={len(set(PID.tolist()))}")
    json.dump(splits.describe(Y, PID), open(os.path.join(a.out, "dataset_summary.json"), "w"), indent=2)

    schemes = {"patient_level": splits.patient_level_folds(Y, PID, a.folds),
               "slice_level":   splits.slice_level_folds(Y, a.folds)}
    lk = {k: splits.leakage_report(v, PID).tolist() for k, v in schemes.items()}
    json.dump(lk, open(os.path.join(a.out, "leakage.json"), "w"), indent=2)
    log("leakage (fraction of test slices whose patient is in train): " + json.dumps({k: [round(x,3) for x in v] for k, v in lk.items()}))

    results = {}
    for scheme, folds in schemes.items():
        for task in (["cls", "seg"] if a.task == "both" else [a.task]):
            key = f"{task}_{scheme}"
            results[key] = []
            for fi, (tr, te) in enumerate(folds):
                t0 = time.time()
                log(f"[{key}] fold {fi+1}/{len(folds)}  train={len(tr)} test={len(te)}")
                if task == "cls":
                    r, prob, pred, hist = train_classifier(X[tr], Y[tr], X[te], Y[te],
                                                           a.cls_epochs, a.bs, 1e-3, 1000+fi, log)
                    np.savez_compressed(os.path.join(a.out, f"{key}_fold{fi}.npz"),
                                        prob=prob, pred=pred, ytrue=Y[te], test_idx=te, hist=hist)
                    r.pop("confusion_keep", None)
                else:
                    r, P, hist = train_segmenter(X[tr], M[tr], X[te], M[te],
                                                 a.seg_epochs, 8, 1e-3, 2000+fi, log)
                    np.savez_compressed(os.path.join(a.out, f"{key}_fold{fi}.npz"),
                                        dice=r["dice"], iou=r["iou"], hd95=r["hd95"],
                                        test_idx=te, hist=hist,
                                        pred_sample=P[:24], gt_sample=M[te][:24], img_sample=X[te][:24])
                    r = {k: (float(np.nanmean(v)) if isinstance(v, list) else v) for k, v in r.items()} | \
                        {"dice_all": r["dice"], "iou_all": r["iou"], "hd95_all": r["hd95"]}
                r["minutes"] = round((time.time() - t0) / 60, 2)
                results[key].append(r)
                json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=2)
                log(f"  -> done in {r['minutes']} min")
    log("ALL DONE")


if __name__ == "__main__":
    main()
