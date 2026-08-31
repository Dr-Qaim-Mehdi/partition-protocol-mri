"""Synthetic brain-MRI-like phantoms with explicit SUBJECT structure.

Purpose: a controlled simulation in which the ground truth about leakage is known
by construction. Each synthetic "subject" has an idiosyncratic anatomy (skull
geometry, parenchymal texture seed, ventricle shape) that is SHARED across all of
that subject's slices. A model can therefore learn subject identity, and subject
identity is correlated with the class label - which is exactly the mechanism by
which a random slice-level split leaks information into the test set.

No patient data is used anywhere in this module.
"""
import numpy as np

CLASSES = ["meningioma-like", "glioma-like", "pituitary-like"]


def _ellipse(shape, cy, cx, ry, rx, ang=0.0):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    y, x = yy - cy, xx - cx
    ca, sa = np.cos(ang), np.sin(ang)
    yr, xr = y*ca + x*sa, -y*sa + x*ca
    return (yr/ry)**2 + (xr/rx)**2 <= 1.0


def _smooth(a, k=3):
    import cv2
    return cv2.GaussianBlur(a, (0, 0), k)


def make_subject(sid, label, n_slices, size=96, rng=None, contrast=1.0):
    """Return (images, masks) for one synthetic subject."""
    rng = rng or np.random.default_rng(sid)
    S = size
    # --- subject-specific anatomy, constant across this subject's slices ---
    head_ry, head_rx = rng.uniform(0.36, 0.44)*S, rng.uniform(0.34, 0.42)*S
    head_ang = rng.uniform(-0.25, 0.25)
    vent_ry, vent_rx = rng.uniform(0.05, 0.10)*S, rng.uniform(0.03, 0.07)*S
    texture_seed = int(rng.integers(0, 10**6))
    subj_bias = rng.uniform(-0.05, 0.05)          # scanner/intensity idiosyncrasy
    # tumour location depends on CLASS (the learnable clinical signal) ...
    base_cy, base_cx = [(0.36, 0.36), (0.42, 0.62), (0.60, 0.50)][label]
    # ... but is jittered per subject (the subject-specific nuisance signal)
    subj_cy = base_cy + rng.uniform(-0.05, 0.05)
    subj_cx = base_cx + rng.uniform(-0.05, 0.05)
    subj_r = rng.uniform(0.055, 0.105)

    shape_harm = [(int(h), float(rng.uniform(0.05, 0.16)), float(rng.uniform(0, 6.28)))
                  for h in rng.choice([3, 4, 5, 6, 7], size=3, replace=False)]
    trng = np.random.default_rng(texture_seed)
    parench = _smooth(trng.normal(0.0, 1.0, (S, S)).astype(np.float32), 2.5)
    parench = (parench - parench.min()) / (np.ptp(parench) + 1e-6)

    imgs, masks = [], []
    for k in range(n_slices):
        z = (k - (n_slices - 1) / 2) / max(n_slices, 2)      # slice position
        shrink = 1.0 - 0.28 * abs(z) * 2
        img = np.zeros((S, S), np.float32)
        head = _ellipse((S, S), S/2, S/2, head_ry*shrink, head_rx*shrink, head_ang)
        skull = head & ~_ellipse((S, S), S/2, S/2, head_ry*shrink-3, head_rx*shrink-3, head_ang)
        img[head] = 0.30 + 0.42*parench[head] + subj_bias
        img[skull] = 0.88
        vent = _ellipse((S, S), S/2+2, S/2, vent_ry*shrink, vent_rx*shrink)
        img[vent & head] = 0.12
        # tumour: irregular boundary, low tissue contrast, partial-volume edge
        m = np.zeros((S, S), np.uint8)
        if True:
            r = subj_r * S * (1.0 - 0.45*abs(z))
            if r > 2.5:
                cy = subj_cy*S + 3*z*S*0.05
                cx = subj_cx*S + 2*z*S*0.05
                # radial perturbation: sum of a few random harmonics -> non-elliptical outline
                yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
                th = np.arctan2(yy-cy, xx-cx)
                rad = np.sqrt((yy-cy)**2 + (xx-cx)**2)
                warp = np.ones_like(th)
                for h, amp, ph in shape_harm:
                    warp = warp + amp*np.cos(h*th + ph)
                tum = rad <= r*warp
                tum &= head
                if tum.sum() > 8:
                    # low contrast against parenchyma; class sets the pattern, not the visibility
                    c = contrast
                    if label == 0:
                        img[tum] += 0.16*c
                        inner = (rad <= 0.55*r*warp) & head
                        img[inner] -= 0.09*c
                    elif label == 1:
                        img[tum] += (0.05 + 0.16*parench[tum])*c
                    else:
                        img[tum] += 0.13*c
                    m = tum.astype(np.uint8)
        img = _smooth(img, 1.0)                                       # partial-volume averaging
        img = img + rng.normal(0, 0.045, (S, S)).astype(np.float32)  # acquisition noise
        imgs.append(np.clip(img, 0, 1).astype(np.float32))
        masks.append(m)
    return np.stack(imgs), np.stack(masks)


def build(n_subjects=48, size=96, seed=7, slices_range=(8, 18), contrast=1.0):
    rng = np.random.default_rng(seed)
    X, M, Y, P = [], [], [], []
    for s in range(n_subjects):
        label = int(s % 3)
        n = int(rng.integers(*slices_range))
        im, mk = make_subject(1000+s, label, n, size, np.random.default_rng(1000+s), contrast)
        X.append(im); M.append(mk)
        Y += [label]*n; P += [f"S{s:03d}"]*n
    X = np.concatenate(X)[:, None]
    M = np.concatenate(M)[:, None]
    return X.astype(np.float32), np.asarray(Y, np.int64), M.astype(np.uint8), np.asarray(P)
