"""Load the Cheng et al. brain tumour MRI dataset (figshare 1512427, v8).

Each .mat file (MATLAB v7.3 / HDF5) contains a struct `cjdata` with:
  label  : 1=meningioma, 2=glioma, 3=pituitary
  PID    : patient identifier (string)  <- essential for patient-disjoint splits
  image  : 512x512 (occasionally 256x256) int16 T1-CE slice
  tumorBorder : polygon vertices
  tumorMask   : binary mask, same size as image
"""
import os, glob, zipfile, numpy as np, h5py

LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def extract_zips(zip_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for z in sorted(glob.glob(os.path.join(zip_dir, "*.zip"))):
        with zipfile.ZipFile(z) as f:
            f.extractall(out_dir)
    return sorted(glob.glob(os.path.join(out_dir, "*.mat")))


def _read_str(h5obj, ref):
    arr = np.array(ref).ravel()
    return "".join(chr(int(c)) for c in arr)


def load_one(path):
    with h5py.File(path, "r") as f:
        g = f["cjdata"]
        label = int(np.array(g["label"]).ravel()[0])
        pid = _read_str(f, g["PID"])
        image = np.array(g["image"]).astype(np.float32)
        mask = np.array(g["tumorMask"]).astype(np.uint8)
    # HDF5 stores MATLAB arrays transposed
    if image.shape != mask.shape:
        mask = mask.T
    return dict(path=path, label=label, pid=pid.strip(), image=image, mask=mask)


def normalise(img, out_size):
    """Percentile-clip then min-max to [0,1], resize with bilinear (nearest for masks)."""
    import cv2
    lo, hi = np.percentile(img, [1, 99])
    img = np.clip(img, lo, hi)
    rng = hi - lo
    img = (img - lo) / rng if rng > 0 else np.zeros_like(img)
    return cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def resize_mask(mask, out_size):
    import cv2
    return (cv2.resize(mask, (out_size, out_size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def build_arrays(mat_files, out_size=128, cache=None):
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["Y"], d["M"], d["PID"]
    X, Y, M, P = [], [], [], []
    for i, p in enumerate(mat_files):
        r = load_one(p)
        X.append(normalise(r["image"], out_size).astype(np.float32))
        M.append(resize_mask(r["mask"], out_size))
        Y.append(r["label"] - 1)
        P.append(r["pid"])
        if (i + 1) % 250 == 0:
            print(f"  loaded {i+1}/{len(mat_files)}", flush=True)
    X = np.stack(X)[:, None]           # N,1,H,W
    M = np.stack(M)[:, None]
    Y = np.asarray(Y, dtype=np.int64)
    P = np.asarray(P)
    if cache:
        np.savez_compressed(cache, X=X, Y=Y, M=M, PID=P)
    return X, Y, M, P
