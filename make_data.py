"""Regenerate the synthetic dataset deterministically."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phantom
os.makedirs("data", exist_ok=True)
X, Y, M, P = phantom.build(n_subjects=48, size=96, seed=7)
np.savez_compressed("data/arrays_sim.npz", X=X, Y=Y, M=M, PID=P)
print(f"{len(X)} slices, {len(set(P.tolist()))} subjects, classes {np.bincount(Y).tolist()}")
