"""Coverage baselines for the E3.1 claim, numpy only (no torch needed).

Coverage = ink fraction of the 640 px window at phase 0, exactly as in
regressor.baseline(). Fits on the train split, scores R2 on the held-out
designs, and compares each baseline with the CNN's test R2.

    python -m revisit.patterns.coverage_baseline --data cells.npz --out results.json
"""
import argparse
import json

import numpy as np

CNN_R2 = [0.876, 0.820]  # E3.1, fixed phase, mean of 3 seeds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--window", type=int, default=640)
    a = p.parse_args()
    d = np.load(a.data)
    cells = np.unpackbits(d["cells"], axis=-1)[..., :int(d["cell_max"])]
    per, cls = d["period"].astype(int), d["cls"].astype(int)
    ar = np.arange(a.window)
    ink = np.array([cells[i][np.ix_(ar % per[i], ar % per[i])].mean() for i in range(len(per))])
    Y = np.c_[d["A"], d["B"]]
    ok = np.isfinite(Y).all(1)
    test = d["test"].astype(bool)
    tr, te = ok & ~test, ok & test
    oh = np.eye(3)[cls]

    def design(k, per_class):
        cols = [oh] + [(oh if per_class else 1) * ink[:, None] ** j for j in range(1, k + 1)]
        return np.hstack(cols)

    def r2(y, q):
        return 1 - ((y - q) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)

    out = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "cnn_r2": CNN_R2, "baselines": {}}
    for name, k, pc in [("class + coverage (linear)", 1, False), ("class x coverage (linear)", 1, True),
                        ("class x coverage (quadratic)", 2, True), ("class x coverage (cubic)", 3, True)]:
        X = design(k, pc)
        w, *_ = np.linalg.lstsq(X[tr], Y[tr], rcond=None)
        v = r2(Y[te], X[te] @ w)
        gain = np.array(CNN_R2) - v
        out["baselines"][name] = {"r2": v.round(4).tolist(), "cnn_gain": gain.round(4).tolist(),
                                  "share_of_remainder": (gain / (1 - v)).round(3).tolist()}
        print(f"{name:30s} R2 {v.round(3)}  CNN gain {gain.round(3)}  share {(gain / (1 - v)).round(2)}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
