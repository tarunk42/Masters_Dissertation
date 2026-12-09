"""Build the unit-cell dataset from the raw TopoChip 4x4 pattern images.

    python -m revisit.patterns.build --raw "<.../FiguresStacked 4X4>" --labels <dir with BacteriaA/B.csv> --out cells.npz

Each raw image is a binary rendering of one design repeated on a square
lattice, inside a 1-px frame. The repeat period is measured (it is exactly
100, 200 or 280 px), and one period is stored as the design's unit cell at
native resolution, so physical scale is preserved. The raw images are not
redistributed; only this script is.
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

PERIODS = {100: 0, 200: 1, 280: 2}  # S, M, L
CELL_MAX = 280


def frame_width(a):
    k = 0
    while k < 10 and (a[k] < 128).mean() > 0.95 and (a[:, k] < 128).mean() > 0.95:
        k += 1
    return k


def period(b, axis):
    n = b.shape[axis]
    best = None
    for p in range(int(n / 4 * 0.6), int(n / 4 * 1.4) + 1):
        x, y = (b[:, :n - p], b[:, p:]) if axis == 1 else (b[:n - p], b[p:])
        m = (x != y).mean()
        if best is None or m < best[1]:
            best = (p, m)
    return best


def stratified_split(cls, a, b, frac, seed):
    """Hold out `frac` of designs, stratified by scale class and A/B tertiles."""
    rng = np.random.default_rng(seed)
    def tert(v):
        q = np.nanquantile(v, [1 / 3, 2 / 3])
        t = np.digitize(v, q)
        return np.where(np.isnan(v), 3, t)
    strata = cls * 100 + tert(a) * 10 + tert(b)
    test = np.zeros(len(cls), bool)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        k = int(round(len(idx) * frac))
        test[rng.choice(idx, k, replace=False)] = True
    return test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    files = sorted(f for f in os.listdir(a.raw) if f.endswith(".png"))
    n = len(files)
    cells = np.zeros((n, CELL_MAX, CELL_MAX), np.uint8)  # 1 = feature (black), 0 = background
    per = np.zeros(n, np.int16)
    ids = np.zeros(n, np.int32)
    for i, f in enumerate(files):
        img = np.array(Image.open(os.path.join(a.raw, f)).convert("L"))
        fw = frame_width(img)
        b = img[fw:img.shape[0] - fw, fw:img.shape[1] - fw] < 128
        (px, mx), (py, my) = period(b, 1), period(b, 0)
        assert px == py and px in PERIODS and mx == 0 and my == 0, (f, px, py, mx, my)
        cells[i, :px, :px] = b[:px, :px]
        per[i] = px
        ids[i] = int(f.split("_")[2])

    lab_a = pd.read_csv(os.path.join(a.labels, "BacteriaA.csv")).set_index("FeatID")["Average"]
    lab_b = pd.read_csv(os.path.join(a.labels, "BacteriaB.csv")).set_index("FeatID")["Average"]
    A = lab_a.reindex(ids).to_numpy(np.float32)
    B = lab_b.reindex(ids).to_numpy(np.float32)
    cls = np.array([PERIODS[int(x)] for x in per], np.int8)
    test = stratified_split(cls, A, B, a.test_frac, a.seed)

    np.savez_compressed(a.out, cells=np.packbits(cells, axis=-1), period=per, cls=cls, feat_id=ids,
                        A=A, B=B, test=test, cell_max=CELL_MAX)
    print(f"{n} designs | S/M/L {np.bincount(cls).tolist()} | A {np.isfinite(A).sum()} B {np.isfinite(B).sum()} "
          f"both {(np.isfinite(A) & np.isfinite(B)).sum()} | test {test.sum()} | -> {a.out} "
          f"({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
