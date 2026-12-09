"""Dataset: the 2,100 TopoChip pattern images that have a BacteriaA label.

All three baseline models train and are evaluated on the same images at the
same resolution, so their scores can be compared directly.
"""
import io
import os
import zipfile

import numpy as np
import pandas as pd
import torch
from PIL import Image


def load(repo_root, size=64, cache_dir=None):
    """Return (images uint8 [N,1,size,size], labels float [N], feat_ids int [N])."""
    cache = os.path.join(cache_dir, f"topochip_{size}.pt") if cache_dir else None
    if cache and os.path.exists(cache):
        d = torch.load(cache)
        return d["x"], d["y"], d["ids"]

    labels = pd.read_csv(os.path.join(repo_root, "BacteriaA.csv"))
    assert labels.FeatID.is_unique
    labels = labels.set_index("FeatID")["Average"]

    xs, ys, ids = [], [], []
    with zipfile.ZipFile(os.path.join(repo_root, "ProcessedImages.zip")) as z:
        for name in sorted(z.namelist()):
            if not (name.startswith("ProcessedImages/") and name.endswith(".png")):
                continue
            feat_id = int(os.path.basename(name)[:-4])
            if feat_id not in labels.index:
                continue
            img = Image.open(io.BytesIO(z.read(name))).convert("L")
            img = img.resize((size, size), Image.BICUBIC)
            xs.append(np.asarray(img, dtype=np.uint8))
            ys.append(float(labels[feat_id]))
            ids.append(feat_id)

    x = torch.from_numpy(np.stack(xs))[:, None]
    y = torch.tensor(ys, dtype=torch.float32)
    ids = torch.tensor(ids)
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        torch.save({"x": x, "y": y, "ids": ids}, cache)
    return x, y, ids


def to_model_range(x_u8):
    """uint8 [0,255] -> float [-1,1]."""
    return x_u8.float().div(127.5).sub(1.0)


class LabelScaler:
    """Standardises the attachment ratio (0.72-9.61) so it isn't drowned out by the noise vector."""

    def __init__(self, y):
        self.mean = float(y.mean())
        self.std = float(y.std())

    def __call__(self, y):
        return (y - self.mean) / self.std

    def inverse(self, y):
        return y * self.std + self.mean
