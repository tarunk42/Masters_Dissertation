"""Render fixed-physical-size, periodically tiled windows from unit cells.

Every design is shown through the same window (default 640 native px, about
64 um at about 10 px/um) and downsampled by the same factor to `out` px, so
feature size in the output is proportional to physical size. The window's
origin inside the unit cell is the phase; a periodic surface has no preferred
origin, so a random phase is a physically exact augmentation.
"""
import numpy as np
import torch
import torch.nn.functional as F

CLASS_NAMES = ["S", "M", "L"]


class Patterns:
    def __init__(self, npz_path, device="cpu"):
        d = np.load(npz_path)
        cm = int(d["cell_max"])
        self.cells = torch.from_numpy(np.unpackbits(d["cells"], axis=-1)[..., :cm]).to(device)
        self.period = torch.from_numpy(d["period"].astype(np.int64)).to(device)
        self.cls = torch.from_numpy(d["cls"].astype(np.int64)).to(device)
        self.feat_id = d["feat_id"]
        self.A = torch.from_numpy(d["A"]).to(device)
        self.B = torch.from_numpy(d["B"]).to(device)
        self.test = torch.from_numpy(d["test"]).to(device)
        self.device = device

    def __len__(self):
        return len(self.period)

    def index(self, split="train", need=("A", "B")):
        """Indices of designs in a split ('train', 'test', 'all') that have the needed labels."""
        m = torch.ones(len(self), dtype=torch.bool, device=self.device)
        if split == "train":
            m &= ~self.test
        elif split == "test":
            m &= self.test
        for k in need:
            m &= torch.isfinite(getattr(self, k))
        return torch.nonzero(m).squeeze(1)

    def render(self, idx, out=128, window=640, phase=None, generator=None):
        """Float images in [0,1] (1 = feature), shape [len(idx),1,out,out].

        phase: None = random per item; 0 = fixed origin (evaluation).
        """
        idx = torch.as_tensor(idx, device=self.device)
        p = self.period[idx]
        n = len(idx)
        if phase is None:
            r = torch.rand(n, 2, generator=generator, device="cpu").to(self.device)
            off = (r * p[:, None]).long()
        else:
            off = torch.zeros(n, 2, dtype=torch.long, device=self.device)
        ar = torch.arange(window, device=self.device)
        ys = (ar[None, :] + off[:, :1]) % p[:, None]          # [n, window]
        xs = (ar[None, :] + off[:, 1:]) % p[:, None]
        cells = self.cells[idx]                               # [n, 280, 280]
        rows = torch.gather(cells, 1, ys[:, :, None].expand(-1, -1, cells.shape[2]))
        win = torch.gather(rows, 2, xs[:, None, :].expand(-1, window, -1))
        assert window % out == 0, "window must be a whole multiple of out (exact box filter)"
        return F.avg_pool2d(win[:, None].float(), window // out)

    def labels(self, idx):
        return torch.stack([self.A[idx], self.B[idx]], 1)
