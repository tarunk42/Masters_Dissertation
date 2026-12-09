"""Evaluation for E4 generators: FID/KID, diversity, coverage and condition fidelity.

Image convention: model space is [-1, 1] with +1 = feature, matching
revisit.patterns.data (render() gives 1 = feature) mapped by x*2-1.
"""
import glob
import os

import numpy as np
import torch

from ..baseline.metrics import Evaluator
from ..patterns.regressor import Regressor


@torch.no_grad()
def refresh_bn(model, sample_batch, n_batches=20):
    """Recompute BatchNorm running stats for (EMA) weights from fresh samples."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    if not bns:
        return
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average
    model.train()
    for _ in range(n_batches):
        sample_batch(model)
    model.eval()
    for m, mo in zip(bns, saved):
        m.momentum = mo


class Fidelity:
    """Mean of the E3 label regressors (3 seeds). Predicts (A, B) in label units."""

    def __init__(self, ckpt_dir, device):
        self.nets, self.mu, self.sd = [], None, None
        for p in sorted(glob.glob(os.path.join(ckpt_dir, "regressor_s*.pt"))):
            ck = torch.load(p, map_location=device)
            net = Regressor().to(device).eval()
            net.load_state_dict(ck["state"])
            self.nets.append(net)
            self.mu, self.sd = ck["mu"].to(device), ck["sd"].to(device)
        assert self.nets, f"no regressor checkpoints in {ckpt_dir}"

    @torch.no_grad()
    def __call__(self, x):
        """x in [-1,1], +1 = feature."""
        x01 = (x + 1) / 2
        z = torch.stack([n(x01) for n in self.nets]).mean(0)
        return z * self.sd + self.mu


class Suite:
    def __init__(self, real_x, real_y, device, n_eval, fidelity_dir=None, label_mu=None, label_sd=None):
        """real_x: [-1,1] float [N,1,H,W] (fixed phase); real_y: standardised labels [N,2];
        label_mu/sd convert standardised labels back to label units for the fidelity check."""
        self.device, self.n = device, n_eval
        self.label_mu, self.label_sd = label_mu, label_sd
        u8 = ((real_x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()
        self.fidkid = Evaluator(u8, device, n_eval)
        self.real_y = real_y
        self.real_cov = ((real_x + 1) / 2).mean((1, 2, 3)).cpu()
        self.fid_net = Fidelity(fidelity_dir, device) if fidelity_dir else None

    @torch.no_grad()
    def __call__(self, sample_fn, conditional):
        """sample_fn(y) -> images in [-1,1]; y is drawn from the real label distribution."""
        idx = torch.randint(len(self.real_y), (self.n,))
        ys = self.real_y[idx].to(self.device)
        xs = torch.cat([sample_fn(ys[i:i + 250]) for i in range(0, self.n, 250)])
        it = iter(range(0, self.n, 250))
        m = self.fidkid(lambda k: xs[next(it):][:k], self.n)
        cov = ((xs + 1) / 2).mean((1, 2, 3)).cpu()
        m["coverage_mean"] = float(cov.mean())
        m["coverage_sd"] = float(cov.std())
        m["real_coverage_mean"] = float(self.real_cov.mean())
        m["real_coverage_sd"] = float(self.real_cov.std())
        m["diversity_pixel_sd"] = float(xs[:500].std(0).mean())  # 0 = all samples identical
        # binarisation: real windows are binary apart from edge pixels
        m["frac_grey"] = float(((xs > -0.8) & (xs < 0.8)).float().mean())
        if self.fid_net is not None:
            pred = torch.cat([self.fid_net(xs[i:i + 250]) for i in range(0, self.n, 250)])
            if conditional:
                ys = ys * self.label_sd + self.label_mu  # label units, same as the regressor
                err = (pred - ys).abs().mean(0)
                m["cond_mae_A"], m["cond_mae_B"] = float(err[0]), float(err[1])
                for k, name in enumerate("AB"):
                    yt, yp = ys[:, k], pred[:, k]
                    m[f"cond_r2_{name}"] = float(1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
            m["pred_A_mean"], m["pred_B_mean"] = float(pred[:, 0].mean()), float(pred[:, 1].mean())
            m["pred_A_sd"], m["pred_B_sd"] = float(pred[:, 0].std()), float(pred[:, 1].std())
        return m
