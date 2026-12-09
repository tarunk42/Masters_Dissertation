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
from .checks import CoverageModel, DesignBank, beyond, coverage, r2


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
    """All metrics for one set of generator weights.

    train_x/test_x: real windows in [-1,1] (phase 0), one per design; train_y/test_y:
    standardised labels; label_mu/sd convert them to label units; train_cls: scale class
    per training design; rand_x: real windows of random training designs at random
    phases, rand_design: which training design (row of train_x) each rand_x came from.
    """

    def __init__(self, train_x, train_y, test_x, test_y, train_cls, rand_x, rand_design, device, n_eval,
                 fidelity_dir=None, label_mu=None, label_sd=None, n_heldout=2000):
        self.device, self.n, self.n_ho = device, n_eval, n_heldout
        self.mu, self.sd = label_mu, label_sd
        u8 = lambda x: ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()
        self.fidkid = Evaluator(u8(train_x), device, n_eval)
        self.fidkid_test = Evaluator(u8(test_x), device, n_heldout)
        self.train_y, self.test_y = train_y, test_y
        self.real_cov = coverage(train_x).cpu()
        self.fid_net = Fidelity(fidelity_dir, device) if fidelity_dir else None
        self.bank = DesignBank(train_x, train_cls)
        self.cov_model = CoverageModel(coverage(train_x), self._units(train_y))
        # coverage the real data associates with given labels: cov ~ 1 + A + B
        X = torch.cat([torch.ones(len(train_y), 1, device=train_y.device), self._units(train_y)], 1).double()
        self.cov_w = torch.linalg.lstsq(X, coverage(train_x).double()[:, None]).solution
        # reference values on real data
        ref = {"real_coverage_mean": float(self.real_cov.mean()), "real_coverage_sd": float(self.real_cov.std()),
               "real_diversity_pixel_sd": float(rand_x[:500].std(0).mean())}
        st, j = self.bank.stats(rand_x)
        ref.update({f"real_{k}": v for k, v in st.items()})
        ref["real_nn_correct_design"] = float((j == rand_design.to(j.device)).float().mean())
        if self.fid_net is not None:
            yt = self._units(test_y)
            r_reg = r2(yt, self._predict(test_x))
            r_cov = r2(yt, self.cov_model(coverage(test_x)))
            b = beyond(r_reg, r_cov)
            for k, name in enumerate("AB"):
                ref[f"real_test_r2_{name}"] = float(r_reg[k])
                ref[f"real_test_cov_r2_{name}"] = float(r_cov[k])
                ref[f"real_test_beyond_cov_{name}"] = float(b[k])
        self.reference = ref

    def _units(self, y):
        return y * self.sd + self.mu

    @torch.no_grad()
    def _predict(self, x):
        return torch.cat([self.fid_net(x[i:i + 250]) for i in range(0, len(x), 250)])

    def _fidelity(self, xs, ys, prefix=""):
        """Condition fidelity in label units, plus the coverage-only comparison."""
        m = {}
        yt, pred = self._units(ys), self._predict(xs)
        pc = self.cov_model(coverage(xs))
        r_reg, r_cov = r2(yt, pred), r2(yt, pc)
        b = beyond(r_reg, r_cov)
        err = (pred - yt).abs().mean(0)
        drawn = coverage(xs)
        target = (torch.cat([torch.ones(len(yt), 1, device=yt.device), yt], 1).double() @ self.cov_w)[:, 0].float()
        m[prefix + "cov_vs_target_corr"] = float(torch.corrcoef(torch.stack([drawn, target]))[0, 1])
        m[prefix + "cov_vs_target_mae"] = float((drawn - target).abs().mean())
        for k, name in enumerate("AB"):
            m[f"{prefix}cond_mae_{name}"] = float(err[k])
            m[f"{prefix}cond_r2_{name}"] = float(r_reg[k])
            m[f"{prefix}cov_r2_{name}"] = float(r_cov[k])
            m[f"{prefix}beyond_cov_{name}"] = float(b[k])
        return m

    @torch.no_grad()
    def __call__(self, sample_fn, conditional):
        """sample_fn(y) -> images in [-1,1] for standardised labels y."""
        gen = lambda ys: torch.cat([sample_fn(ys[i:i + 250]) for i in range(0, len(ys), 250)])
        ys = self.train_y[torch.randint(len(self.train_y), (self.n,))].to(self.device)
        xs = gen(ys)
        it = iter(range(0, self.n, 250))
        m = self.fidkid(lambda k: xs[next(it):][:k], self.n)
        cov = coverage(xs).cpu()
        m["coverage_mean"], m["coverage_sd"] = float(cov.mean()), float(cov.std())
        m["diversity_pixel_sd"] = float(xs[:500].std(0).mean())
        m["frac_grey"] = float(((xs > -0.8) & (xs < 0.8)).float().mean())
        m.update(self.bank.stats(xs)[0])
        if self.fid_net is not None:
            pred = self._predict(xs)
            m["pred_A_mean"], m["pred_B_mean"] = float(pred[:, 0].mean()), float(pred[:, 1].mean())
            m["pred_A_sd"], m["pred_B_sd"] = float(pred[:, 0].std()), float(pred[:, 1].std())
            if conditional:
                m.update(self._fidelity(xs, ys))
                # held-out conditions: labels of test designs
                yh = self.test_y[torch.randint(len(self.test_y), (self.n_ho,))].to(self.device)
                xh = gen(yh)
                it = iter(range(0, self.n_ho, 250))
                kk = self.fidkid_test(lambda k: xh[next(it):][:k], self.n_ho)
                m["ho_kid"] = kk["kid"]
                m.update(self._fidelity(xh, yh, "ho_"))
        return m
