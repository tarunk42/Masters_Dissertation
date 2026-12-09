"""Extra evaluation checks for E4/E5 generators.

1. Coverage control: can the requested labels be hit just by drawing more or
   less feature area? A coverage-only predictor (quadratic in coverage, fit on
   real training windows) is applied to generated samples. "Beyond coverage" is
   the share of the coverage predictor's remaining error that the regressor
   removes: 1 - (1 - R2_regressor) / (1 - R2_coverage). The same quantity on
   real held-out designs is the reference.
2. Design-level diversity: pixel sd cannot tell "one design at many phases"
   from "many designs". Each image is described by its centred FFT magnitude
   (insensitive to the window's phase) and matched to the nearest training
   design. Design coverage = share of training designs that are the nearest
   match of at least one sample; the same count for real random-phase windows
   is the reference. Also the scale-class mix of the matches.
3. Held-out conditions: labels of the 312 test designs (never seen as
   conditions in training) are requested; condition fidelity and KID against
   the test windows are reported.
"""
import torch
import torch.nn.functional as F


def coverage(x):
    """x in [-1,1], +1 = feature -> feature fraction per image."""
    return ((x + 1) / 2).mean((1, 2, 3))


def fft_desc(x, k=16):
    """Phase-insensitive descriptor: log FFT magnitude, central (2k+1)^2 block, L2-normalised."""
    x = (x[:, 0] + 1) / 2
    x = x - x.mean((1, 2), keepdim=True)
    m = torch.fft.fftshift(torch.fft.fft2(x).abs(), dim=(1, 2))
    c = x.shape[-1] // 2
    m = torch.log1p(m[:, c - k:c + k + 1, c - k:c + k + 1]).flatten(1)
    return F.normalize(m, dim=1)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


class CoverageModel:
    """label ~ a + b*cov + c*cov^2, fit by least squares (label units)."""

    def __init__(self, cov, y):
        X = torch.stack([torch.ones_like(cov), cov, cov ** 2], 1).double()
        self.w = torch.linalg.lstsq(X, y.double()).solution

    def __call__(self, cov):
        X = torch.stack([torch.ones_like(cov), cov, cov ** 2], 1).double()
        return (X @ self.w).float()


def beyond(r2_reg, r2_cov):
    return 1 - (1 - r2_reg) / (1 - r2_cov).clamp_min(1e-6)


class DesignBank:
    def __init__(self, x_designs, cls, chunk=500):
        """x_designs: one window per training design (phase 0); cls: scale class per design."""
        self.f = torch.cat([fft_desc(x_designs[i:i + chunk]) for i in range(0, len(x_designs), chunk)])
        self.cls = cls

    @torch.no_grad()
    def match(self, x, chunk=500):
        idx, sim = [], []
        for i in range(0, len(x), chunk):
            s = fft_desc(x[i:i + chunk]) @ self.f.T
            v, j = s.max(1)
            idx.append(j)
            sim.append(v)
        return torch.cat(idx), torch.cat(sim)

    def stats(self, x):
        j, s = self.match(x)
        out = {"design_coverage": float(len(torch.unique(j)) / len(self.f)), "nn_sim_mean": float(s.mean())}
        for c, name in enumerate("SML"):
            out[f"nn_class_{name}"] = float((self.cls[j] == c).float().mean())
        return out, j
