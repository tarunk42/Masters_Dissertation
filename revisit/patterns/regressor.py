"""Label regressor: predicts (BacteriaA, BacteriaB) from a rendered window.

Two uses:
1. Learnability check: can attachment be predicted from the pattern on
   held-out designs, beyond what scale class and ink coverage explain?
2. Later, the condition-fidelity metric for conditional generators.

    python -m revisit.patterns.regressor --data cells.npz --out runs/regressor --seeds 0,1,2
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn

from .data import Patterns


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Regressor(nn.Module):
    """Small CNN with global average pooling (translation invariant, suits periodic inputs)."""

    def __init__(self, nf=32, n_out=2):
        super().__init__()
        layers, c = [], 1
        for k in range(5):  # 128 -> 4
            layers += [nn.Conv2d(c, nf * 2 ** min(k, 3), 3, 1, 1), nn.BatchNorm2d(nf * 2 ** min(k, 3)),
                       nn.ReLU(True), nn.MaxPool2d(2)]
            c = nf * 2 ** min(k, 3)
        self.features = nn.Sequential(*layers, nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(True))
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(c, n_out))

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def baseline(P, tr, te):
    """Linear regression on scale class (one-hot) + ink coverage, fit on train."""
    ink = P.render(P.index("all", need=()), phase=0).mean((1, 2, 3)).cpu().numpy()
    X = np.c_[np.eye(3)[P.cls.cpu().numpy()], ink]
    Y = P.labels(torch.arange(len(P), device=P.device)).cpu().numpy()
    out = {}
    for name, cols in [("class", slice(0, 3)), ("class+ink", slice(0, 4))]:
        w, *_ = np.linalg.lstsq(X[tr][:, cols], Y[tr], rcond=None)
        out[name] = r2(Y[te], X[te][:, cols] @ w).tolist()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--artifact", default="", help="if set, upload the output folder to W&B under this name")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = device()
    P = Patterns(a.data, dev)
    tr, te = P.index("train"), P.index("test")
    Y = P.labels(torch.arange(len(P), device=dev))
    mu, sd = Y[tr].mean(0), Y[tr].std(0)
    Z = (Y - mu) / sd
    res = {"device": dev, "n_train": len(tr), "n_test": len(te),
           "baselines_r2_test": baseline(P, tr.cpu().numpy(), te.cpu().numpy()), "runs": []}
    print("baselines (test R2 [A, B]):", res["baselines_r2_test"], flush=True)

    x_te = P.render(te, phase=0)
    for seed in map(int, a.seeds.split(",")):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        net = Regressor().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        steps = a.epochs * (len(tr) // a.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
        t0 = time.time()
        for ep in range(a.epochs):
            net.train()
            ep_loss = 0.0
            perm = tr[torch.randperm(len(tr), generator=g).to(dev)]
            for i in range(len(tr) // a.bs):
                idx = perm[i * a.bs:(i + 1) * a.bs]
                loss = F.mse_loss(net(P.render(idx, generator=g)), Z[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                ep_loss += loss.item()
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"seed {seed} epoch {ep + 1}/{a.epochs} train mse {ep_loss / (len(tr) // a.bs):.3f} "
                      f"({(time.time() - t0) / (ep + 1):.1f}s/epoch)", flush=True)
        net.eval()
        with torch.no_grad():
            pz = torch.cat([net(x_te[i:i + 256]) for i in range(0, len(te), 256)])
            # average over 8 random phases as well (the pattern is the same surface)
            pz8 = torch.stack([torch.cat([net(P.render(te[i:i + 256], generator=g))
                                          for i in range(0, len(te), 256)]) for _ in range(8)]).mean(0)
        y = Y[te].cpu().numpy()
        run = {"seed": seed, "minutes": (time.time() - t0) / 60}
        for name, pred in [("phase0", pz), ("phase_avg8", pz8)]:
            pr = (pred * sd + mu).cpu().numpy()
            run[name] = {"r2": r2(y, pr).tolist(),
                         "spearman": [float(spearmanr(y[:, k], pr[:, k])[0]) for k in range(2)],
                         "mae": np.abs(y - pr).mean(0).tolist()}
        res["runs"].append(run)
        torch.save({"state": net.state_dict(), "mu": mu.cpu(), "sd": sd.cpu()}, os.path.join(a.out, f"regressor_s{seed}.pt"))
        print(json.dumps(run), flush=True)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    if a.artifact:
        import wandb
        run = wandb.init(project="topochip-revisit", job_type="regressor", name=a.artifact, config=vars(a))
        run.summary.update({f"test_r2_{k}_s{r['seed']}": v for r in res["runs"]
                            for k, v in zip("AB", r["phase0"]["r2"])})
        art = wandb.Artifact(a.artifact, type="model")
        art.add_dir(a.out)
        run.log_artifact(art)
        run.finish()


if __name__ == "__main__":
    main()
