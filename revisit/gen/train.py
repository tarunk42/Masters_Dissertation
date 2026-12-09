"""E4/E5: generators (dcgan | cgan | vae | cwgan) on the 128x128 full-pattern dataset.

    python -m revisit.gen.train --model cgan --seed 0 --data cells.npz --regressor results/E3_regressor --out runs/cgan_s0

Same recipe as E2 (non-saturating GAN, Adam 2e-4 (0.5, 0.999), batch 64, 1:1
updates; cVAE Adam 1e-3), plus: both labels as the condition, random-phase
augmentation, EMA generator weights, a checkpoint at every evaluation, and
diversity / coverage / condition-fidelity metrics. Resumes from <out>/last.pt.
"""
import argparse
import csv
import json
import os
import platform
import time
import uuid

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as vutils

from ..patterns.data import Patterns
from .evaluate import Suite, refresh_bn
from .models import EMA, NZ, CVAE, Critic, Discriminator, Generator, init_weights


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["dcgan", "cgan", "vae", "cwgan"], required=True)
    p.add_argument("--n-critic", type=int, default=5, help="cwgan: critic updates per generator update")
    p.add_argument("--gp", type=float, default=10.0, help="cwgan: gradient-penalty weight")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", required=True)
    p.add_argument("--regressor", default=None, help="folder with regressor_s*.pt (condition fidelity)")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="default 2e-4 (GANs), 1e-3 (VAE)")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--n-eval", type=int, default=5000)
    p.add_argument("--limit", type=int, default=0, help="smoke tests only")
    p.add_argument("--out", required=True)
    p.add_argument("--wandb", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--project", default="topochip-revisit")
    p.add_argument("--group", default="E4-baseline128")
    p.add_argument("--bench", type=int, default=0, help="time N epochs + 1 eval, then stop")
    p.add_argument("--n-heldout", type=int, default=2000, help="samples at held-out (test) conditions")
    p.add_argument("--eval-only", default=None, help="gen_ep*.pt checkpoint: evaluate it once, write evals_reeval.csv, exit")
    return p.parse_args()


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def to_grid(x):
    """[-1,1], +1 = feature -> uint8 HWC grid with black features on white (for viewing)."""
    g = vutils.make_grid((1 - x) / 2, nrow=8, padding=2, pad_value=0.5)
    return (g.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)

    P = Patterns(a.data, dev)
    tr = P.index("train")                    # designs with both labels, train split (1,780)
    if a.limit:
        tr = tr[:a.limit]
    Y = P.labels(torch.arange(len(P), device=dev))
    mu, sd = Y[tr].mean(0), Y[tr].std(0)
    Z = (Y - mu) / sd                        # standardised condition
    N, steps = len(tr), len(tr) // a.bs
    cond = a.model != "dcgan"
    lr = a.lr or {"vae": 1e-3, "cwgan": 1e-4}.get(a.model, 2e-4)
    betas = (0.0, 0.9) if a.model == "cwgan" else (0.5, 0.999)  # WGAN-GP defaults (Gulrajani et al., 2017)

    def batch(idx, phase=None):
        return P.render(idx, phase=phase, generator=gen) * 2 - 1

    if a.model == "vae":
        net = CVAE().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        nets, opts, ema = {"vae": net}, {"vae": opt}, None
    else:
        G = Generator(cond).to(dev)
        D = (Critic(cond) if a.model == "cwgan" else Discriminator(cond)).to(dev)
        G.apply(init_weights)
        D.apply(init_weights)
        oG = torch.optim.Adam(G.parameters(), lr=lr, betas=betas)
        oD = torch.optim.Adam(D.parameters(), lr=lr, betas=betas)
        ema = EMA(G, a.ema)
        nets, opts = {"G": G, "D": D, "G_ema": ema.model}, {"G": oG, "D": oD}

    start, ckpt = 1, os.path.join(a.out, "last.pt")
    if os.path.exists(ckpt) and not a.bench:
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        for k in nets:
            nets[k].load_state_dict(ck["nets"][k])
        for k in opts:
            opts[k].load_state_dict(ck["opts"][k])
        torch.set_rng_state(ck["rng_cpu"].cpu())
        gen.set_state(ck["rng_gen"].cpu())
        if dev.type == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        start = ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']}", flush=True)

    cfg = dict(vars(a), lr=lr, n_train=N, steps_per_epoch=steps, nz=NZ, cond_mean=mu.tolist(), cond_sd=sd.tolist(),
               torch=torch.__version__,
               device=torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor())
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)

    run = None
    if a.wandb == "on" or (a.wandb == "auto" and os.environ.get("WANDB_API_KEY")):
        import wandb
        idf = os.path.join(a.out, "wandb_id.txt")
        rid = open(idf).read().strip() if os.path.exists(idf) else uuid.uuid4().hex[:8]
        open(idf, "w").write(rid)
        run = wandb.init(project=a.project, group=a.group, name=f"{a.model}-s{a.seed}", id=rid,
                         resume="allow", config=cfg, job_type="bench" if a.bench else "train")

    # Fixed grid inputs: Gaussian noise; for conditional models 8 rows spanning
    # the 5th-95th percentile of the shared A+B score (A and B correlate, r = 0.78).
    g_fixed = torch.Generator().manual_seed(1234)
    z_fixed = torch.randn(64, NZ, generator=g_fixed).to(dev)
    order = tr[torch.argsort(Z[tr].sum(1))]
    rows = order[(torch.linspace(0.05, 0.95, 8) * (N - 1)).long()]
    y_fixed = Z[rows].repeat_interleave(8, 0)

    def sample(y, z=None, use_ema=True):
        """Images in [-1,1] for standardised conditions y."""
        if a.model == "vae":
            net.eval()
            out = net.sample(y)
            net.train()
            return out
        g = ema.model if use_ema else G
        was = g.training
        g.eval()
        with torch.no_grad():
            out = g(torch.randn(len(y), NZ, device=dev) if z is None else z, y)
        g.train(was)
        return out

    suite = None

    def evaluate(ep):
        nonlocal suite
        if suite is None:
            t = time.time()
            te = P.index("test")
            render = lambda ids, ph: torch.cat([batch(ids[i:i + 256], phase=ph) for i in range(0, len(ids), 256)])
            g_ref = torch.Generator().manual_seed(999)
            rd = torch.randint(len(tr), (a.n_eval,), generator=g_ref).to(dev)
            rand_x = torch.cat([P.render(tr[rd[i:i + 256]], generator=g_ref) * 2 - 1 for i in range(0, len(rd), 256)])
            suite = Suite(render(tr, 0), Z[tr], render(te, 0), Z[te], P.cls[tr], rand_x, rd, dev, a.n_eval,
                          a.regressor, mu, sd, a.n_heldout)
            json.dump(suite.reference, open(os.path.join(a.out, "reference.json"), "w"), indent=1)
            print(f"[eval] reference ready ({time.time() - t:.0f}s): " + json.dumps({k: round(v, 3) for k, v in suite.reference.items()}), flush=True)
        if ema is not None:
            refresh_bn(ema.model, lambda m: m(torch.randn(a.bs, NZ, device=dev), Z[tr[torch.randint(N, (a.bs,))]]))
        out = {"epoch": ep}
        variants = [("ema", True), ("raw", False)] if ema is not None else [("vae", True)]
        for name, use_ema in variants:
            t = time.time()
            m = suite(lambda y, u=use_ema: sample(y, use_ema=u), cond)
            m["eval_sec"] = time.time() - t
            out.update({f"{name}/{k}": v for k, v in m.items()})
        append_csv(os.path.join(a.out, "evals_reeval.csv" if a.eval_only else "evals.csv"), out)
        grid = to_grid(sample(y_fixed, z_fixed))
        from PIL import Image
        Image.fromarray(grid).save(os.path.join(a.out, f"samples_ep{ep:04d}.png"))
        if run:
            import wandb
            run.log({**{f"eval/{k}": v for k, v in out.items() if k != "epoch"}, "samples": wandb.Image(grid)}, step=ep)
        key = "ema" if ema is not None else "vae"
        print(f"[eval] epoch {ep}: FID {out[f'{key}/fid']:.1f} KID {out[f'{key}/kid']:.4f} "
              f"div {out[f'{key}/diversity_pixel_sd']:.3f} "
              + (f"condMAE A {out.get(f'{key}/cond_mae_A', float('nan')):.2f} B {out.get(f'{key}/cond_mae_B', float('nan')):.2f}" if cond else ""),
              flush=True)
        return out

    def save(ep):
        state = {"epoch": ep, "nets": {k: v.state_dict() for k, v in nets.items()},
                 "opts": {k: v.state_dict() for k, v in opts.items()},
                 "rng_cpu": torch.get_rng_state(), "rng_gen": gen.get_state(), "cond_mean": mu.cpu(), "cond_sd": sd.cpu()}
        if dev.type == "cuda":
            state["rng_cuda"] = torch.cuda.get_rng_state()
        torch.save(state, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        keep = {k: v.state_dict() for k, v in nets.items() if k != "D"}
        torch.save({"epoch": ep, "nets": keep, "cond_mean": mu.cpu(), "cond_sd": sd.cpu()},
                   os.path.join(a.out, f"gen_ep{ep:04d}.pt"))

    if a.eval_only:
        ck = torch.load(a.eval_only, map_location=dev, weights_only=False)
        for k, v in ck["nets"].items():
            nets[k].load_state_dict(v)
        evaluate(ck["epoch"])
        return

    last = start + a.bench - 1 if a.bench else a.epochs
    secs = []
    for ep in range(start, last + 1):
        t0 = time.time()
        perm = tr[torch.randperm(N, generator=gen).to(dev)]
        sums = {}
        for i in range(steps):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            x, y = batch(idx), Z[idx]
            if a.model == "vae":
                logits, m_, lv = net(x, y)
                rec = F.binary_cross_entropy_with_logits(logits, (x + 1) / 2, reduction="sum") / len(x)
                kl = -0.5 * torch.sum(1 + lv - m_.pow(2) - lv.exp()) / len(x)
                loss = rec + kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                logs = {"loss": loss, "recon": rec, "kl": kl}
            elif a.model == "cwgan":
                # n_critic critic updates on fresh random batches, then one generator update
                # on the current batch's labels. An epoch keeps the cGAN's number of generator steps.
                for c in range(a.n_critic):
                    if c:
                        j = tr[torch.randint(N, (a.bs,), generator=gen).to(dev)]
                        x, y = batch(j), Z[j]
                    with torch.no_grad():
                        fake = G(torch.randn(len(x), NZ, device=dev), y)
                    eps = torch.rand(len(x), 1, 1, 1, device=dev)
                    xh = (eps * x + (1 - eps) * fake).requires_grad_(True)
                    ch = D(xh, y)
                    grad, = torch.autograd.grad(ch.sum(), xh, create_graph=True)
                    gp = ((grad.flatten(1).norm(dim=1) - 1) ** 2).mean()
                    c_real, c_fake = D(x, y).mean(), D(fake, y).mean()
                    loss_d = c_fake - c_real + a.gp * gp
                    oD.zero_grad(set_to_none=True)
                    loss_d.backward()
                    oD.step()
                loss_g = -D(G(torch.randn(len(x), NZ, device=dev), y), y).mean()
                oG.zero_grad(set_to_none=True)
                loss_g.backward()
                oG.step()
                ema.update(G)
                logs = {"loss_d": loss_d, "loss_g": loss_g, "w_dist": c_real - c_fake, "gp": gp}
            else:
                fake = G(torch.randn(len(x), NZ, device=dev), y)
                d_real, d_fake = D(x, y), D(fake.detach(), y)
                loss_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
                          + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
                oD.zero_grad(set_to_none=True)
                loss_d.backward()
                oD.step()
                d_gen = D(fake, y)
                loss_g = F.binary_cross_entropy_with_logits(d_gen, torch.ones_like(d_gen))
                oG.zero_grad(set_to_none=True)
                loss_g.backward()
                oG.step()
                ema.update(G)
                logs = {"loss_d": loss_d, "loss_g": loss_g,
                        "d_real": torch.sigmoid(d_real).mean(), "d_fake": torch.sigmoid(d_fake).mean()}
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v.detach()
        row = {k: float(v) / steps for k, v in sums.items()}
        if dev.type == "cuda":
            torch.cuda.synchronize()
        row["epoch_sec"] = time.time() - t0
        secs.append(row["epoch_sec"])
        append_csv(os.path.join(a.out, "train.csv"), {"epoch": ep, **row})
        if run:
            run.log({f"train/{k}": v for k, v in row.items()}, step=ep)
        if ep % 10 == 0 or ep == start:
            print(f"epoch {ep}: " + "  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
        if not a.bench and (ep % a.eval_every == 0 or ep == a.epochs):
            save(ep)
            evaluate(ep)

    if a.bench:
        t = time.time()
        evaluate(last)
        res = {"model": a.model, "sec_per_epoch": float(np.median(secs[1:] if len(secs) > 1 else secs)),
               "eval_sec_incl_setup": time.time() - t, "device": cfg["device"]}
        json.dump(res, open(os.path.join(a.out, "bench.json"), "w"), indent=1)
        print("BENCH", json.dumps(res), flush=True)
    else:
        json.dump({"epochs": a.epochs}, open(os.path.join(a.out, "done.json"), "w"))
    if run:
        run.finish()


if __name__ == "__main__":
    main()
