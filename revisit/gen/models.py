"""Baseline generators at 128x128 on the full-pattern dataset (E4).

Same families and training recipe as E2, scaled up one level and conditioned
on both labels (standardised BacteriaA, BacteriaB):
- DCGAN: unconditional.
- cGAN:  labels embedded (2 -> 16) for G, two constant label channels for D.
- cVAE:  convolutional conditional VAE, Bernoulli decoder.
- cWGAN-GP (E5): cGAN generator; critic = cGAN discriminator without BatchNorm
  (batch statistics break the per-sample gradient penalty), same label channels.
"""
import copy

import torch
from torch import nn

NZ = 100
N_COND = 2


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def _up(cin, cout, first=False):
    return [nn.ConvTranspose2d(cin, cout, 4, 1 if first else 2, 0 if first else 1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(True)]


def _down(cin, cout, bn=True):
    layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.LeakyReLU(0.2, True))
    return layers


def _label_maps(x, y):
    return y.view(-1, N_COND, 1, 1).expand(-1, N_COND, *x.shape[2:])


class Generator(nn.Module):
    def __init__(self, cond=False, ngf=64, emb=16):
        super().__init__()
        self.cond = cond
        self.embed = nn.Linear(N_COND, emb) if cond else None
        nin = NZ + (emb if cond else 0)
        self.net = nn.Sequential(
            *_up(nin, ngf * 8, first=True),   # 4
            *_up(ngf * 8, ngf * 8),           # 8
            *_up(ngf * 8, ngf * 4),           # 16
            *_up(ngf * 4, ngf * 2),           # 32
            *_up(ngf * 2, ngf),               # 64
            nn.ConvTranspose2d(ngf, 1, 4, 2, 1, bias=False),  # 128
            nn.Tanh(),
        )

    def forward(self, z, y=None):
        if self.cond:
            z = torch.cat([z, self.embed(y)], 1)
        return self.net(z[:, :, None, None])


class Discriminator(nn.Module):
    """Outputs logits (the loss applies the sigmoid)."""

    def __init__(self, cond=False, ndf=64):
        super().__init__()
        self.cond = cond
        self.net = nn.Sequential(
            *_down(1 + (N_COND if cond else 0), ndf, bn=False),  # 64
            *_down(ndf, ndf * 2),        # 32
            *_down(ndf * 2, ndf * 4),    # 16
            *_down(ndf * 4, ndf * 8),    # 8
            *_down(ndf * 8, ndf * 8),    # 4
            nn.Conv2d(ndf * 8, 1, 4, 1, 0),
        )

    def forward(self, x, y=None):
        if self.cond:
            x = torch.cat([x, _label_maps(x, y)], 1)
        return self.net(x).view(-1)


class Critic(nn.Module):
    """WGAN critic: the cGAN discriminator with BatchNorm removed; outputs a raw score."""

    def __init__(self, cond=True, ndf=64):
        super().__init__()
        self.cond = cond
        self.net = nn.Sequential(
            *_down(1 + (N_COND if cond else 0), ndf, bn=False),
            *_down(ndf, ndf * 2, bn=False),
            *_down(ndf * 2, ndf * 4, bn=False),
            *_down(ndf * 4, ndf * 8, bn=False),
            *_down(ndf * 8, ndf * 8, bn=False),
            nn.Conv2d(ndf * 8, 1, 4, 1, 0),
        )

    def forward(self, x, y=None):
        if self.cond:
            x = torch.cat([x, _label_maps(x, y)], 1)
        return self.net(x).view(-1)


class CVAE(nn.Module):
    def __init__(self, zdim=64, nf=32, emb=16):
        super().__init__()
        self.zdim = zdim
        self.enc = nn.Sequential(
            *_down(1 + N_COND, nf, bn=False), *_down(nf, nf * 2), *_down(nf * 2, nf * 4),
            *_down(nf * 4, nf * 8), *_down(nf * 8, nf * 8), nn.Flatten(),
        )
        self.mu = nn.Linear(nf * 8 * 16, zdim)
        self.logvar = nn.Linear(nf * 8 * 16, zdim)
        self.embed = nn.Linear(N_COND, emb)
        self.fc = nn.Linear(zdim + emb, nf * 8 * 16)
        self.dec = nn.Sequential(
            nn.Unflatten(1, (nf * 8, 4, 4)), nn.BatchNorm2d(nf * 8), nn.ReLU(True),
            *_up(nf * 8, nf * 8), *_up(nf * 8, nf * 4), *_up(nf * 4, nf * 2), *_up(nf * 2, nf),
            nn.ConvTranspose2d(nf, 1, 4, 2, 1),  # logits at 128
        )

    def encode(self, x, y):
        h = self.enc(torch.cat([x, _label_maps(x, y)], 1))
        return self.mu(h), self.logvar(h)

    def decode(self, z, y):
        return self.dec(self.fc(torch.cat([z, self.embed(y)], 1)))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, y), mu, logvar

    @torch.no_grad()
    def sample(self, y):
        z = torch.randn(len(y), self.zdim, device=y.device)
        return torch.sigmoid(self.decode(z, y)) * 2 - 1


class EMA:
    """Exponential moving average of a generator's weights (BatchNorm buffers copied)."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - self.decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)
