"""Baseline models at 64x64, single channel.

- DCGAN: the standard Radford et al. (2016) architecture.
- cGAN:  the same convolutional networks, conditioned on the standardised
         attachment ratio (embedded for G, a constant extra channel for D).
- cVAE:  a convolutional conditional VAE with a Bernoulli decoder on [0,1] pixels.
"""
import torch
from torch import nn

NZ = 100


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


class Generator(nn.Module):
    def __init__(self, cond=False, ngf=64, emb=16):
        super().__init__()
        self.cond = cond
        self.embed = nn.Linear(1, emb) if cond else None
        nin = NZ + (emb if cond else 0)
        self.net = nn.Sequential(
            *_up(nin, ngf * 8, first=True),    # 4x4
            *_up(ngf * 8, ngf * 4),            # 8x8
            *_up(ngf * 4, ngf * 2),            # 16x16
            *_up(ngf * 2, ngf),                # 32x32
            nn.ConvTranspose2d(ngf, 1, 4, 2, 1, bias=False),  # 64x64
            nn.Tanh(),
        )

    def forward(self, z, y=None):
        if self.cond:
            z = torch.cat([z, self.embed(y[:, None])], 1)
        return self.net(z[:, :, None, None])


class Discriminator(nn.Module):
    """Outputs logits; the loss applies the sigmoid (BCEWithLogits) for numerical stability."""

    def __init__(self, cond=False, ndf=64):
        super().__init__()
        self.cond = cond
        self.net = nn.Sequential(
            *_down(1 + int(cond), ndf, bn=False),  # 32
            *_down(ndf, ndf * 2),                  # 16
            *_down(ndf * 2, ndf * 4),              # 8
            *_down(ndf * 4, ndf * 8),              # 4
            nn.Conv2d(ndf * 8, 1, 4, 1, 0),
        )

    def forward(self, x, y=None):
        if self.cond:
            x = torch.cat([x, y.view(-1, 1, 1, 1).expand(-1, 1, *x.shape[2:])], 1)
        return self.net(x).view(-1)


class CVAE(nn.Module):
    def __init__(self, zdim=32, nf=32, emb=16):
        super().__init__()
        self.zdim = zdim
        self.enc = nn.Sequential(
            *_down(2, nf, bn=False), *_down(nf, nf * 2), *_down(nf * 2, nf * 4), *_down(nf * 4, nf * 8),
            nn.Flatten(),
        )
        self.mu = nn.Linear(nf * 8 * 16, zdim)
        self.logvar = nn.Linear(nf * 8 * 16, zdim)
        self.embed = nn.Linear(1, emb)
        self.fc = nn.Linear(zdim + emb, nf * 8 * 16)
        self.dec = nn.Sequential(
            nn.Unflatten(1, (nf * 8, 4, 4)), nn.BatchNorm2d(nf * 8), nn.ReLU(True),
            *_up(nf * 8, nf * 4), *_up(nf * 4, nf * 2), *_up(nf * 2, nf),
            nn.ConvTranspose2d(nf, 1, 4, 2, 1),  # logits of p(pixel) on [0,1]
        )

    def encode(self, x, y):
        h = self.enc(torch.cat([x, y.view(-1, 1, 1, 1).expand(-1, 1, *x.shape[2:])], 1))
        return self.mu(h), self.logvar(h)

    def decode(self, z, y):
        return self.dec(self.fc(torch.cat([z, self.embed(y[:, None])], 1)))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, y), mu, logvar

    @torch.no_grad()
    def sample(self, y):
        z = torch.randn(len(y), self.zdim, device=y.device)
        return torch.sigmoid(self.decode(z, y)) * 2 - 1  # back to [-1,1], same range as the GANs
