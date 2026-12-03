"""
Shared pieces for the AI surrogate: data preparation and the U-Net model.

Idea
----
CFD maps  (buildings, traffic, wind)  ->  (wind field, pollution field)
and takes ~1 minute per case. We train a neural network to learn the same
mapping from examples, so a new layout can be answered in milliseconds.

The network sees the city as a multi-channel "image" (256 x 64 cells):
  input channels : building mask, traffic source, wind speed, height, distance-along
  output channels: u/U, v/U (wind relative to the free-stream wind)
                   C*U/q  (concentration scaled by wind and emission rate)

Why the scaling? Physics tells us pollution concentration is roughly
proportional to (emission / wind speed): double the wind, halve the pollution.
Dividing that out lets the network focus on the *pattern* rather than relearn
a simple law. Building known physics into the inputs/outputs like this is
one of the most effective tricks in scientific machine learning.
"""
import numpy as np
import torch
import torch.nn as nn

Q_REF = 1e-3     # reference emission rate used in lbm_solver.random_case
U_REF = 0.1      # reference wind speed for normalising the wind input


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_dataset(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def make_inputs(solid, source, wind):
    """solid/source: (N, nx, ny); wind: (N,). Returns float32 (N, 5, nx, ny)."""
    n, nx, ny = solid.shape
    x = np.broadcast_to(np.linspace(0, 1, nx, dtype=np.float32)[None, :, None], (n, nx, ny))
    y = np.broadcast_to(np.linspace(0, 1, ny, dtype=np.float32)[None, None, :], (n, nx, ny))
    w = np.broadcast_to((wind / U_REF).astype(np.float32)[:, None, None], (n, nx, ny))
    return np.stack([solid.astype(np.float32), source / Q_REF, w, x, y], axis=1).astype(np.float32)


def make_targets(u, v, c, wind):
    """Physics-scaled targets (N, 3, nx, ny)."""
    W = wind[:, None, None]
    return np.stack([u / W, v / W, c * W / Q_REF], axis=1).astype(np.float32)


def targets_to_physical(t, wind):
    """Undo make_targets: (N,3,nx,ny) -> u, v, c in lattice units."""
    W = wind[:, None, None]
    return t[:, 0] * W, t[:, 1] * W, t[:, 2] * Q_REF / W


def split_indices(n, seed=0, val=0.1, test=0.1):
    """Fixed random split so train/evaluate always use the same test cases."""
    idx = np.random.default_rng(seed).permutation(n)
    n_te, n_va = int(n * test), int(n * val)
    return idx[n_te + n_va:], idx[n_te:n_te + n_va], idx[:n_te]


# ----------------------------------------------------------------------------
# Model: a small U-Net
# ----------------------------------------------------------------------------
# A U-Net squeezes the image down (to see large-scale context, e.g. "this
# street is sheltered by a tall upwind building") and then expands it back up,
# with skip connections that carry fine detail across. It is the standard
# first architecture for image-to-image problems like this one.
class Block(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, c_in=5, c_out=3, base=24, depth=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]  # e.g. 24, 48, 96, 192, 384
        self.inc = Block(c_in, chs[0])
        self.down = nn.ModuleList(Block(chs[i], chs[i + 1]) for i in range(depth))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2)
                                for i in reversed(range(depth)))
        self.dec = nn.ModuleList(Block(chs[i] * 2, chs[i]) for i in reversed(range(depth)))
        self.out = nn.Conv2d(chs[0], c_out, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for blk in self.down:
            skips.append(blk(self.pool(skips[-1])))
        h = skips.pop()
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        return self.out(h)
