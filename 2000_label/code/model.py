"""Scaler, encoder and pretraining on unlabelled flows."""
import copy
import os

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

import paths
import split
import tables
from paths import SETTINGS

torch.set_num_threads(1)
CFG = SETTINGS["encoder"]


class Scaler:
    """Each column to a normal shape, clipped to -3..3."""

    def fit(self, x):
        self.q = QuantileTransformer(n_quantiles=min(200, len(x)), output_distribution="normal", random_state=0).fit(x)
        return self

    def __call__(self, x):
        return np.clip(self.q.transform(x), -3, 3).astype(np.float32)


class Encoder(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        h = CFG["hidden"]
        self.width = width
        self.net = torch.nn.Sequential(torch.nn.Linear(width, h), torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU())

    def forward(self, z):
        return self.net(z)


def new_layer(make, seed):
    """A module with seeded starting weights; the global generator is left as it was."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return make()


def pretrain(x, seed, start=None, epochs=None):
    """Learn to rebuild flows with 30% of their values swapped. `start` = (encoder, scaler) continues from there.

    encoder.loss is the error of the last epoch.
    """
    encoder, scaler = start if start else (new_layer(lambda: Encoder(x.shape[1]), seed), Scaler().fit(x))
    encoder = copy.deepcopy(encoder)
    decoder = new_layer(lambda: torch.nn.Linear(CFG["hidden"], x.shape[1]), seed + 1)
    z = torch.from_numpy(scaler(x))
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([*encoder.parameters(), *decoder.parameters()], lr=CFG["lr"])
    columns = torch.arange(z.shape[1])
    for _ in range(CFG["epochs"] if epochs is None else epochs):
        total = 0.0
        for rows in torch.randperm(len(z), generator=g).split(CFG["batch"]):
            xb = z[rows]
            mask = torch.rand(xb.shape, generator=g) < CFG["corrupt"]
            other = z[torch.randint(len(z), xb.shape, generator=g), columns]
            loss = ((decoder(encoder(torch.where(mask, other, xb))) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(rows)
        encoder.loss = total / len(z)
    return encoder, scaler


def warmup_inputs(net, parts, rows):
    if not np.isin(rows, parts["warmup"]).all():
        raise ValueError("pretraining may only see warm-up flows")
    return tables.inputs(net, rows)


def warmup_of_sources(width):
    """The warm-up flows of CIC and UNSW. No label file is opened; HIKARI's encoder takes the first 13 columns."""
    x = []
    for name in ("cic", "unsw"):
        net = tables.load(name, fake=True)
        parts = split.parts(net, SETTINGS["seeds"][0])
        x.append(warmup_inputs(net, parts, parts["warmup"])[:, :width])
    return np.concatenate(x)


def encoder_path(seed, width):
    return paths.out("data", f"encoder_{seed}_{width}.pt")


def save_encoder(encoder, scaler, seed, width):
    part = encoder_path(seed, width).with_suffix(f".{os.getpid()}")
    torch.save(dict(state=encoder.state_dict(), scaler=scaler, loss=encoder.loss, width=width), part)
    os.replace(part, encoder_path(seed, width))


def base_encoder(seed, width):
    path = encoder_path(seed, width)
    if not path.is_file():
        save_encoder(*pretrain(warmup_of_sources(width), seed), seed, width)
    saved = torch.load(path, weights_only=False)  # our own file
    encoder = Encoder(saved["width"])
    encoder.load_state_dict(saved["state"])
    encoder.loss = saved["loss"]
    return encoder, saved["scaler"]
