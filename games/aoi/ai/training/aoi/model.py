"""The policy/value network and its export to the engine.

A small hex tower (3x3 convolutions on an axial grid) feeds a wide residual
MLP that also sees all the player and tile features. Batch norms steady the
training and are folded into the weights on export, so inference is only
matrix products and ReLUs (mirrored in engine/src/gpu.m).
"""

import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import lib, metal

MAGIC = 0x414F4931


class Net(nn.Module):
    def __init__(self, channels=48, blocks=2, squeeze=8, width=768, layers=3):
        super().__init__()
        self.arch = (channels, blocks, squeeze, width, layers)
        c, w = channels, width
        bn = lambda n: nn.BatchNorm1d(n, momentum=0.02, eps=1e-4)
        bn2 = lambda n: nn.BatchNorm2d(n, momentum=0.02, eps=1e-4)
        self.stem = nn.Conv2d(lib.PLANES, c, 3, padding=1, bias=False)
        self.stem_flat = nn.Linear(lib.FLAT, c, bias=False)
        self.stem_bn = bn2(c)
        self.tower = nn.ModuleList(
            nn.ModuleList([nn.Conv2d(c, c, 3, padding=1, bias=False), bn2(c),
                           nn.Conv2d(c, c, 3, padding=1, bias=False), bn2(c)])
            for _ in range(blocks))
        self.squeeze = nn.Conv2d(c, squeeze, 1, bias=False)
        self.squeeze_bn = bn2(squeeze)
        self.inp = nn.Linear(lib.FLAT + squeeze * lib.CELLS, w, bias=False)
        self.inp_bn = bn(w)
        self.trunk = nn.ModuleList(nn.ModuleList([nn.Linear(w, w, bias=False), bn(w)]) for _ in range(layers))
        self.context = nn.Linear(w, c)
        self.hex_out = nn.Conv2d(c, lib.HEX_OUT, 1)
        self.global_out = nn.Linear(w, lib.GLOBAL_OUT)
        self.value_in = nn.Linear(w, 256, bias=False)
        self.value_bn = bn(256)
        self.value_out = nn.Linear(256, lib.VALUES)
        # only used in training
        self.occ_context = nn.Linear(w, c)
        self.occ_out = nn.Conv2d(c, lib.SEATS, 1)
        self.aux_out = nn.Linear(w, 35)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        for pair in self.tower:
            nn.init.zeros_(pair[3].weight)
        for m in (self.hex_out, self.global_out, self.value_out, self.occ_out, self.aux_out):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)

    def body(self, x):
        n = x.shape[0]
        hexes = x[:, : lib.PLANES * lib.CELLS].reshape(n, lib.PLANES, lib.ROWS, lib.COLS)
        flat = x[:, lib.PLANES * lib.CELLS :]
        h = F.relu(self.stem_bn(self.stem(hexes) + self.stem_flat(flat)[:, :, None, None]))
        for c1, b1, c2, b2 in self.tower:
            h = F.relu(h + b2(c2(F.relu(b1(c1(h))))))
        m = F.relu(self.squeeze_bn(self.squeeze(h))).flatten(1)
        t = F.relu(self.inp_bn(self.inp(torch.cat([flat, m], 1))))
        for lin, b in self.trunk:
            t = t + F.relu(b(lin(t)))
        return h, t

    def heads(self, h, t):
        p_hex = self.hex_out(F.relu(h + self.context(t)[:, :, None, None])).flatten(1)
        policy = torch.cat([p_hex, self.global_out(t)], 1)
        value = self.value_out(F.relu(self.value_bn(self.value_in(t))))
        return policy, value

    def forward(self, x):
        return self.heads(*self.body(x))

    def train_forward(self, x):
        h, t = self.body(x)
        policy, value = self.heads(h, t)
        occ = self.occ_out(F.relu(h + self.occ_context(t)[:, :, None, None]))
        return policy, value, occ, self.aux_out(t)

    def folded(self):
        """All weights in the order of engine/src/gpu.m, batch norms folded in."""
        out = []

        def scale(b):
            s = b.weight / torch.sqrt(b.running_var + b.eps)
            return s, b.bias - b.running_mean * s

        def conv(m, b=None):
            if b is None:
                out.extend([m.weight, m.bias])
            else:
                s, c = scale(b)
                out.extend([m.weight * s[:, None, None, None], c])

        def dense(m, b=None):
            if b is None:
                out.extend([m.weight.T, m.bias])
            else:
                s, c = scale(b)
                out.extend([(m.weight * s[:, None]).T, c])

        s, c = scale(self.stem_bn)
        out.extend([self.stem.weight * s[:, None, None, None], c])
        out.extend([(self.stem_flat.weight * s[:, None]).T, torch.zeros_like(c)])
        for c1, b1, c2, b2 in self.tower:
            conv(c1, b1)
            conv(c2, b2)
        conv(self.squeeze, self.squeeze_bn)
        dense(self.inp, self.inp_bn)
        for lin, b in self.trunk:
            dense(lin, b)
        dense(self.context)
        conv(self.hex_out)
        dense(self.global_out)
        dense(self.value_in, self.value_bn)
        dense(self.value_out)
        return torch.cat([t.detach().float().cpu().contiguous().flatten() for t in out]).numpy()

    def export(self, path):
        w = self.folded().astype("<f4")
        head = struct.pack("<I8i", MAGIC, *self.arch, lib.PLANES, lib.FLAT, w.size)
        tmp = str(path) + ".tmp"
        with open(tmp, "wb") as f:
            f.write(head)
            f.write(w.tobytes())
        import os

        os.replace(tmp, path)


def in_games(b):
    """1 for positions of games, 0 for those beside them (engine/src/replay.rs)."""
    return (b["target"][:, 20] < 3).float()


def losses(out, b, weights, lesson=None, hit=None):
    """Weighted training loss and its parts (floats are left as tensors). `lesson` and `hit`: from metal.Lesson."""
    policy, value, occ, aux = out
    mask, target = b["mask"], b["target"]
    present = target[:, 15:20]
    seats = present.sum(1)
    deep, quick = (target[:, 20] == 1).float(), (target[:, 20] == 2).float()
    has = deep + weights["quick"] * quick
    # cross entropy minus the entropy of the target, so 0 is perfect
    if lesson is None:
        logp, p = F.log_softmax(policy.masked_fill(mask == 0, -1e9), 1), b["policy"].float()
        cost = -(p * logp.masked_fill(mask == 0, 0)).sum(1) + (p * torch.log(p + 1e-9)).sum(1)
        hit = (logp.argmax(1) == p.argmax(1)).float()
    else:
        cost = lesson[:, 0]
    over = lambda v, w: (v * w).sum() / w.sum().clamp(min=1)
    # what a search would do beside the game counts on top of the others
    side = (target[:, 20] == 4).float()
    l_policy = over(cost, has) + weights["side"] * (cost * side).sum() / has.sum().clamp(min=1)
    hit = over(hit, deep)
    win = F.log_softmax(value[:, 0:5].masked_fill(present == 0, -1e9), 1)
    l_win = -(target[:, 0:5] * win.masked_fill(present == 0, 0)).sum(1).mean()
    l_place = (F.binary_cross_entropy_with_logits(value[:, 5:10], target[:, 5:10], reduction="none") * present).sum(1)
    l_place = (l_place / seats).mean()
    err = value[:, 10:15] - target[:, 10:15]
    l_points = ((F.huber_loss(value[:, 10:15], target[:, 10:15], reduction="none", delta=0.5) * present).sum(1) / seats).mean()
    # nothing is known about the end of a game that did not go there
    ends = in_games(b)
    mae = over((err.abs() * present).sum(1) / seats, ends) * 40
    part = slice(None, None, weights.get("every", 1))  # model3.py tells the owners of hexes for some of the rows only
    o = F.binary_cross_entropy_with_logits(occ, b["occ"][part].float(), reduction="none").mean((2, 3))
    l_occ = over((o * present[part]).sum(1) / seats[part], ends[part])
    seat = torch.cat([present.repeat_interleave(4, 1), present, present, present], 1)
    l_aux = over((((aux - target[:, 21:56]) ** 2) * seat).sum(1), ends) / 35
    total = (weights["policy"] * l_policy + weights["win"] * l_win + weights["place"] * l_place
             + weights["points"] * l_points + weights["occ"] * l_occ + weights["aux"] * l_aux)
    return total, {"policy": over(cost, deep), "top1": hit, "quick": over(cost, quick), "side": over(cost, side), "win": l_win, "place": l_place, "points": l_points,
                   "vp_mae": mae, "occ": l_occ, "aux": l_aux}


# "quick": weight of a policy target from a quick search against a deep one
# "side": of one beside the games, see `Look::policy` in engine/src/record.rs
WEIGHTS = {"policy": 1.0, "quick": 1.0, "side": 0.0, "win": 0.6, "place": 0.4, "points": 1.0, "occ": 1.0, "aux": 1.0}


def upload(b, dev, acts=False):
    """`acts`: also count the legal actions of every row, for `Net3.train_forward`."""
    # Blocking copies on purpose: with non_blocking=True the MPS copy may start
    # after numpy has reused the memory, which silently corrupts the batch.
    out = {k: torch.from_numpy(v).to(dev) for k, v in b.items()}
    if acts and dev == "mps" and b["x"].shape[1] == lib.WIDE_INPUTS:
        first = lib.WIDE_ROW + (lib.NUMS - 2) * lib.MOVES
        out["acts"] = metal.Acts.count(torch.from_numpy(b["x"][:, first : first + lib.MOVES].astype("f4")), dev)
    return out


def widen(b, x=True):
    return {**b, "x": b["x"].float(), "policy": b["policy"].float()} if x else b


def prepare(b, dev):
    return widen(upload(b, dev))
