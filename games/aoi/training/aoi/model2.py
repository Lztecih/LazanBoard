"""The network that also sees what is certain by the rules.

It is `model.Net` with six additions. What they are fed with is worked out by
the engine; what it is worth is learnt.

  expansion   engine/src/more.rs: the pieces of "Future & Past", in places of
              their own that are 0 in games without them (aoi/expand.py gives
              them to a network that has learnt without).
  relations   engine/src/relate.rs: which groups of buildings could be joined and
              how, what is missing for a city, places in the area and science
              rankings, what a player can pay for.
  actions     engine/src/acts.rs: every legal action is tried on a copy of the
              game, and the network is told what it brings: goods, points now and
              at the end, area, cities, what can be paid for afterwards. The same
              small layers judge all actions, given what the trunk makes of the
              position, and add to the policy. With `pool` the trunk also sees the
              best and the sum of what they find.
  time        engine/src/ahead.rs, since version 3 of the inputs: products of what
              there is and the time left, for every player and every action, and
              what the others can take first. In places of their own again.
  players     the same layers read every player, who also see the sum over all of
              them; each player's part of the values is read there, too.
  parts       extra targets in training: points for area, for science, and those
              still to come before the final scoring.

The export folds the batch norms into the weights, in the order that
engine/src/gpu.m and ane.m read them; both only need matrix products and ReLUs.
"""

import os
import struct

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import lib, metal
from .model import Net, in_games, losses

MAGIC = 0x414F4932
PER = 219  # flat numbers for each player in encode.rs
NEW = lib.NEW_SHARED  # flat numbers for everybody in more.rs
SHARED = lib.FLAT - lib.SEATS * PER + NEW
PER_X = (lib.XFLAT - NEW - lib.GLOBAL_OUT - lib.HEX_OUT) // lib.SEATS  # for each player in relate.rs, more.rs and ahead.rs
LAYOUT = 2  # of a saved state: 1 had no places for ahead.rs, older ones none for the expansion
EXP = 1  # it has places for the pieces of "Future & Past"
KINDS = 18  # numbers of an action from lib.KINDS_AT on: of which kind it is, one of them 1
PARTS = 15


def bn(n):
    return nn.BatchNorm1d(n, momentum=0.02, eps=1e-4)


class Actions(nn.Module):
    """One set of layers for every legal action, given what it brings."""

    def __init__(self, d, w, pool, gate):
        super().__init__()
        self.gate = nn.Linear(w, d) if gate else None  # what counts depends on the position
        if gate:
            nn.init.zeros_(self.gate.weight)
            nn.init.ones_(self.gate.bias)
        self.enter = nn.Linear(lib.NUMS - 2, d)
        self.ctx = nn.Linear(w, d)
        self.mid = nn.Linear(d, d)
        self.out = nn.Linear(d, 1)
        if pool:
            self.pool = nn.Linear(2 * d, w, bias=False)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)

    def look(self, a):
        """a: [batch, actions, numbers]; the last two numbers name the action."""
        name = a[:, :, lib.NUMS - 2]
        self.there = name > 0
        self.index = ((name - 1) * 64 + a[:, :, lib.NUMS - 1]).clamp(min=0).long()
        self.e = self.enter(a[:, :, : lib.NUMS - 2])

    def pooled(self):
        e = F.relu(self.e) * self.there[:, :, None]
        return self.pool(torch.cat([e.amax(1), e.sum(1) * 0.05], 1))

    def score(self, t):
        h = F.relu(self.e + self.ctx(t)[:, None])
        if self.gate is not None:
            h = h * self.gate(t)[:, None]
        h = h + F.relu(self.mid(h))
        return self.out(h)[:, :, 0] * self.there


class Players(nn.Module):
    """The same layers for every player; each also sees the sum over all of them."""

    def __init__(self, d, layers, w):
        super().__init__()
        self.enter = nn.Linear(PER + PER_X, 2 * d, bias=False)
        self.shared = nn.Linear(SHARED, 2 * d, bias=False)
        self.place = nn.Parameter(torch.zeros(lib.SEATS, 2 * d))
        self.enter_bn = bn(2 * d)
        self.mix = nn.Linear(2 * d, d, bias=False)
        self.mix_bn = bn(d)
        self.blocks = nn.ModuleList(
            nn.ModuleDict({"a": nn.Linear(d, 2 * d, bias=False), "s": nn.Linear(d, 2 * d, bias=False),
                           "n": bn(2 * d), "b": nn.Linear(2 * d, d)})
            for _ in range(layers))
        self.out = nn.Linear(lib.SEATS * d, w, bias=False)
        for m in [self.enter, self.shared, self.mix] + [b[k] for b in self.blocks for k in "as"]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        for b in self.blocks:
            nn.init.zeros_(b["b"].weight)
            nn.init.zeros_(b["b"].bias)

    @staticmethod
    def norm(b, t):
        return b(t.flatten(0, 1)).reshape(t.shape)

    def forward(self, flat, xflat):
        n = len(flat)
        p = torch.cat([flat[:, : lib.SEATS * PER].reshape(n, lib.SEATS, PER),
                       xflat[:, NEW : NEW + lib.SEATS * PER_X].reshape(n, lib.SEATS, PER_X)], 2)
        t = self.enter(p) + self.shared(torch.cat([flat[:, lib.SEATS * PER :], xflat[:, :NEW]], 1))[:, None] + self.place
        t = F.relu(self.norm(self.enter_bn, t))
        t = F.relu(self.norm(self.mix_bn, self.mix(t)))
        for b in self.blocks:
            u = F.relu(self.norm(b["n"], b["a"](t) + b["s"](t.sum(1))[:, None]))
            t = t + b["b"](u)
        return t, self.out(t.flatten(1))


class Net2(Net):
    def __init__(self, arch=(32, 2, 4, 1024, 4), acts=64, pool=1, gate=0, seats=64, seat_layers=2, told=0):
        super().__init__(*arch)
        c, _, _, w, _ = arch
        # told: the version of the inputs it learns from, see lib.tell
        self.opts = dict(acts=acts, pool=pool, gate=gate, seats=seats, seat_layers=seat_layers, told=told)
        self.stem_x = nn.Conv2d(lib.XPLANES, c, 3, padding=1, bias=False)
        self.stem_flat_x = nn.Linear(lib.XFLAT, c, bias=False)
        self.inp_x = nn.Linear(lib.XFLAT, w, bias=False)
        self.moves = Actions(acts, w, pool, gate)
        self.seat = Players(seats, seat_layers, w)
        self.own_t = nn.Linear(w, 128)  # values from each player's own layers
        self.own_s = nn.Linear(seats, 128)
        self.own_out = nn.Linear(128, lib.VALUES // lib.SEATS)
        self.parts_out = nn.Linear(w, PARTS)
        for m in [self.stem_x, self.stem_flat_x, self.inp_x, self.seat.out] + ([self.moves.pool] if pool else []):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        for m, std in ((self.own_out, 0.0), (self.parts_out, 0.01)):
            nn.init.normal_(m.weight, std=std) if std else nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def body(self, x):
        n, at = len(x), (lib.PLANES + lib.XPLANES) * lib.CELLS
        planes = x[:, :at].reshape(n, -1, lib.ROWS, lib.COLS)
        flat, xflat = x[:, at : at + lib.FLAT], x[:, at + lib.FLAT : lib.WIDE_ROW]
        h = self.stem(planes[:, : lib.PLANES]) + self.stem_x(planes[:, lib.PLANES :])
        h = F.relu(self.stem_bn(h + (self.stem_flat(flat) + self.stem_flat_x(xflat))[:, :, None, None]))
        for c1, b1, c2, b2 in self.tower:
            h = F.relu(h + b2(c2(F.relu(b1(c1(h))))))
        m = F.relu(self.squeeze_bn(self.squeeze(h))).flatten(1)
        self.moves.look(x[:, lib.WIDE_ROW :].reshape(n, lib.NUMS, lib.MOVES).transpose(1, 2))
        self.each, seats = self.seat(flat, xflat)
        t = self.inp(torch.cat([flat, m], 1)) + self.inp_x(xflat) + seats
        if self.opts["pool"]:
            t = t + self.moves.pooled()
        t = F.relu(self.inp_bn(t))
        for lin, b in self.trunk:
            t = t + F.relu(b(lin(t)))
        return h, t

    def heads(self, h, t):
        policy, value = super().heads(h, t)
        policy = policy.scatter_add(1, self.moves.index, self.moves.score(t).to(policy.dtype))
        own = self.own_out(F.relu(self.own_t(t)[:, None] + self.own_s(self.each)))
        return policy, value + own.transpose(1, 2).flatten(1)

    def train_forward(self, x):
        h, t = self.body(x)
        policy, value = self.heads(h, t)
        occ = self.occ_out(F.relu(h + self.occ_context(t)[:, :, None, None]))
        return policy, value, occ, self.aux_out(t), self.parts_out(t)

    def folded(self):
        """All weights in the order of engine/src/gpu.m, batch norms folded in."""
        out = []
        add = lambda *t: out.extend(t)

        def scale(b):
            s = b.weight / torch.sqrt(b.running_var + b.eps)
            return s, b.bias - b.running_mean * s

        def conv(m, b):
            s, c = scale(b)
            add(m.weight * s[:, None, None, None], c)

        def dense(m, b=None):
            if b is None:
                add(m.weight.T, m.bias)
            else:
                s, c = scale(b)
                add((m.weight * s[:, None]).T, c)

        s, c = scale(self.stem_bn)
        add(torch.cat([self.stem.weight, self.stem_x.weight], 1) * s[:, None, None, None], c)
        add((torch.cat([self.stem_flat.weight, self.stem_flat_x.weight], 1) * s[:, None]).T, torch.zeros_like(c))
        for c1, b1, c2, b2 in self.tower:
            conv(c1, b1)
            conv(c2, b2)
        conv(self.squeeze, self.squeeze_bn)
        s, c = scale(self.inp_bn)
        w = self.inp.weight
        add((torch.cat([w[:, : lib.FLAT], self.inp_x.weight, w[:, lib.FLAT :]], 1) * s[:, None]).T, c)
        m, k = self.moves, lib.KINDS_AT
        enter = m.enter.weight.clone()
        # places without an action are all zeros and must stay without effect:
        # what is added to every action goes to the numbers of which one is 1
        enter[:, k : k + KINDS] += m.enter.bias[:, None]
        add(enter)
        if self.opts["pool"]:
            add((m.pool.weight * s[:, None]).T)
        p = self.seat
        k, c = scale(p.enter_bn)
        add((p.enter.weight * k[:, None]).T, (p.shared.weight * k[:, None]).T, p.place * k + c)
        dense(p.mix, p.mix_bn)
        for b in p.blocks:
            k, c = scale(b["n"])
            add((b["a"].weight * k[:, None]).T, (b["s"].weight * k[:, None]).T, c)
            dense(b["b"])
        add((p.out.weight * s[:, None]).T)
        for lin, b in self.trunk:
            dense(lin, b)
        dense(self.context)
        add(self.hex_out.weight, self.hex_out.bias)
        dense(self.global_out)
        dense(self.value_in, self.value_bn)
        dense(self.value_out)
        dense(m.ctx)
        if m.gate is not None:
            dense(m.gate)
        add(m.mid.weight, m.mid.bias, m.out.weight, m.out.bias)  # these are convolutions
        dense(self.own_t)
        dense(self.own_s)
        dense(self.own_out)
        return torch.cat([t.detach().float().cpu().contiguous().flatten() for t in out]).numpy()

    def export(self, path):
        w, o = self.folded().astype("<f4"), self.opts
        head = struct.pack("<I16i", MAGIC, *self.arch, lib.PLANES + lib.XPLANES, lib.FLAT + lib.XFLAT,
                           o["acts"], o["pool"], o["gate"], o["seats"], o["seat_layers"], o["told"], EXP, 0, w.size)
        tmp = str(path) + ".tmp"
        with open(tmp, "wb") as f:
            f.write(head)
            f.write(w.tobytes())
        os.replace(tmp, path)


def new_places(net):
    """Weights for inputs and actions that were not there when the network began:
    tensor, dimension, which columns or rows."""
    from .expand import RULES

    w = dict(net.named_parameters())
    find = lambda size, old: torch.tensor(sorted(set(range(size)) - set(old)), device=w["inp_x.weight"].device)
    return [(w[k], dim, find(size, old)) for k, (dim, size, old) in RULES.items()]


def losses2(out, b, weights):
    """`model.losses` with the two additions of this network."""
    lesson = hit = None
    if out[0].device.type == "mps" and out[0].dtype == torch.float32 and b["policy"].dtype == torch.float16:
        lesson, hit = metal.Lesson.apply(out[0], b["mask"], b["policy"])
    total, parts = losses(out[:4], b, weights, lesson, hit)
    seats = b["target"][:, 15:20].repeat(1, 3)
    ends = in_games(b)
    parts["parts"] = ((((out[4] - b["target"][:, 56:71]) ** 2) * seats).sum(1) * ends).sum() / ends.sum().clamp(min=1) / PARTS
    # logits only count against each other: keep them near 0, where half
    # precision is fine
    m = b["mask"].float() if lesson is None else None
    centre = ((lesson[:, 1] if m is None else (out[0] * m).sum(1) / m.sum(1)) ** 2).mean()
    return total + parts["parts"] + 1e-4 * centre, parts
