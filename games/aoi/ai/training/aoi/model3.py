"""The network that reads all players with the same layers from the first to the last.

It gets the same inputs as Net2 (model2.py) and gives the same answers. Net2 has
one wide row of numbers for the whole table and has to learn everything about a
player five times, once for each place at the table. Here every player has a row
of his own, and what is learnt about one of them holds for all:

  rows   512 numbers for each player, four layers, the same weights for all five.
         A row also gets the sum and the most over all players. Moves are chosen
         from the row of the player who decides, every forecast is read from the
         row of the player it is about. Empty seats are 0.
  view   the map as each player sees it: sums of the planes and of what the hex
         tower found over his buildings, the hexes in his reach, his free home
         land there, and what of it others can reach, too.
  line   a straight line from a player's own numbers, plain and times the rounds
         left, to his forecast.
  start  the weights in front of a norm start small, those for what is the same
         for all rows of a position smaller still, and a layer with many inputs
         learns in smaller steps (`paces`).

Tried on 2026-12-29 against Net2, both from nothing on the same million positions
of stored games: the final points of unseen games are missed by 7.98 instead of
8.40, the choice of moves costs 1.210 instead of 1.267, and without any search it
wins by 2.1 points (480 games). It has half as many weights (4.9 M) and about as
many multiplications.
"""

import os
import struct

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import lib, metal
from .model2 import EXP, KINDS, MAGIC, NEW, PER, PER_X, SHARED

ROWS = 1  # the kind of network, last number but one in the head of the file
SEATS, CELLS, PLANES = lib.SEATS, lib.CELLS, lib.PLANES + lib.XPLANES
OWN, LEGAL = PER + PER_X, lib.GLOBAL_OUT + lib.HEX_OUT
FATE = 13  # numbers told about a player: win, place, points; only in training: 4 levels, cities, buildings, area; 3 parts of the points
TOLD = 3  # how many of them the engine asks for
LEFT = 23  # the rounds left / 5, among the shared numbers
# planes: empty home land of the player who decides, land one spade away from it, the same two for each of the
# others, buildings of each player, neutral buildings, empty hexes in the reach of each, projections of each
HOME, NEAR, OTHERS, BUILT, NEUTRAL, REACH, BEAMS = 4, 5, 8, 16, 28, 31, 83
MASKS = 4  # of each player, see `View`
SEEN = MASKS * (PLANES + 3) + MASKS  # numbers of the view beside MASKS for every channel of the tower


def start(by, *layers):
    for m in layers:
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        with torch.no_grad():
            m.weight.mul_(by)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class Norm(nn.Module):
    """Batch norm over the players who are there; folded into the weights like the others."""

    def __init__(self, n, scale=1.0, momentum=0.02, eps=1e-4):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.weight, self.bias = nn.Parameter(torch.full((n,), float(scale))), nn.Parameter(torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def forward(self, t, there):
        if self.training:
            w = there / there.sum()
            m = (t * w).sum((0, 1))
            v = ((t - m) ** 2 * w).sum((0, 1))
            with torch.no_grad():
                self.running_mean.lerp_(m.detach(), self.momentum)
                self.running_var.lerp_(v.detach(), self.momentum)
        else:
            m, v = self.running_mean, self.running_var
        return (t - m) * (self.weight / torch.sqrt(v + self.eps)) + self.bias

    def onto(self, before, t, shared, there):
        """before + relu(norm(t + shared)), 0 for empty seats; `shared` is the same for all players of a table."""
        if self.training and metal.fits(t):
            return metal.Bend.apply(t, shared, before, there, there.sum(), self.weight, self.bias, self.running_mean, self.running_var, self.momentum, self.eps)
        return before + F.relu(self(t + shared[:, None], there)) * there


def whole(t):
    """In single precision at least, and in one piece."""
    return t.float() if t.dtype == torch.float16 else t.contiguous()


def each(layer, t):
    """A linear layer for every place of [batch, numbers, places]: as a convolution it is several times faster on Apple's chip."""
    return F.conv1d(t, layer.weight[:, :, None], layer.bias)


class View(nn.Module):
    """The map as each player sees it, [batch, players, SEEN + MASKS * c]. Nothing in here is learnt."""

    def __init__(self, c):
        super().__init__()
        self.size, self.told = SEEN + MASKS * c, False
        self.register_buffer("ring", torch.tensor([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])[None, None], persistent=False)  # the six neighbours

    def forward(self, p, h):
        n = len(p)
        built, reach = p[:, BUILT : BUILT + SEATS], p[:, REACH : REACH + SEATS]
        free = 1 - (built.sum(1, keepdim=True) + p[:, NEUTRAL : NEUTRAL + 1]).clamp(max=1)
        home = torch.cat([p[:, HOME : HOME + 1] * free, p[:, OTHERS : OTHERS + 8 : 2]], 1)
        near = torch.cat([p[:, NEAR : NEAR + 1] * free, p[:, OTHERS + 1 : OTHERS + 9 : 2]], 1)
        rivals = reach.sum(1, keepdim=True) - reach
        also = rivals.clamp(max=1)
        beside = F.conv2d(built.reshape(n * SEATS, 1, lib.ROWS, lib.COLS), self.ring, padding=1).reshape(built.shape)
        if self.told:  # [batch, players, 5, cells], for who will own a hex
            self.marks = torch.stack([built, reach, home, near, p[:, BEAMS : BEAMS + SEATS] * 0.25], 2).flatten(3)
        masks = torch.stack([built * 0.2, reach * 0.1, reach * home * 0.3, home * also * 0.3], 2).flatten(3)
        his = torch.stack([beside, beside.sum(1, keepdim=True) - beside, rivals], 2).flatten(3)
        sums = masks.flatten(1, 2) @ torch.cat([p, h], 1).flatten(2).transpose(1, 2)
        count = torch.stack([reach * home, reach * near, reach * home * also, reach * near * also], 2).flatten(3).sum(3) * 0.2
        return torch.cat([sums.reshape(n, SEATS, -1), (masks @ his.transpose(2, 3)).flatten(2), count], 2)


class Net3(nn.Module):
    # In training the network also says who will own a hex. For every fourth row, because for all of them it
    # would take two fifths of the time (`every` among the weights of `model.losses`).
    every = 4

    def __init__(self, d=512, deep=4, c=32, blocks=2, squeeze=4, acts=64, eye=128, far=192, told=4):
        super().__init__()
        self.arch = (c, blocks, squeeze, d, deep)
        self.opts = dict(d=d, deep=deep, c=c, blocks=blocks, squeeze=squeeze, acts=acts, eye=eye, far=far, told=told)
        bare = lambda a, b: nn.Linear(a, b, bias=False)
        conv = lambda a: nn.Conv2d(a, c, 3, padding=1, bias=False)
        bn2 = lambda n: nn.BatchNorm2d(n, momentum=0.02, eps=1e-4)
        # the map
        self.stem, self.flat, self.stem_bn = conv(PLANES), bare(OWN + SHARED + LEGAL, c), bn2(c)
        self.tower = nn.ModuleList(nn.ModuleList([conv(c), bn2(c), conv(c), bn2(c)]) for _ in range(blocks))
        self.squeeze, self.squeeze_bn, self.view = nn.Conv2d(c, squeeze, 1, bias=False), bn2(squeeze), View(c)
        # the actions
        self.act, self.ctx, self.mid, self.score = nn.Linear(lib.NUMS - 2, acts), nn.Linear(d, acts), nn.Linear(acts, acts), nn.Linear(acts, 1)
        # the players
        self.enter, self.shared, self.eye, self.seen = bare(OWN, d), bare(SHARED, d), nn.Linear(self.view.size, eye), bare(eye, d)
        self.now, self.pool, self.seat, self.enter_bn = bare(LEGAL + squeeze * CELLS, d), bare(2 * acts, d), nn.Parameter(torch.zeros(SEATS, d)), Norm(d)
        self.rows = nn.ModuleList(nn.ModuleDict({"a": bare(d, d), "s": bare(2 * d, d), "n": Norm(d, 0.2)}) for _ in range(deep))
        # the choice
        self.context, self.hex_out, self.global_out = nn.Linear(d, c), nn.Conv2d(c, lib.HEX_OUT, 1), nn.Linear(d, lib.GLOBAL_OUT)
        # the forecast
        self.far, self.fate, self.line = nn.Linear(d, far), nn.Linear(far, FATE), nn.Linear(2 * OWN, FATE)
        # who will own a hex, only asked for in training
        self.o_hex, self.o_mark, self.o_row, self.owner = nn.Linear(c, 48), bare(5, 48), bare(d, 48), nn.Linear(48, 1)
        start(0.1, self.stem, self.enter, self.seen, self.now, self.pool)
        start(0.01, self.flat, self.shared)
        start(0.3, self.squeeze, *[b[0] for b in self.tower], *[b["a"] for b in self.rows])
        start(0.095, *[b["s"] for b in self.rows])
        for b in self.tower:
            nn.init.zeros_(b[2].weight)
        for m in (self.score, self.hex_out, self.global_out, self.fate, self.owner):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        nn.init.constant_(self.owner.bias, -2.0)
        nn.init.zeros_(self.line.weight)
        nn.init.zeros_(self.line.bias)
        with torch.no_grad():
            self.context.weight.mul_(0.1)
            self.ctx.weight.mul_(0.1)

    def paces(self):
        """How fast the weights of a layer should learn beside the first layers: with many inputs a step of the
        same size changes more. {parameter: times the step size}"""
        slow = [self.squeeze, self.mid, self.score, self.ctx, self.context, self.hex_out, self.global_out, self.pool, self.seen, self.far,
                self.fate, self.owner, self.o_hex, self.o_row, *[b[i] for b in self.tower for i in (0, 2)], *[b[k] for b in self.rows for k in "as"]]
        return {m.weight: 160 / m.weight[0].numel() for m in slow}

    def groups(self, lr, decay):
        """Parameters for the optimizer, each with its pace; what is not a matrix is `free`, it does not decay. `lr` is
        the step size of the first layers."""
        pace, groups = self.paces(), {}
        for p in self.parameters():
            k = pace.get(p, 1.0)
            groups.setdefault((k, p.dim() < 2), []).append(p)
        return [{"params": ps, "lr": lr * k, "pace": k, "free": free, "weight_decay": 0.0 if free else decay / k} for (k, free), ps in groups.items()]

    def body(self, x, count=None):
        """`count`: which actions are whose, from metal.Acts.count; only in training."""
        n, at = len(x), PLANES * CELLS
        quick = count and x.dtype == torch.float16 and self.arch[:2] == (32, 2)  # what the kernels of metal.py are for
        p, numbers = None if quick else whole(x[:, :at]).reshape(n, PLANES, lib.ROWS, lib.COLS), whole(x[:, at : lib.WIDE_ROW])
        flat, xflat = numbers[:, : lib.FLAT], numbers[:, lib.FLAT :]
        own = torch.cat([flat[:, : SEATS * PER].reshape(n, SEATS, PER), xflat[:, NEW : NEW + SEATS * PER_X].reshape(n, SEATS, PER_X)], 2)
        there = own[:, :, :1].contiguous()
        table, legal = torch.cat([flat[:, SEATS * PER :], xflat[:, :NEW]], 1), xflat[:, NEW + SEATS * PER_X :]
        # the map
        h = self.flat(torch.cat([own[:, 0], table, legal], 1))
        if quick:
            parts = [(self.stem, self.stem_bn), *[(b[i], b[i + 1]) for b in self.tower for i in (0, 2)]]
            h = metal.Tower.apply(x, h, [(b.running_mean, b.running_var) for _, b in parts], self.training, torch.is_grad_enabled(),
                                  self.stem_bn.momentum, self.stem_bn.eps,
                                  *[w for c, b in parts for w in (c.weight, b.weight, b.bias)])
        else:
            h = F.relu(self.stem_bn(self.stem(p) + h[:, :, None, None]))
            for c1, b1, c2, b2 in self.tower:
                h = F.relu(h + b2(c2(F.relu(b1(c1(h))))))
        cells = F.relu(self.squeeze_bn(self.squeeze(h))).flatten(1)
        if quick:
            self.acts = metal.Acts(x, lib.WIDE_ROW, lib.NUMS, lib.MOVES, count)
            self.e = self.act(self.acts.numbers)
            found = self.acts.pool(self.e, 0.05)
        else:
            # the actions, [batch, numbers, places]; places without one are masked
            a = whole(x[:, lib.WIDE_ROW :]).reshape(n, lib.NUMS, lib.MOVES)
            name = a[:, lib.NUMS - 2]
            self.acts, self.there = None, name > 0
            self.index = ((name - 1) * 64 + a[:, lib.NUMS - 1]).clamp(min=0).long()
            self.e = each(self.act, a[:, : lib.NUMS - 2])
            z = F.relu(self.e) * self.there[:, None]
            found = torch.cat([z.amax(2), z.sum(2) * 0.05], 1)
        # the players
        t = self.enter(own) + self.seen(F.relu(self.eye(metal.Sight.apply(x, h) if quick else self.view(p, h)))) + self.seat
        t = torch.cat([t[:, :1] + (self.now(torch.cat([legal, cells], 1)) + self.pool(found))[:, None], t[:, 1:]], 1)
        t = self.enter_bn.onto(torch.zeros_like(t), t, self.shared(table), there)
        for b in self.rows:
            all = metal.Crowd.apply(t) if metal.fits(t) else torch.cat([t.sum(1), t.amax(1)], 1)
            t = b["n"].onto(t, b["a"](t), b["s"](all), there)
        return p, h, t, own, table

    def choice(self, h, me):
        """From the row of the player who decides: a number for every move, and one more for every legal action."""
        policy = torch.cat([self.hex_out(F.relu(h + self.context(me)[:, :, None, None])).flatten(1), self.global_out(me)], 1)
        if self.acts:
            z = self.acts.lift(self.e, self.ctx(me))
            return policy, self.score(z + F.relu(self.mid(z)))[:, 0]
        z = F.relu(self.e + self.ctx(me)[:, :, None])
        z = z + F.relu(each(self.mid, z))
        return policy, each(self.score, z)[:, 0] * self.there

    def heads(self, h, t, own, table):
        policy, s = self.choice(h, t[:, 0])
        policy = self.acts.spread(policy, s) if self.acts else policy.scatter_add(1, self.index, s.to(policy.dtype))
        return policy, self.fate(F.relu(self.far(t))) + self.line(torch.cat([own, own * table[:, None, LEFT : LEFT + 1]], 2))

    def forward(self, x):
        _, h, t, own, table = self.body(x)
        policy, y = self.heads(h, t, own, table)
        return policy, y[:, :, :TOLD].transpose(1, 2).flatten(1)

    def train_forward(self, x, count=None):
        self.view.told = True
        p, h, t, own, table = self.body(x, count)
        self.view.told = False
        policy, y = self.heads(h, t, own, table)
        turn = lambda i, j: y[:, :, i:j].transpose(1, 2).flatten(1)
        q = slice(None, None, self.every)
        parts = turn(0, 3), torch.cat([y[:, :, 3:7].flatten(1), turn(7, 10)], 1), turn(10, 13)
        if p is None:
            occ = metal.Owners.apply(x, self.every, each(self.o_hex, h[q].flatten(2)), self.o_row(t[q]), self.o_mark.weight, self.owner.weight, self.owner.bias)
            return policy, parts[0], occ, *parts[1:]
        n = len(p[q])
        k = each(self.o_hex, h[q].flatten(2))[:, None] + each(self.o_mark, self.view.marks[q].flatten(0, 1)).reshape(n, SEATS, -1, CELLS) + self.o_row(t[q])[..., None]
        occ = each(self.owner, F.relu(k).flatten(0, 1)).reshape(n, SEATS, lib.ROWS, lib.COLS)
        occ = occ * p[q, :1] - 9.0 * (1 - p[q, :1])
        return policy, parts[0], occ, *parts[1:]

    def folded(self):
        """All weights in the order of engine/src/gpu.m, norms folded in. Matrices are stored as [in, out],
        convolutions and the layers for the actions as [out, in]."""
        out = []
        add = lambda *t: out.extend(t)

        def scale(b):
            s = b.weight / torch.sqrt(b.running_var + b.eps)
            return s, b.bias - b.running_mean * s

        def conv(m, b):
            s, c = scale(b)
            add(m.weight * s[:, None, None, None], c)

        turned = lambda m, s=None: (m.weight if s is None else m.weight * s[:, None]).T
        s, c = scale(self.stem_bn)
        add(self.stem.weight * s[:, None, None, None], c)
        # of the flat numbers the map sees those of the player who decides, the shared ones, and what is legal
        first = lib.FLAT + NEW
        w = torch.zeros(lib.FLAT + lib.XFLAT, len(s), device=s.device)
        w[: PER], w[first : first + PER_X] = turned(self.flat, s)[:PER], turned(self.flat, s)[PER:OWN]
        w[SEATS * PER : first] = turned(self.flat, s)[OWN : OWN + SHARED]
        w[first + SEATS * PER_X :] = turned(self.flat, s)[OWN + SHARED :]
        add(w, torch.zeros_like(c))
        for c1, b1, c2, b2 in self.tower:
            conv(c1, b1)
            conv(c2, b2)
        conv(self.squeeze, self.squeeze_bn)
        enter, k = self.act.weight.clone(), lib.KINDS_AT
        # places without an action are all zeros and must stay without effect:
        # what is added to every action goes to the numbers of which one is 1
        enter[:, k : k + KINDS] += self.act.bias[:, None]
        add(enter)
        s, c = scale(self.enter_bn)
        add(turned(self.pool, s), turned(self.now, s), turned(self.enter, s), turned(self.shared, s))
        add(turned(self.eye), self.eye.bias, turned(self.seen, s), self.seat * s + c)
        for b in self.rows:
            s, c = scale(b["n"])
            add(turned(b["a"], s), turned(b["s"], s), c)
        add(turned(self.context), self.context.bias, self.hex_out.weight, self.hex_out.bias, turned(self.global_out), self.global_out.bias)
        add(turned(self.far), self.far.bias, turned(self.fate)[:, :TOLD], self.fate.bias[:TOLD], turned(self.line)[:, :TOLD], self.line.bias[:TOLD])
        add(turned(self.ctx), self.ctx.bias, self.mid.weight, self.mid.bias, self.score.weight, self.score.bias)
        return torch.cat([t.detach().float().cpu().contiguous().flatten() for t in out]).numpy()

    def export(self, path):
        w, o = self.folded().astype("<f4"), self.opts
        head = struct.pack("<I16i", MAGIC, *self.arch, PLANES, lib.FLAT + lib.XFLAT, o["acts"], 1, 0, o["eye"], o["far"], o["told"], EXP, ROWS, w.size)
        tmp = str(path) + ".tmp"
        with open(tmp, "wb") as f:
            f.write(head)
            f.write(w.tobytes())
        os.replace(tmp, path)
