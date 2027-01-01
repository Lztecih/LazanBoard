"""Give a network that has learnt before some of the inputs came places for them.

    python -m aoi.expand OLD.pt NEW.pt [NET.bin]

Before "Future & Past" its pieces were missing. What the network says about
games without the expansion stays as it is: there the new inputs are 0 and the
new actions are never legal. For a new tile, faction or action it starts from
the mean of what it knows about the old ones of the same kind. Before version 3
of the inputs it was not told what engine/src/ahead.rs works out: these places
start at 0, so that it says at first what it said before. In both cases the
optimiser's memory of the old weights is kept, so the training can go on where
it was. The third name is for the exported average.
"""

import sys

import torch

from . import lib
from .model2 import LAYOUT, NEW, PER, Net2

BIG = 4.0  # engine/src/more.rs: the new numbers are this much larger
BASE_X = lib.BASE_PLAYER
PER_X = (lib.XFLAT - NEW - lib.GLOBAL_OUT - lib.HEX_OUT) // lib.SEATS
LEGAL = NEW + lib.SEATS * PER_X  # where the legal actions off the map start
G = lib.GLOBAL_OUT - lib.BASE_GLOBAL
MORE = 2  # numbers of an action: Lock Breakers and projections, before its kind
KINDS = lib.KINDS_AT


def span(a, n):
    return list(range(a, a + n))


# where the old flat numbers of relate.rs are now, and those of an action
FLAT = [NEW + k * PER_X + j for k in range(lib.SEATS) for j in range(BASE_X)]
FLAT += span(LEGAL, lib.BASE_GLOBAL) + span(LEGAL + lib.GLOBAL_OUT, lib.HEX_OUT)
ACTION = span(0, KINDS - MORE) + span(KINDS, 18)
SHARED = lib.FLAT - lib.SEATS * PER

# tensor: dimension, new size, new place of every old column or row
RULES = {
    "stem_x.weight": (1, lib.XPLANES, span(0, lib.XPLANES - lib.NEW_PLANES)),
    "stem_flat_x.weight": (1, lib.XFLAT, FLAT),
    "inp_x.weight": (1, lib.XFLAT, FLAT),
    "moves.enter.weight": (1, lib.NUMS - 2, ACTION),
    "seat.enter.weight": (1, PER + PER_X, span(0, PER + BASE_X)),
    "seat.shared.weight": (1, SHARED + NEW, span(0, SHARED)),
    "global_out.weight": (0, lib.GLOBAL_OUT, span(0, lib.BASE_GLOBAL)),
    "global_out.bias": (0, lib.GLOBAL_OUT, span(0, lib.BASE_GLOBAL)),
}

# the same for a network that knows the expansion, but not what ahead.rs tells
KNOWN = PER_X - lib.TIME
SEEN = span(0, NEW) + [NEW + k * PER_X + j for k in range(lib.SEATS) for j in range(KNOWN)] + span(LEGAL, lib.GLOBAL_OUT + lib.HEX_OUT)
TIMELESS = {
    "stem_flat_x.weight": (1, lib.XFLAT, SEEN),
    "inp_x.weight": (1, lib.XFLAT, SEEN),
    "moves.enter.weight": (1, lib.NUMS - 2, span(0, KINDS + 18)),
    "seat.enter.weight": (1, PER + PER_X, span(0, PER + KNOWN)),
}


def widen(name, t, rules=RULES):
    """Weights and both moments alike; new places are 0."""
    if name not in rules:
        return t.clone()
    dim, size, places = rules[name]
    if t.shape[dim] != len(places):
        raise SystemExit(f"{name} has {t.shape[dim]} columns, not {len(places)}: this is not a network of that age")
    shape = list(t.shape)
    shape[dim] = size
    return torch.zeros(shape, dtype=t.dtype).index_copy_(dim, torch.tensor(places), t)


def each(new, n, old, m, step=1):
    """`n` new groups of `step` numbers, each the mean of `m` old groups."""
    return [(new + i * step + j, [old + k * step + j for k in range(m)]) for i in range(n) for j in range(step)]


# new number: the old ones it starts from. For everybody (places in encode.rs
# behind the players), for each player, and for the actions off the map
FOR_ALL = (
    each(1, 3, 108, 18, 7)  # innovations on offer
    + each(22, 5, 234, 12, 9)  # competencies
    + each(67, 3, 342, 16)  # Palaces
    + each(70, 3, 359, 10) + each(73, 3, 369, 10)  # bonus tiles and their coins
    + each(76, 1, 379, 7)  # city tile
    + each(77, 3, 96, 6) + each(80, 3, 102, 6)  # book actions
    + each(83, 6, 413, 12)  # factions, and the sets of the draft
    + [e for c in range(7) for e in each(89 + 9 * c, 6, 425 + 22 * c, 12) + each(95 + 9 * c, 3, 437 + 22 * c, 10)]
    + [(152, [603]), (153, [600]), (159, [669]), (160, [666])]  # what is asked, like a building or competency
    + each(166, 3, 684, 18) + each(169, 3, 702, 6) + each(172, 3, 708, 10)  # what is being paid for
)
FOR_PLAYER = (
    each(0, 6, 101, 12) + each(6, 3, 120, 16) + each(9, 3, 138, 10) + each(12, 5, 148, 12) + each(21, 3, 160, 18) + each(24, 1, 84, 7)
)
FOR_ACTION = (
    each(167, 3, 2, 18) + each(170, 3, 38, 6) + each(173, 1, 44, 15) + each(174, 3, 60, 10) + each(177, 5, 109, 12)
    + each(182, 4, 109, 12) + each(186, 3, 121, 16) + each(189, 6, 138, 12) + each(195, 3, 157, 10) + each(198, 1, 102, 7)
    + [(59, [44, 45, 46])]  # the action of the third new bonus tile has the number that was free
)


def start(w, unused):
    """Start values of the new places; only what is 0 or never legal without the expansion changes."""
    for name, columns in unused.items():
        w[name][:, columns] = 0  # never seen so far, still as at random
    at = {"seat.shared.weight": 0, "stem_flat.weight": lib.SEATS * PER, "inp.weight": lib.SEATS * PER}
    to = {"seat.shared.weight": ("seat.shared.weight", SHARED), "stem_flat.weight": ("stem_flat_x.weight", 0),
          "inp.weight": ("inp_x.weight", 0)}
    for n, first in at.items():
        name, place = to[n]
        for new, old in FOR_ALL:
            w[name][:, place + new] = w[n][:, [first + o for o in old]].mean(1) / BIG
    for new, old in FOR_PLAYER:
        w["seat.enter.weight"][:, PER + BASE_X + new] = w["seat.enter.weight"][:, old].mean(1) / BIG
        for k in range(lib.SEATS):
            for n, m in (("stem_flat_x.weight", "stem_flat.weight"), ("inp_x.weight", "inp.weight")):
                w[n][:, NEW + k * PER_X + BASE_X + new] = w[m][:, [PER * k + o for o in old]].mean(1) / BIG
    for new, old in FOR_ACTION:
        for n in ("stem_flat_x.weight", "inp_x.weight"):
            # the free number was a plain flag before
            w[n][:, LEGAL + new] = w[n][:, [LEGAL + o for o in old]].mean(1) / (BIG if new >= lib.BASE_GLOBAL else 1.0)
        for n in ("global_out.weight", "global_out.bias"):
            w[n][new] = w[n][old].mean(0)
    return w


def convert(s):
    """A whole state.pt."""
    layout = s.get("layout", 0)
    if layout == LAYOUT:
        raise SystemExit("it has the new places already")
    names = [k for k in s["net"] if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    rules = TIMELESS if layout == 1 else RULES
    # inputs that were never anything but 0: the optimiser has seen no slope there
    unused = {}
    for i, x in s["opt"]["state"].items():
        if layout == 0 and names[i] in ("seat.shared.weight", "stem_flat.weight", "inp.weight"):
            unused[names[i]] = [c for c in range(x["exp_avg_sq"].shape[1]) if not x["exp_avg_sq"][:, c].any()]
    out = {**s, "layout": LAYOUT}
    for part in ("net", "ema"):
        out[part] = {k: widen(k, v, rules) for k, v in s[part].items()}
        if layout == 0:
            start(out[part], unused)
    state = {i: {**x, **{e: widen(names[i], x[e], rules) for e in ("exp_avg", "exp_avg_sq")}} for i, x in s["opt"]["state"].items()}
    out["opt"] = {**s["opt"], "state": state}
    return out, unused


def main():
    s = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    out, unused = convert(s)
    lib.tell(out["opts"].get("told", 0))
    net = Net2(tuple(out["arch"]), **out["opts"])
    net.load_state_dict(out["net"])
    opt = torch.optim.AdamW(net.parameters())
    opt.load_state_dict(out["opt"])
    torch.save(out, sys.argv[2])
    net.load_state_dict(out["ema"])
    if len(sys.argv) > 3:
        net.eval()
        net.export(sys.argv[3])
    print(f"{out['samples'] / 1e6:.2f}M positions, {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M weights; never used:",
          {k: len(v) for k, v in unused.items()})


if __name__ == "__main__":
    main()
