"""Expected numbers for the tests of the CPU path (engine/src/serve/bga).

    python -m aoi.cpu_reference

The same made-up weights and inputs as in those tests, run in PyTorch with
double precision. To be run again when the sizes of the network change.
"""

import numpy as np
import torch

from . import lib
from .model import Net
from .model2 import NEW, PER, PER_X, Net2
from .model3 import Net3, Norm


def place(net, w):
    """Give `net` the weights `w`, which are in the order of its export."""
    bns = {n for n, m in net.named_modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, Norm))}
    at, total = {}, 0
    with torch.no_grad():
        for n in bns:  # they do nothing but add their bias
            m = net.get_submodule(n)
            m.running_mean.zero_(), m.running_var.fill_(1.0 - m.eps), m.weight.fill_(1.0), m.bias.zero_()
        for name, p in net.named_parameters():
            if name.rsplit(".", 1)[0] in bns and name.endswith("weight"):
                continue
            # these two are added to others in the export
            if name in ("moves.enter.bias", "seat.enter_bn.bias", "act.bias", "enter_bn.bias"):
                p.zero_()
                continue
            at[name] = total
            p.copy_(torch.arange(total + 1, total + 1 + p.numel(), dtype=p.dtype).view_as(p))
            total += p.numel()
        order = net.eval().folded().round().astype(np.int64)
        assert len(order) == len(w) and total < 1 << 24
        flat = np.zeros(total + 1)
        flat[order] = w
        free = np.flatnonzero(order == 0)  # a bias of the stem that is always 0 in an export, and what model3.py does not look at
        for name, i in at.items():
            p = net.get_parameter(name)
            p.copy_(torch.from_numpy(flat[i + 1 : i + 1 + p.numel()]).view_as(p))
        if w[free].any():
            net.stem_bn.bias += torch.from_numpy(w[free])
    return net


def show(rows, digits):
    for r in rows:
        print("            [" + ", ".join(f"{x:.{digits}f}" for x in r) + "],")


def made_up(net):
    """Weights and three rows for the network of model2.py or model3.py, as in cpu_parity.rs."""
    n = len(net.folded())
    w = np.array([(((i + 7) * (i + 29) * 13 % 251) - 125.0) / 1024.0 for i in range(n)])
    first = 3 * (lib.PLANES + lib.XPLANES) * 9 + 3 + 3 * (lib.FLAT + lib.XFLAT)  # the bias of the flat part of the stem
    w[first : first + 3] = 0.0
    if isinstance(net, Net3):  # the map only sees the numbers of the player who decides
        flat = first - 3 * (lib.FLAT + lib.XFLAT)
        for at, size in ((0, PER), (lib.FLAT + NEW, PER_X)):
            w[flat + 3 * (at + size) : flat + 3 * (at + lib.SEATS * size)] = 0.0
    net = place(net, w)
    row = lib.WIDE_ROW + lib.NUMS * lib.MOVES
    x = np.array([(((i + 17) * (i + 31) * 19 % 257) - 128.0) / 512.0 for i in range(3 * row)]).astype(np.float16).reshape(3, row)
    shown, kinds, counts = lib.NUMS - 2, lib.KINDS_AT, [3, 17, lib.MOVES]
    for r, k in enumerate(counts):
        a = x[r, lib.WIDE_ROW :].reshape(lib.NUMS, lib.MOVES)
        a[:, k:] = 0
        a[kinds : kinds + 18] = 0
        a[shown:] = 0
        for j in range(k):
            a[kinds + (3 * r + j) % 18, j] = 1
            a[shown, j], a[shown + 1, j] = 1 + j // 64, j % 64
    return net, torch.from_numpy(x.astype(np.float64)), counts, n, first


def main():
    torch.set_default_dtype(torch.float64)
    net = Net(3, 1, 2, 5, 2)
    n = len(net.folded())
    net = place(net, np.array([(((i + 7) * 29 % 101) - 50.0) / 1024.0 for i in range(n)]))
    size = lib.PLANES * lib.CELLS + lib.FLAT
    x = np.array([(((i + 13) * 17 % 71) - 35.0) / 128.0 for i in range(3 * size)]).astype(np.float16)
    p, v = net(torch.from_numpy(x.reshape(3, size).astype(np.float64)))
    out = torch.cat([p, v], 1).detach().numpy()
    print(f"cpu.rs, {n} weights")
    show(out[:, [0, 17, 253, 1988, 1989, 2005, lib.POLICY + lib.VALUES - 15, lib.POLICY + lib.VALUES - 1]], 6)

    net, x, counts, n, first = made_up(Net2((3, 1, 2, 11, 2), acts=7, pool=1, seats=6, seat_layers=2))
    h, t = net.body(x)
    p = Net.heads(net, h, t)[0].detach().numpy()
    v, s = net.heads(h, t)[1].detach().numpy(), net.moves.score(t).detach().numpy()
    print(f"cpu_parity.rs, {n} weights, zeros from {first}")
    show([np.concatenate([p[r, [0, 17, 253, 1988, 1989, 2005, lib.POLICY - 1]], v[r], s[r, [0, 1, k - 1]]])
          for r, k in enumerate(counts)], 7)

    net, x, counts, n, first = made_up(Net3(d=11, deep=2, c=3, blocks=1, squeeze=2, acts=7, eye=6, far=5))
    _, h, t, own, table = net.body(x)
    p, s = (a.detach().numpy() for a in net.choice(h, t[:, 0]))
    v = net(x)[1].detach().numpy()
    print(f"cpu_parity.rs, a row for each player, {n} weights")
    show([np.concatenate([p[r, [0, 17, 253, 1988, 1989, 2005, lib.POLICY - 1]], v[r], s[r, [0, 1, k - 1]]])
          for r, k in enumerate(counts)], 7)


if __name__ == "__main__":
    main()
