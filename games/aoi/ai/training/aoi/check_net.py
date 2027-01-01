"""Does the engine compute the same network as PyTorch?

python -m aoi.check_net games.aog [state.pt]

Tries networks of model2.py and model3.py in several shapes, or the one of a
saved state. AOI_ANE=1: on the Neural Engine instead of the GPU, AOI_CPU=1: on
the processor. Files of the first kind (model.py) are only read as they were
before the expansion, so new ones of it are not tried.
"""

import sys
import tempfile

import numpy as np
import torch

from . import lib
from .model import WEIGHTS, Net, prepare
from .model2 import Net2, losses2
from .model3 import Net3

# not with "gate": its products can get too large for half precision
TOLD = 5  # with all the inputs there are
WIDE = ({}, {"acts": 32, "seats": 32, "seat_layers": 1}, {"pool": 0})
SMALL = {"d": 256, "deep": 2, "blocks": 1, "squeeze": 8, "acts": 32, "eye": 64, "far": 96}
# the kernels of rows.metal are for 32 channels, MPSGraph takes any number
ROWS = ({}, SMALL, {**SMALL, "c": 48})


def trained(net, rows):
    """A few steps, so that batch norm statistics and all heads are alive."""
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    for s in range(40):
        b = prepare(rows.sample(512, s, 1.0, 1.0), "mps")
        total, _ = losses2(net.train_forward(b["x"]), b, {**WEIGHTS, "every": getattr(net, "every", 1)})
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    return net


def compare(name, net, rows):
    net.eval()
    b = rows.sample(256, 999, 1.0, 1.0)
    with torch.no_grad():
        p, v = net(torch.from_numpy(b["x"]).to("mps").float())
    p, v = p.cpu(), v.cpu()
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        net.export(f.name)
        got = torch.from_numpy(lib.net_run(f.name, b["x"]).astype(np.float32))
    q, w, more = got.split([lib.POLICY, lib.VALUES, got.shape[1] - lib.POLICY - lib.VALUES], 1)
    if more.shape[1]:  # what the engine adds to the logits of the legal actions itself
        named = getattr(net, "moves", net)
        q = q.scatter_add(1, named.index.cpu(), more * named.there.cpu())
    legal = torch.from_numpy(b["mask"]) > 0
    dp, dv = (p - q).abs()[legal], (v - w).abs()
    print(f"{name}: largest logit {p[legal].abs().max():.1f}, policy differs by {dp.mean():.5f}, at most {dp.max():.4f}, "
          f"values by {dv.mean():.5f}, at most {dv.max():.4f}")
    # half precision knows large logits only roughly
    return dp.max().item() / (0.1 + p[legal].abs().max().item() / 100)


def main():
    narrow, wide = lib.Replay(), lib.Replay(wide=True)
    narrow.load(sys.argv[1])
    wide.load(sys.argv[1])
    worst = 0.0
    if len(sys.argv) > 2:
        s = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
        rows = "eye" in s.get("opts", {})
        net = Net3(**s["opts"]) if rows else Net2(tuple(s["arch"]), **s["opts"]) if s.get("opts") else Net(*s["arch"])
        if s.get("opts"):
            lib.tell(s["opts"].get("told", 0))  # or the newer inputs stay 0
        net.load_state_dict(s["ema"])
        worst = compare(sys.argv[2], net.to("mps"), wide if s.get("opts") else narrow)
    else:
        lib.tell(TOLD)
        for opts in WIDE:
            torch.manual_seed(0)
            worst = max(worst, compare(opts, trained(Net2(**opts, told=TOLD).to("mps"), wide), wide))
        for opts in ROWS:
            torch.manual_seed(0)
            worst = max(worst, compare(("rows", opts), trained(Net3(**opts).to("mps"), wide), wide))
    if worst > 1:
        raise SystemExit("too much")


if __name__ == "__main__":
    main()
