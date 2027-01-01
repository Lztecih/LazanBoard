"""aoi/metal.py against the same thing written with PyTorch's own operations."""
import copy
import unittest

import torch
import torch.nn.functional as F

from aoi import lib, metal
from aoi.model import WEIGHTS, upload, widen
from aoi.model2 import losses2
from aoi.model3 import Net3, Norm


@unittest.skipUnless(torch.backends.mps.is_available(), "only on Apple's chip")
class Metal(unittest.TestCase):
    def test_end_of_a_layer(self):
        torch.manual_seed(1)
        rand = lambda *s: torch.randn(*s, device="mps")
        there = (torch.rand(300, 5, 1, device="mps") > 0.3).float()
        a, s, before, grad = rand(300, 5, 64) + 0.7, rand(300, 64) * 0.5, rand(300, 5, 64), rand(300, 5, 64)
        a[:, :, 0] = 30 + 0.01 * a[:, :, 0]  # hardly any variance around a large mean
        one = Norm(64, 0.2).to("mps")
        with torch.no_grad():
            one.weight += rand(64) * 0.1
            one.bias += rand(64) * 0.1
            one.running_mean[0] = 30
        two, out = copy.deepcopy(one), []
        for m, f in ((one, lambda m, *x: x[2] + F.relu(m(x[0] + x[1][:, None], there)) * there), (two, lambda m, *x: m.onto(x[2], x[0], x[1], there))):
            x = [v.clone().requires_grad_() for v in (a, s, before)]
            y = f(m, *x)
            out.append([y, *torch.autograd.grad(y, x + [m.weight, m.bias], grad), m.running_mean, m.running_var])
        for x, y in zip(*out):
            self.assertLess(((x - y).norm() / x.norm()).item(), 1e-4)

    def batch(self, n):
        """Made-up rows with all that the network relies on: marks on the map, players who are there, actions side by side."""
        rand = lambda *s: torch.rand(*s)
        x = torch.zeros(n, lib.WIDE_INPUTS)
        marks = lib.WIDE_ROW - lib.FLAT - lib.XFLAT
        x[:, :marks] = (rand(n, marks) < 0.08).float() * (0.25 + (rand(n, marks) * 4).floor() / 4)
        x[:, : lib.CELLS] = (rand(n, lib.CELLS) < 0.75).float()  # land
        for k in (4, 5, *range(8, 16), *range(16, 21), 28, *range(31, 36)):  # home, houses, reach: yes or no
            x[:, k * lib.CELLS : (k + 1) * lib.CELLS] = (rand(n, lib.CELLS) < 0.15).float()
        x[:, marks : lib.WIDE_ROW] = (rand(n, lib.WIDE_ROW - marks) < 0.2).float() * rand(n, lib.WIDE_ROW - marks)
        here = 2 + (rand(n) * 4).long()
        for q in range(5):
            x[:, marks + q * 219] = (q < here).float()
        a = (rand(n, lib.NUMS, lib.MOVES) < 0.2).float() * rand(n, lib.NUMS, lib.MOVES)
        many = 1 + (rand(n) * (lib.MOVES - 9)).long()
        policy, mask = torch.zeros(n, lib.POLICY), torch.zeros(n, lib.POLICY, dtype=torch.uint8)
        for i in range(n):
            at = torch.randperm(lib.POLICY)[: many[i]]  # what each action is
            a[i, lib.NUMS - 2, : many[i]], a[i, lib.NUMS - 1, : many[i]] = (at // 64 + 1).float(), (at % 64).float()
            a[i, :, many[i] :] = 0
            mask[i, at] = 1
            policy[i, at] = torch.softmax(3 * torch.randn(len(at)), 0) * (rand(len(at)) < 0.7)
        x[:, lib.WIDE_ROW :] = a.flatten(1)
        target = rand(n, lib.WIDE_TARGETS)
        target[:, 20] = (rand(n) * 5).floor()
        b = {"x": x.half(), "policy": policy.half(), "mask": mask, "target": target, "occ": (rand(n, 5, lib.ROWS, lib.COLS) < 0.1).byte()}
        return {k: v.numpy() for k, v in b.items()}

    def test_a_step_of_the_network(self):
        """The map, the players' view, the actions, the owners and the lesson."""
        torch.manual_seed(3)
        rows, one = self.batch(300), Net3(d=64, deep=2, acts=32, eye=32, far=32, told=5).to("mps")
        with torch.no_grad():
            for p in one.parameters():
                p += 0.02 * torch.randn_like(p)
        two, weights = copy.deepcopy(one), {**WEIGHTS, "side": 0.1, "every": 4}
        for training in (True, True, False):  # the second time in memory that was used before
            out = []
            for net, quick in ((one, False), (two, True)):
                net.train(training)
                b = widen(upload(rows, "mps", quick), not quick)
                y = net.train_forward(b["x"], *([b["acts"]] if quick else []))
                self.assertEqual(net.acts is not None, quick)
                total, parts = losses2(y, b, weights)
                if training:
                    net.zero_grad()
                    total.backward()
                out.append({**{f"answer {i}": v for i, v in enumerate(y)}, **parts, **{k: p.grad for k, p in net.named_parameters()}, **dict(net.named_buffers())})
            for k, v in out[0].items():
                if v is not None and v.dtype.is_floating_point:
                    # a number that is 0 but for the rounding may be on the other side of it: one of them can be 3e-3 of a gradient
                    self.assertLess(((v - out[1][k]).norm() / v.norm().clamp(min=1e-6)).item(), 1e-2, k)
            with torch.no_grad():
                self.assertLess((one.train(training).train_forward(b["x"].float())[0] - two.train(training).train_forward(b["x"], b["acts"])[0]).abs().max().item(), 1e-3)

    def test_steps(self):
        torch.manual_seed(2)
        net = torch.nn.Sequential(torch.nn.Linear(9, 16, bias=False), torch.nn.BatchNorm1d(16), torch.nn.ReLU(), torch.nn.Linear(16, 3)).to("mps")
        nets = [net, copy.deepcopy(net)]
        mean = [copy.deepcopy(n) for n in nets]
        opts = [torch.optim.AdamW([{"params": [p for p in n.parameters() if p.dim() > 1], "weight_decay": 0.1, "lr": 0.02},
                                   {"params": [p for p in n.parameters() if p.dim() < 2], "weight_decay": 0.0}], lr=0.01, betas=(0.9, 0.98)) for n in nets]
        flat = None
        for i in range(12):
            x, y = torch.randn(64, 9, device="mps") * 3, torch.randn(64, 3, device="mps")
            for k in (0, 1):
                if k and i == 4:  # what was learnt before must not be lost
                    flat = metal.Adam(nets[1], mean[1], opts[1])
                loss = 10 * F.mse_loss(nets[k](x), y)
                if k and flat:
                    flat.zero()
                    loss.backward()
                    flat.step(2.0, 0.9)
                    continue
                opts[k].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(nets[k].parameters(), 2.0)
                opts[k].step()
                with torch.no_grad():
                    for e, n in [*zip(mean[k].parameters(), nets[k].parameters()), *zip(mean[k].buffers(), nets[k].buffers())]:
                        e.lerp_(n, 0.1) if e.dtype.is_floating_point else e.copy_(n)
        for one, two in (nets, mean):
            for (k, x), y in zip(one.state_dict().items(), two.state_dict().values()):
                self.assertLess((x - y).abs().max().item(), 2e-5, k)
        a, b = (o.state_dict() for o in opts)
        for i in a["state"]:
            for k in a["state"][i]:
                self.assertLess((a["state"][i][k] - b["state"][i][k]).abs().max().item(), 1e-4, k)


if __name__ == "__main__":
    unittest.main()
