"""The learning half of AlphaZero: python -m aoi.train --dir runs/main

Watches the run directory for games written by `aoi selfplay`, trains on a
sliding window of them and publishes new weights to <dir>/net.bin, which the
self-play program picks up by itself. Everything is saved in <dir>/state.pt,
so the run can be stopped at any time and continued. Settings can be changed
while it runs by writing them into <dir>/options.json, for example
{"lr": 3e-4, "share": 0.2, "window_share": 0.15}.
"""

import argparse
import copy
import json
import math
import os
import random
import struct
import time
from pathlib import Path

import torch

from . import lib, metal
from .model import WEIGHTS, Net, losses, upload, widen
from .model2 import LAYOUT, Net2, losses2, new_places
from .model3 import Net3


def log(run, **kv):
    kv = {"time": round(time.time()), **{k: round(v, 5) if isinstance(v, float) else v for k, v in kv.items()}}
    with open(run / "train.jsonl", "a") as f:
        f.write(json.dumps(kv) + "\n")
    print(json.dumps(kv), flush=True)


class Gate:
    """Turns on the GPU. Running at the same time as self-play, training is
    several times slower than alone, so it takes the GPU for itself every now
    and then: while the time in this file (milliseconds since 1970) has not
    come, self-play holds its work back (Gate in engine/src/play.rs). The
    server for games against people asks for the GPU in the same way."""

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        self.release()

    def wait(self):
        """Until nobody plays against the AI, or it has made up its mind."""
        while struct.unpack("<Q", os.pread(self.fd, 8, 0).ljust(8, b"\0"))[0] > time.time() * 1000:
            time.sleep(0.02)

    def take(self, seconds):
        os.pwrite(self.fd, struct.pack("<Q", int((time.time() + seconds) * 1000)), 0)

    def release(self):
        os.pwrite(self.fd, bytes(8), 0)


def build(arch, opts):
    """The plain network, or with `opts` one that also sees what is certain by
    the rules: that of model3.py if they name its `eye`, or that of model2.py."""
    if "eye" in opts:
        return Net3(**opts)
    return Net2(tuple(arch), **opts) if opts else Net(*arch)


def settle(opt, lr, decay):
    """Step sizes and decay for all groups of parameters, each at its own pace (`groups` in model3.py)."""
    for g in opt.param_groups:
        pace = g.get("pace", 1.0)
        g["lr"] = lr * pace
        g["weight_decay"] = 0.0 if g.get("free") else decay / pace


class Trainer:
    def __init__(self, a):
        self.a = a
        self.run = Path(a.dir)
        (self.run / "data").mkdir(parents=True, exist_ok=True)
        self.dev = "mps"
        self.tune()
        arch = tuple(map(int, a.arch.split(",")))
        opts = {k: int(v) for k, v in (x.split("=") for x in a.wide.split(",") if x)}
        if opts:
            opts.setdefault("told", a.told)
        state = self.run / "state.pt"
        saved = torch.load(state, map_location="cpu", weights_only=True) if state.exists() else None
        if saved and "opts" in saved:
            opts, arch = saved["opts"], tuple(saved["arch"])  # the shape comes with the state
            if a.told > opts.get("told", 0):
                print(f"version {a.told} of the inputs from now on, not {opts.get('told', 0)}", flush=True)
                opts = {**opts, "told": a.told}
            if saved.get("layout") != LAYOUT:
                raise SystemExit(f"{state} has no places for some of the inputs: python -m aoi.expand {state} NEW.pt")
        self.wide = bool(opts)
        if self.wide:
            lib.tell(opts.get("told", 0))
        self.losses = losses2 if self.wide else losses
        self.net = build(arch, opts).to(self.dev)
        self.opt = self.new_opt()
        self.step = 0
        self.samples = 0
        self.produced = 0  # self-play decisions seen so far
        self.credit = a.credit  # training samples we are allowed to spend
        self.counted = ""  # newest self-play file that is part of `produced`
        self.ema = copy.deepcopy(self.net)
        if saved:
            s = saved
            if tuple(s["arch"]) != arch:
                raise SystemExit(f"{state} holds a network of shape {s['arch']}, not {arch}")
            self.net.load_state_dict(s["net"])
            self.ema.load_state_dict(s["ema"])
            self.opt.load_state_dict(s["opt"])
            settle(self.opt, a.lr, a.decay)  # the command line wins over the saved value
            self.counted = s.get("counted", max((p.name for p in (self.run / "data").glob("*.aog")), default=""))
            self.step, self.samples = s["step"], s["samples"]
            self.produced, self.credit = s["produced"], s["credit"]
        elif a.start:
            s = torch.load(a.start, map_location="cpu", weights_only=True)
            self.net.load_state_dict(s["ema"])
            self.ema.load_state_dict(s["ema"])
        for p in self.ema.parameters():
            p.requires_grad_(False)
        # places that came later may learn faster
        self.places = new_places(self.net) if isinstance(self.net, Net2) else []
        self.replay = lib.Replay(a.lam, a.threads, self.wide)
        self.past = None  # older games, see old_games()
        self.light, self.last_light = None, -1  # see light_games()
        self.people, self.met = None, None  # see people_games()
        self.own = 1.0  # share of every batch that comes from the window
        self.seen = set()
        self.sums, self.count, self.busy = {}, 0, 0.0
        self.flat = None  # does the steps of `opt` in one go, see metal.py
        self.fresh = {}  # losses on new games, see unseen()
        self.gate = Gate(self.run / "gpu")

    def weights(self):
        a = self.a
        return {**WEIGHTS, "quick": a.quick, "side": a.side, "win": WEIGHTS["win"] * a.win, "place": WEIGHTS["place"] * a.place, "points": WEIGHTS["points"] * a.points,
                "every": getattr(self.net, "every", 1)}

    def new_opt(self):
        a = self.a
        groups = self.net.groups(a.lr, a.decay) if isinstance(self.net, Net3) else self.net.parameters()
        return torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.decay, betas=(0.9, 0.99))

    # ---- data ----
    def new_files(self):
        have = {p.name for p in (self.run / "data").glob("*.aog")}
        return sorted(have - self.seen)

    def load_window(self):
        """After a restart: the newest files that fill the window."""
        files = self.new_files()
        keep, size = [], 0
        for name in reversed(files):
            keep.append(name)
            size += (self.run / "data" / name).stat().st_size
            if size > self.a.window_bytes:
                break
        if len(keep) == len(files):
            # older games from elsewhere; only their results are trusted
            for p in sorted(Path().glob(self.a.seed_data)) if self.a.seed_data else []:
                self.replay.load(p, 1.0)
        missed = deep = 0
        for name in reversed(keep):
            before = self.replay.stats()
            self.replay.load(self.run / "data" / name)
            if name > self.counted:  # arrived while the trainer was down
                now = self.replay.stats()
                missed += now["decisions"] - before["decisions"]
                deep += now["full"] - before["full"]
        self.count_in(files, missed, deep)
        self.replay.trim(self.window())
        log(self.run, event="window", files=len(keep), missed=missed, **self.replay.stats())

    def count_in(self, files, decisions, deep):
        """New games allow more training: `ratio` samples per decision, but no
        more than `uses` samples per deep search. Used more often than once or
        twice, the policy targets are learnt by heart and the network gets
        worse for games it has not seen."""
        self.seen.update(files)
        self.counted = max([self.counted, *files])
        self.produced += decisions
        more = decisions * self.a.ratio
        if self.a.uses:
            more = min(more, deep * self.a.uses / max(self.a.full_share, 1e-3))
        self.credit = min(self.credit + more, self.a.credit_max)

    def window(self):
        return int(min(self.a.window_max, max(self.a.window_min, self.a.window_share * self.produced)))

    def poll(self):
        files = self.new_files()
        before = self.replay.stats()
        for name in files:
            self.unseen(name)
            self.replay.load(self.run / "data" / name)
        if files:
            now = self.replay.stats()
            self.count_in(files, now["decisions"] - before["decisions"], now["full"] - before["full"])
            self.replay.trim(self.window())

    def old_games(self):
        """Games from before the window, a few new ones at every call. Their
        moves are those of weaker networks, but what became of a position stays
        true: they teach the forecast of the end, and only that."""
        a = self.a
        window = self.replay.stats()["games"] // 200 + 8  # files of 256 games
        files = sorted(p.name for p in (self.run / "data").glob("*.aog"))[:-window]
        some = random.Random(self.step)
        if self.past is None:
            self.past = lib.Replay(a.lam, 2, self.wide)
            some.shuffle(files)
            files = files[: a.old_files]
        else:
            files = some.sample(files, min(4, len(files)))
        for name in files:
            self.past.load(self.run / "data" / name)
        s = self.past.stats()
        if s["games"] > 256 * a.old_files:
            self.past.trim(s["decisions"] * 256 * a.old_files // s["games"])
        return s["games"] > 0

    def light_games(self):
        """Games in which nobody searched (`Caps::light` in engine/src/play.rs).
        They are played in no time and say as much as the others about what their
        positions were worth: only that is learnt from them. Files that are no
        longer in use are thrown away."""
        if self.light is None:
            self.light = lib.Replay(1.0, self.a.threads, self.wide)
        number = lambda p: int(p.name[:7])
        files = sorted((self.run / "light").glob("*.aog"))
        fill = math.ceil(self.a.light_window / 80_000)  # a file has a little more
        new = [p for p in files[-fill:] if number(p) > self.last_light]
        for p in new:
            self.light.load(p)
            self.last_light = number(p)
        if new:
            self.light.trim(self.a.light_window)
            for p in files[: -2 * fill]:
                p.unlink()

    def people_games(self):
        """Games of people out of <dir>/people.aog, which aoi/logs.py makes from
        logs of Board Game Arena: how they ended, and what strong players chose."""
        path = self.run / "people.aog"
        met = path.stat().st_mtime if path.exists() else None
        if met == self.met:
            return
        self.met = met
        if self.people is None:
            self.people = lib.Replay(1.0, self.a.threads, self.wide)
        before = self.people.stats()["decisions"]
        if met:
            self.people.load(path)
        self.people.trim(self.people.stats()["decisions"] - before)  # the file holds the old ones as well
        log(self.run, event="people", **self.people.stats())

    def beside(self):
        """What is learnt in every batch beside the window, see lib.Feeder."""
        a, more = self.a, []
        if a.light:
            self.light_games()
            more.append((self.light, round(a.batch * a.light), "light"))
        if a.people:
            self.people_games()
            more.append((self.people, round(a.batch * a.people), a.people_what))
        more = [m for m in more if m[0] and m[0].stats()["decisions"]]
        self.own = 1 - sum(m[1] for m in more) / a.batch
        return more

    @staticmethod
    def answers(net, b):
        """What a network says to an uploaded batch, and the batch as the losses need it."""
        quick = isinstance(net, Net3)  # it widens the inputs itself, a part at a time
        b = widen(b, not quick)
        return net.train_forward(b["x"], *([b.get("acts")] if quick else [])), b

    def unseen(self, name):
        """Losses on new games before they are used for training. The losses of
        the training itself also fall when the games are learnt by heart."""
        games = lib.Replay(self.a.lam, 2, self.wide)
        games.load(self.run / "data" / name)
        if games.stats()["full"]:
            seed = len(self.seen)
            rows = [games.sample(1024, seed, share, self.a.mix, self.a.mix_points) for share in (1.0, 0.0)]
            self.ema.eval()
            self.gate.take(2.0)
            with torch.no_grad():
                for b, keys in zip(rows, (("policy", "top1"), ("quick", "win", "vp_mae"))):
                    _, parts = self.losses(*self.answers(self.ema, upload(b, self.dev, True)), self.weights())
                    for k in keys:
                        self.fresh.setdefault("new_" + k, []).append(parts[k].item())
            self.gate.release()
        games.free()

    # ---- learning ----
    # `lam` only counts for games that are loaded afterwards
    LIVE = ("lr", "ratio", "uses", "share", "ema", "mix", "mix_points", "full_share", "quick", "side", "credit_max", "publish",
            "window_min", "window_max", "window_share", "decay", "lam", "win", "place", "points", "aside", "fresh", "boost",
            "old", "old_files", "old_mix", "old_points", "light", "light_window", "people", "people_what", "alone", "slice")

    def tune(self):
        """Take over settings from <dir>/options.json when the file changes."""
        f = self.run / "options.json"
        stamp = f.stat().st_mtime if f.exists() else 0
        if stamp == getattr(self, "tuned", 0):
            return False
        self.tuned = stamp
        try:
            new = {k: type(getattr(self.a, k))(v) for k, v in json.loads(f.read_text()).items() if k in self.LIVE}
        except (OSError, ValueError, TypeError) as e:
            log(self.run, event="options", error=str(e))
            return False
        for k, v in new.items():
            setattr(self.a, k, v)
        if hasattr(self, "opt"):
            self.credit = min(self.credit, self.a.credit_max)
            self.replay.lam = self.a.lam
            settle(self.opt, self.a.lr, self.a.decay)
        log(self.run, event="options", **new)
        return True

    def set_lr(self, lr):
        settle(self.opt, lr, self.a.decay)

    def train_step(self, b, old=None):
        """`old`: more rows, of games whose moves are not to be learnt."""
        self.net.train()
        quick, rows = isinstance(self.net, Net3), len(b["x"])
        if quick and (self.flat is None or self.flat.opt is not self.opt):
            self.flat = metal.Adam(self.net, self.ema, self.opt)
        if old:
            kind = old["target"][:, 20]
            kind[kind < 3] = 0
            kind[kind > 3] = 3
            b = {k: torch.cat([v, old[k]]) for k, v in b.items()}
        total, parts = self.losses(*self.answers(self.net, b), self.weights())
        keep = min(self.a.ema, (2 + self.step) / (11 + self.step))
        if quick:
            self.flat.zero()
            total.backward()
            parts["norm"] = self.flat.step(2.0, keep)
            return self.note(rows, parts)
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
        new = self.places if self.a.boost != 1 else []
        with torch.no_grad():
            was = [p.index_select(dim, at) for p, dim, at in new]
        self.opt.step()
        with torch.no_grad():
            for (p, dim, at), old in zip(new, was):
                p.index_copy_(dim, at, old + self.a.boost * (p.index_select(dim, at) - old))
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), 1 - keep)
            for e, n in zip(self.ema.buffers(), self.net.buffers()):
                if e.dtype.is_floating_point:
                    e.lerp_(n, 1 - keep)
                else:
                    e.copy_(n)
        parts["norm"] = norm
        self.note(rows, parts)

    def note(self, rows, parts):
        self.step += 1
        self.samples += round(rows * self.own * (1 - self.a.aside))
        for k, v in parts.items():
            self.sums[k] = self.sums.get(k, 0) + v.detach()
        self.count += 1

    def report(self, t0):
        if not self.count:
            return
        vals = {k: (v / self.count).item() for k, v in self.sums.items()}
        if not all(math.isfinite(v) for v in vals.values()):
            raise SystemExit(f"training diverged: {vals}")
        s = self.replay.stats()
        log(self.run, event="train", step=self.step, samples=self.samples, produced=self.produced,
            games=s["games"], window=s["decisions"], lr=max(g["lr"] for g in self.opt.param_groups),
            rate=self.count * self.a.batch / (time.time() - t0), step_ms=1000 * self.busy / self.count, **vals,
            **{k: sum(v) / len(v) for k, v in self.fresh.items()})
        self.sums, self.count, self.busy, self.fresh = {}, 0, 0.0, {}

    def publish(self):
        self.ema.eval()
        self.ema.export(self.run / "net.bin")

    def save(self, name="state.pt"):
        tmp = self.run / (name + ".tmp")
        shape = {"arch": self.net.arch, **({"opts": self.net.opts, "layout": LAYOUT} if self.wide else {})}
        torch.save({**shape, "net": self.net.state_dict(), "ema": self.ema.state_dict(),
                    "opt": self.opt.state_dict(), "step": self.step, "samples": self.samples,
                    "produced": self.produced, "credit": self.credit, "counted": self.counted}, tmp)
        os.replace(tmp, self.run / name)

    def snapshot(self):
        d = self.run / "nets"
        d.mkdir(exist_ok=True)
        self.ema.eval()
        self.ema.export(d / f"{self.samples // 1_000_000:06d}M.bin")

    def pretrain(self):
        """Learn from ready-made games before any self-play."""
        a = self.a
        games = lib.Replay(a.lam, a.threads, self.wide)
        for p in sorted(Path().glob(a.boot)):
            games.load(p)
        log(self.run, event="pretrain", steps=a.pretrain, **games.stats())
        window, self.replay = self.replay, games
        feed, t0 = lib.Feeder(games, a.batch, 17, 1.0, 1.0, 1.0), time.time()
        for i in range(a.pretrain):
            x = (i + 1) / a.pretrain
            # up over the first tenth, down to a fiftieth at the end
            self.set_lr(a.pretrain_lr * (10 * x if x < 0.1 else 0.51 + 0.49 * math.cos(math.pi * (x - 0.1) / 0.9)))
            self.train_step(upload(feed.next(), self.dev, True))
            torch.mps.synchronize()
            if (i + 1) % 250 == 0:
                self.report(t0)
                t0 = time.time()
        feed.close()
        self.replay = window
        games.free()
        self.step = self.samples = 0
        self.opt = self.new_opt()
        self.publish()
        self.save()
        self.save("pretrained.pt")
        self.snapshot()

    def loop(self):
        a = self.a
        if self.step == 0 and a.pretrain and not (self.run / "pretrained.pt").exists():
            self.pretrain()
        self.publish()  # self-play can start
        self.load_window()
        feed, past, gate = None, None, self.gate
        t0, last_poll, since, kept = time.time(), 0.0, 0, self.samples // a.snapshot
        released, rest = 0.0, 0.0
        while not (self.run / "stop").exists():
            if time.time() - last_poll > 5:
                last_poll = time.time()
                if self.tune() and feed:
                    feed.close()
                    past and past.close()
                    feed = past = None
                self.poll()
                a.light and self.light_games()
                a.people and self.people_games()
                if feed and len(feed.more) < bool(a.light) + bool(a.people) and len(self.beside()) > len(feed.more):
                    feed.close()  # the first games of a kind have come
                    past and past.close()
                    feed = past = None
            if self.credit < a.slice * a.batch or self.produced < a.wait:
                time.sleep(0.5)
                continue
            if feed is None:
                self.replay.aside(a.aside)
                self.replay.fresh(a.fresh)
                feed = lib.Feeder(self.replay, a.batch, self.step * 1_000_003 + 29, a.full_share, a.mix, a.mix_points, more=self.beside())
                if a.old and (self.past or self.old_games()):
                    self.past.aside(0.0)
                    past = lib.Feeder(self.past, a.old, self.step * 1_000_003 + 31, 0.0, a.old_mix, a.old_points)
            batches = [(upload(feed.next(), self.dev, not past), past and upload(past.next(), self.dev)) for _ in range(a.slice)]
            time.sleep(max(0.0, released + rest - time.time()))  # self-play's turn
            gate.wait()
            if a.alone:
                gate.take(5.0)
            taken = time.time()
            for b in batches:
                self.set_lr(a.lr * min(1.0, (self.step + 1) / 300))
                self.train_step(*b)
                # without this the queue of open work grows and halves the speed
                torch.mps.synchronize()
            if a.alone:
                gate.release()
            released = time.time()
            del b, batches
            self.busy += released - taken
            rest = (released - taken) * (1 / a.share - 1)
            self.credit -= a.slice * a.batch * self.own * (1 - a.aside)  # positions beside the games cost nothing
            since += a.slice
            if since >= a.publish:
                since = 0
                if past:
                    self.old_games()
                self.report(t0)
                t0 = time.time()
                self.publish()
                self.save()
                if self.samples // a.snapshot != kept:
                    kept = self.samples // a.snapshot
                    self.snapshot()
        if feed:
            feed.close()
            past and past.close()
        gate.release()
        self.publish()
        self.save()
        log(self.run, event="stopped", step=self.step)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="runs/main")
    p.add_argument("--arch", default="32,2,4,1024,4")
    p.add_argument("--wide", default="", help="for a new run: use the network of model2.py, for example acts=64,pool=1,seats=64, or that of model3.py, for example eye=128,d=512,deep=4")
    p.add_argument("--told", type=int, default=0, help="go over to this version of the inputs, see lib.tell")
    p.add_argument("--start", default="", help="take the weights of this state file")
    p.add_argument("--boot", default="", help="glob of games to start from")
    p.add_argument("--pretrain", type=int, default=0, help="steps on the boot games before self-play")
    p.add_argument("--pretrain-lr", type=float, default=2e-3)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--decay", type=float, default=1e-3)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--ratio", type=float, default=0.8, help="training samples per self-play decision")
    p.add_argument("--uses", type=float, default=0.0,
                   help="training samples with policy targets per deep search of self-play, at most; 0: no limit")
    p.add_argument("--seed-data", default="", help="glob of older games to fill the window at the start of a run")
    p.add_argument("--credit", type=float, default=0, help="training samples to spend before the first self-play games")
    p.add_argument("--credit-max", type=float, default=4e6)
    p.add_argument("--wait", type=float, default=300_000, help="self-play decisions before learning starts")
    p.add_argument("--full-share", type=float, default=0.35, help="share of samples from full searches only")
    p.add_argument("--quick", type=float, default=1.0, help="weight of the policy targets of quick searches")
    p.add_argument("--side", type=float, default=0.0, help="weight of what deep searches would do beside the games (--taught of self-play)")
    # A miss of the points by one is nothing in the loss beside a move it did not
    # expect: what the network gets wrong by half a point it got wrong for good.
    p.add_argument("--win", type=float, default=1.0, help="times the weight of the share of the win")
    p.add_argument("--place", type=float, default=1.0, help="times the weight of the place")
    p.add_argument("--points", type=float, default=1.0, help="times the weight of the points")
    p.add_argument("--aside", type=float, default=0.0,
                   help="share of the samples that are positions a deep search looked into and the game did not go to")
    # In a simulation of the window 24 % of the deep lessons and 55 % of the quick
    # ones were never used, and 18 % of the deep ones three times or more. With
    # --fresh 4 it is 5, 39 and 0 %. A batch holds fewer deep ones then: --quick .76
    # leaves them their share of the loss (2026-12-30).
    p.add_argument("--fresh", type=int, default=1, help="every row is the least used of so many random ones")
    p.add_argument("--boost", type=float, default=1.0, help="how many times as fast the places learn that only the expansion uses")
    # tried on stored games: as many rows again of old games cost twice the time and
    # the forecast of the end got no better. Again from 442M with a quarter more rows,
    # out of 121,000 old games: the winner's log loss fell by .0004 more in 1,500 steps,
    # the miss of the points rose by .017, since older networks made fewer (2027-01-01)
    p.add_argument("--old", type=int, default=0, help="rows in every step, besides the batch, of older games: they only teach how games end")
    p.add_argument("--old-files", type=int, default=24, help="how many files of older games are in use at a time; one takes about 90 MB")
    p.add_argument("--old-mix", type=float, default=0.2, help="--mix for them")
    p.add_argument("--old-points", type=float, default=0.5, help="--mix-points for them")
    # What the forecast of the end lacks is new results, not more steps. From 270M,
    # 1,000 steps with a quarter of the rows from light games: on unseen games the
    # winner's log loss fell by .0052 instead of .0032 and the miss of the lead by
    # .041 instead of .027 points, the policy was as good. Their final points are
    # lower, so all seats alike are judged .25 points lower (2026-12-30). From 291M:
    # four times as many of these games as before and a mark in their rows (UNSEARCHED
    # in lib.py) gave another .0006, .0065 for the lead and .0094 for the points; twice
    # as many rows a step from them hardly more; the same games in twice as many rows
    # were worse than half of the rows (2026-12-31).
    p.add_argument("--light", type=float, default=0.0, help="share of every batch from games without searches in <dir>/light")
    p.add_argument("--light-window", type=float, default=2e7, help="decisions of them in use at a time")
    p.add_argument("--people", type=float, default=0.0, help="share of every batch from games of people in <dir>/people.aog, see aoi/logs.py")
    p.add_argument("--people-what", default="moves", choices=("ends", "moves"), help="learn only how they ended, or also what strong players chose")
    p.add_argument("--share", type=float, default=0.25, help="share of the GPU time for training")
    p.add_argument("--slice", type=int, default=6, help="training steps in one turn on the GPU")
    p.add_argument("--alone", type=int, default=1, help="1: self-play waits while a turn lasts; 0: both use the GPU at the same time")
    # Results are noisy and there are few of them (one per game), so a network
    # soon knows the games by heart; the values found by the search do not
    # invite that. Points suffer less, and there the result corrects a bias.
    p.add_argument("--mix", type=float, default=0.0, help="weight of the final result in the targets for win and place")
    p.add_argument("--mix-points", type=float, default=0.5, help="the same for the points")
    p.add_argument("--lam", type=float, default=0.93, help="how far the value targets look ahead")
    # old games hold the policy back: more training on them does not help
    p.add_argument("--window-min", type=float, default=4e6)
    p.add_argument("--window-max", type=float, default=20e6)
    p.add_argument("--window-share", type=float, default=0.15)
    p.add_argument("--window-bytes", type=float, default=2e9)
    p.add_argument("--publish", type=int, default=250, help="steps between new self-play networks")
    p.add_argument("--snapshot", type=int, default=5_000_000, help="samples between kept networks")
    p.add_argument("--threads", type=int, default=6)
    Trainer(p.parse_args()).loop()


if __name__ == "__main__":
    main()
