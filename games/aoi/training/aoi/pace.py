"""How fast do the networks learn? Finer than matches, and done in about two minutes.

python -m aoi.pace [NET.bin …] [--dir runs/next] [--rows 512]

Every network (without any named: the five newest kept ones) is put beside the
one before it, on the same positions of stored games. Printed is what its
answers cost there, and by how much that is less (-) or more (+) than for the
one before, with the error of this step:

  deep    cross entropy of its choice with that of a deep search, less the
          entropy of the latter, so 0 is perfect
  quick   the same with quick searches
  win     log loss of its forecast who wins
  points  by how many points its forecast of the final points is off

For the error games count, not positions: those of one game have the same end.

The games are the first ones written after the later of the two, so neither has
learnt from them. The same games for all networks, made after the newest, would
not do. The choice goes on moving the way it was going, so a step looks the
bigger the later it is measured (deep, 216M to 224M: .051 on the games right
after it, .058 to .065 one to four versions later), and the last one would
always seem to be small. So every line has games of its own, and only the steps
can be compared from line to line.

The searches start from what the later network thinks. So this says how fast
its choice moves to where they lead it, not how much better it plays; that only
matches can tell.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import lib
from .exam import ROOT, answers, taught

FILES = 32  # with 256 games each; there are about as many when the matches of a new network are over
BATCH = 512  # rows at a time, half of them from deep searches only
COSTS = "deep", "quick", "win", "points"


def soft(x):
    """Logarithms of the shares that a softmax gives."""
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def costs(net, b):
    """What the answers of a network cost, [rows, COSTS], with the formulas of `losses` in model.py. NaN where nobody
    knows better: without a search, or without the real end."""
    policy, values = answers(net, b)
    p, t = b["policy"].astype(np.float32), b["target"]
    there = t[:, 15:20] > 0
    choice = (p * (np.log(p + 1e-9) - soft(policy))).sum(1)
    win = -(t[:, :5] * soft(np.where(there, values[:, :5], -1e9))).sum(1)
    points = (np.abs(values[:, 10:15] - t[:, 10:15]) * there).sum(1) / there.sum(1) * 40
    # Before a decision where something was tried out, what the search made of it stands for the end. That is about
    # the later network's own opinion, so it does not count here; it shows because the points are not whole.
    end = t[:, 10:15] * 40
    real = (np.abs(end - end.round()) < 1e-3).all(1)
    known = np.stack([t[:, 20] == 1, t[:, 20] == 2, real, real], 1)
    return np.where(known, np.stack([choice, choice, win, points], 1), np.nan)


def batches(path, seed, versions, n):
    """Rows of a file of games, `n` times, the same ones with each of these versions of the inputs (see lib.tell)."""
    r = lib.Replay(1.0, 4, True)
    if r.load(path) > 0:
        r.aside(0.0)
        for k in range(n):
            out = {}
            for v in versions:
                lib.tell(v)
                out[v] = r.sample(BATCH, seed + k, 0.5, 1.0, 1.0)
            yield out
    r.free()


def mean(x, game):
    """Of numbers for rows, and the error of that, if those of one game go together."""
    m = x.mean()
    return float(m), float(np.sqrt((np.bincount(game, x - m) ** 2).sum()) / len(x))


def after(nets, run):
    """The first files of games written after all of these networks."""
    t = max(n.stat().st_mtime for n in nets)
    return [f for f in sorted((run / "data").glob("*.aog")) if f.stat().st_mtime > t][:FILES]


def step(old, new, files, n=1):
    """From one network to the next, on `n` batches of each of these files."""
    maps, was, now = [], [], []
    for i, f in enumerate(files):
        for b in batches(f, 1000 * i, {taught(old), taught(new)}, n):
            maps.append(np.packbits(b[taught(new)]["occ"].any(1).reshape(BATCH, -1), 1))
            was.append(costs(old, b[taught(old)]))
            now.append(costs(new, b[taught(new)]))
    if not maps:
        raise SystemExit(f"no games after {new}")
    was, now = np.concatenate(was), np.concatenate(now)
    # where there are buildings in the end is as good as a name of the game
    game = np.unique(np.concatenate(maps), axis=0, return_inverse=True)[1].ravel()
    out = {"net": new.stem, "before": old.stem, "games": int(game.max()) + 1}
    for k, name in enumerate(COSTS):
        at = ~np.isnan(now[:, k])
        by, err = mean((now - was)[at, k], game[at])
        out[name] = {"is": round(float(now[at, k].mean()), 4), "step": round(by, 4), "err": round(err, 4)}
    return out


def line(r):
    return f"{r['net']} after {r['before']}, {r['games']} games: " + ", ".join(f"{k} {r[k]['is']:.3f} ({r[k]['step']:+.4f}±{r[k]['err']:.4f})" for k in COSTS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("nets", nargs="*", type=Path)
    p.add_argument("--dir", type=Path, default=ROOT / "runs/next")
    p.add_argument("--rows", type=int, default=BATCH, help="from each file; four times as many halve the errors of the choice")
    p.add_argument("--json", action="store_true", help="for evaluate.py")
    a = p.parse_args()
    os.environ["AOI_CPU"] = "1"  # the library then runs networks on the processor and leaves the GPU to the training
    nets = a.nets or sorted((a.dir / "nets").glob("*.bin"))[-5:]
    for old, new in zip(nets, nets[1:]):
        r = step(old, new, after((old, new), a.dir), max(1, a.rows // BATCH))
        print(json.dumps(r) if a.json else line(r), flush=True)


if __name__ == "__main__":
    main()
