"""How does the network judge games of people that it has never learnt from?

python -m aoi.exam [NET.bin …] [--dir runs/next]

aoi/logs.py keeps every fifth table (its number can be divided by five) out of
the lessons. Here the networks (without any named: the three newest kept ones)
look at positions of those games and say how they will end and what they would
do themselves. Printed for each:

  moves    how often the move of a player rated 450 or more is the network's
           first choice, or one of its first three (no search)
  forecast by how many points the forecast is too high (+) or too low (-), and
           by how many it is off, for strong tables of four (everybody 350 or
           more), other tables of four, and two players

It says where the network does not know how strong people play, not how strong
it is: that only games can tell.
"""

import argparse
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

from . import lib
from .logs import exam_table, join

ROOT = Path(__file__).resolve().parent.parent
STRONG = 350


def taught(net):
    """The version of the inputs a network was taught with, see lib.tell."""
    with open(net, "rb") as f:
        return struct.unpack_from("<i", f.read(56), 52)[0]  # as `Arch.told` in engine/src/net.rs


def answers(net, b):
    """What an exported network says to wide rows: a number for every move, -1e9 for those not allowed, and its forecast."""
    y = lib.net_run(net, b["x"]).astype(np.float32)
    policy, values, scores = np.split(y, [lib.POLICY, lib.POLICY + lib.VALUES], 1)
    # what the scores of the actions add, see `Moves.look` in model2.py
    act = b["x"][:, lib.WIDE_ROW:].reshape(len(y), lib.NUMS, lib.MOVES)[:, -2:].astype(np.float32)
    at = np.clip((act[:, 0] - 1) * 64 + act[:, 1], 0, None).astype(int)
    np.add.at(policy, (np.arange(len(y))[:, None], at), scores * (act[:, 0] > 0))
    policy[b["mask"] == 0] = -1e9
    return policy, values


class Exam:
    """The questions: positions of the games kept apart, by kind of table."""

    def __init__(self, run, rows=8192):
        self.rows, self.asked = rows, {}
        said = run / "people/list.jsonl"
        known = [json.loads(l) for l in said.read_text().splitlines()] if said.exists() else []
        known = [x for x in known if x["result"] == "right" and exam_table(x["table"]) and (run / f"people/{x['table']}.aog").exists()]
        kinds = {"4 strong": [], "4 others": [], "2": []}
        for x in known:
            n, low = len(x["points"]), min(r or 0 for r in x["rating"])
            if n in (2, 4):
                kinds["2" if n == 2 else "4 strong" if low >= STRONG else "4 others"].append(run / f"people/{x['table']}.aog")
        self.kinds = {name: files for name, files in kinds.items() if files}

    def ask(self, told):
        """The same questions with the inputs of that version, see lib.tell."""
        if told not in self.asked:
            lib.tell(told)
            self.asked[told] = {}
            for name, files in self.kinds.items():
                with tempfile.NamedTemporaryFile(suffix=".aog") as f:
                    join(files, f.name)
                    r = lib.Replay(1.0, 4, True)
                    r.load(f.name)
                r.aside(0.0)
                self.asked[told][name] = len(files), r.sample(self.rows, 7, 0.0, 1.0, 1.0)
                r.free()
        return self.asked[told]

    def __call__(self, net):
        out, seen = {}, []
        for name, (tables, b) in self.ask(taught(net)).items():
            policy, values = answers(net, b)
            t = b["target"]
            there = t[:, 15:20] > 0
            off = ((values[:, 10:15] - t[:, 10:15]) * 40)[there]
            out[name] = {"tables": tables, "off": round(float(off.mean()), 2), "miss": round(float(np.abs(off).mean()), 2)}
            some = (b["policy"].sum(1) > 0) & (b["mask"].sum(1) > 1)
            p, best = policy[some], b["policy"][some].argmax(1)
            seen.append((p > p[np.arange(len(p)), best][:, None]).sum(1))
        rank = np.concatenate(seen) if seen else np.zeros(0)
        if len(rank):
            out["moves"] = {"asked": len(rank), "first": round(float((rank == 0).mean()), 3), "three": round(float((rank < 3).mean()), 3)}
        return out


def line(r):
    m = r.get("moves")
    moves = f"moves of strong people {m['first']:.1%} first, {m['three']:.1%} among three; " if m else ""
    return moves + "; ".join(f"{k} players ({v['tables']} tables) forecast {v['off']:+.1f}, off by {v['miss']:.1f}" for k, v in r.items() if k != "moves")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("nets", nargs="*", type=Path)
    p.add_argument("--dir", type=Path, default=ROOT / "runs/next")
    a = p.parse_args()
    exam = Exam(a.dir)
    if not exam.kinds:
        raise SystemExit(f"no games of people in {a.dir}/people: python -m aoi.logs")
    for net in a.nets or sorted((a.dir / "nets").glob("*.bin"))[-3:]:
        print(f"{net.stem}: {line(exam(net))}", flush=True)


if __name__ == "__main__":
    main()
