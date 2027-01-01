"""Run self-play and training side by side: python -m aoi.run --dir runs/next

Both programs use a private copy of the engine in <dir>/bin, so building a new
engine does not disturb a run in progress (use --update to take the new one).
Stop with Ctrl-C or by creating the file <dir>/stop; start again to continue.
Options after `--` go to the trainer, --play "..." goes to `aoi selfplay`
(without it those in <dir>/play.txt, read at every start of self-play: change
the file and end that program, and it goes on with them). A new run with the
network of model2.py:
  python -m aoi.run --dir runs/new -- --wide acts=64,pool=1,seats=64
Settings of the trainer in <dir>/options.json can be changed while it runs.
With --best FILE each kept network challenges that copy and takes its place if
it is stronger (see <dir>/best.log).
--games: only self-play, with the network in <dir>/net.bin, for example while a
new kind of network learns from the games (aoi/teach.py) and needs the GPU.
--no-games: everything but self-play, to join one that was started with --games.
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The best use found for an M2 Max that also has other work to do: five threads
# keep the GPU and the Neural Engine busy with 4096 games. Each takes about
# 0.65 MB, and once memory runs short everything is several times slower. Deep
# searches for an eighth of the decisions, where the network is unsure (they
# are the best policy targets, and must not be used more than once or twice:
# see --uses in train.py), and quick ones elsewhere. The last round is played
# by the planner of engine/src/plan.rs, on threads of its own, so that the
# network learns what things are worth to somebody who makes the most of them.
# See Caps in engine/src/play.rs.
PLAY = ("--threads 3 --lanes 2 --batch 512 --ane-threads 2 --ane-lanes 2 --ane-batch 256 --ane-every 240 "
        "--full 256 --full-top 16 --fast 12 --fast-top 5 --full-rate .4 --check .1 --minor .3 --sure .9 "
        "--odd .1 --weak .08 --eager .12 --try .25 --random-draft .15 --late 1 --late-width 8 --late-renew 1 --planners 5")
# How the kept networks play each other: search, and a planner of this width.
TRIAL = "32:12::::::8"


class Job:
    """A program that is started again if it dies."""

    def __init__(self, name, cmd, env, run, vital=True):
        self.name, self.cmd, self.env, self.run, self.vital = name, cmd, env, run, vital
        self.failures = 0
        self.start()

    def start(self):
        log = open(self.run / f"{self.name}.log", "ab")
        self.t0 = time.time()
        cmd = self.cmd() if callable(self.cmd) else self.cmd
        self.p = subprocess.Popen(["nice", "-n", "5", *cmd], cwd=ROOT, env=self.env, stdout=log, stderr=log,
                                  stdin=subprocess.DEVNULL, start_new_session=True)
        log.close()

    def check(self):
        """Restart after a crash; False if it keeps failing."""
        if self.p.poll() is None:
            if time.time() - self.t0 > 600:
                self.failures = 0
            return True
        self.failures += 1
        print(f"{time.strftime('%H:%M:%S')} {self.name} ended with code {self.p.returncode} "
              f"after {time.time() - self.t0:.0f} s", flush=True)
        if self.failures > 3:
            return not self.vital
        time.sleep(5)
        self.start()
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="runs/next")
    p.add_argument("--play", default="", help="options for the self-play program")
    p.add_argument("--best", default="", help="file for the strongest network; empty: none")
    p.add_argument("--update", action="store_true", help="use the newest build of the engine")
    p.add_argument("--games", action="store_true", help="only self-play, nothing learns")
    p.add_argument("--no-games", action="store_true", help="no self-play, it runs already")
    p.add_argument("train", nargs="*", help="options for the trainer, after --")
    a = p.parse_args()
    run = (ROOT / a.dir).resolve()
    kept = run / "play.txt"
    # read again at every start of self-play
    given = lambda: a.play or (kept.read_text() if kept.exists() else PLAY)
    binary, lib = run / "bin/aoi", run / "bin/libaoi_engine.dylib"
    if a.update or not (binary.exists() and lib.exists()):
        binary.parent.mkdir(parents=True, exist_ok=True)
        for f in (binary, lib):  # a program that still runs keeps its old file
            shutil.copy2(ROOT.parents[1] / "game/engine/target/release" / f.name, f"{f}.new")
            os.replace(f"{f}.new", f)
    stop = run / "stop"
    stop.unlink(missing_ok=True)
    (run / "gpu").touch()  # both programs take turns on the GPU through this file
    env = {**os.environ, "AOI_LIB": str(lib), "PYTHONUNBUFFERED": "1"}
    # other games after every start
    play = lambda: [str(binary), "selfplay", "--dir", str(run), "--seed", str(int(time.time()) % 1_000_000_007), *given().split()]
    net, began = run / "net.bin", time.time()
    jobs = [] if a.games else [Job("train", [sys.executable, "-m", "aoi.train", "--dir", str(run), *a.train], env, run)]
    # the trainer writes a network first; self-play keeps the shape and the
    # version of the inputs it starts with, so an older file will not do
    while jobs and (not net.exists() or net.stat().st_mtime < began):
        if not jobs[0].check():
            sys.exit(f"the trainer does not start, see {run}/train.log")
        time.sleep(1)
    if not a.no_games:
        jobs.append(Job("selfplay", play, env, run))
    if a.best and not a.games:
        jobs.append(Job("best", [sys.executable, "-m", "aoi.evaluate", "--dir", str(run), "--best", a.best,
                                 "--sims", TRIAL, "--setups", "480", "--watch",
                                 *(["--ane"] if "--ane-threads" in given() else [])], env, run, vital=False))
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.touch())
    print(f"running in {run}; stop with: touch {stop}", flush=True)
    ok = True
    while ok and not stop.exists():
        time.sleep(2)
        ok = all([j.check() for j in jobs])
    stop.touch()
    for j in jobs:
        try:
            j.p.wait(300)
        except subprocess.TimeoutExpired:
            j.p.terminate()
    print("stopped" if ok else "stopped after repeated failures", flush=True)


if __name__ == "__main__":
    main()
