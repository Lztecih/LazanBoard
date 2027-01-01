"""Measure the kept networks of a run: python -m aoi.evaluate --dir runs/main

Every network in <dir>/nets plays matches against fixed opponents ("anchors")
on setups drawn from all draft modes, for 2 to 5 players. Each setup is played
twice with the seats swapped, and the error bars count setups, not games.
Results are appended to <dir>/eval.jsonl; pairs already measured are skipped.

With --best models/aoi2.bin every new network instead plays the one in that
file and takes its place if it is stronger. Half as many games again are played
with the expansion "Future & Past" if both know it. `aoi.run` keeps this going.
When progress gets slow it also lowers the learning rate in <dir>/options.json.

Lessons from the stored games (`aoi amend`, engine/src/amend.rs) are no longer
learnt after each network. They helped the one of 48M samples by 1.7 points,
but self-play teaches the network the same things, and the one of 120M played
1.4 +- .5 points better without them. <dir>/amend.txt and models/aoi2.amend are
empty since then; fill them only with lessons that have won a match against none.
"""

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


ANE = False  # play on the Neural Engine, which leaves the GPU to a running training


def match(binary, run, a, b, setups, seed, extra=0, ane=None):
    # --gate: give way to a trainer that is running at the same time, and to
    # whoever plays against people, on the Neural Engine too
    where = ["--gate", str(run / "gpu"), *(["--ane", "--threads", "3"] if (ANE if ane is None else ane) else [])]
    out = subprocess.run(["nice", "-n", "5", str(binary), "match", a, b, "--setups", str(setups), "--seed", str(seed), "--detail",
                          *(["--extra", str(extra)] if extra else []), *where],
                         cwd=ROOT, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(out.stderr)
    rows = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
    return [r for r in rows if "draft" not in r], by_draft([r for r in rows if "draft" in r])


DRAFTS = "Standard", "Drafting", "Snake", "Reverse Snake", "Snake, bonus last"  # as in state.rs


def by_draft(rows):
    """The results for each draft mode, over all table sizes."""
    out = []
    for d in sorted({r["draft"] for r in rows}):
        some = [r for r in rows if r["draft"] == d]
        n = sum(r["games"] for r in some)
        mean = lambda k: sum(r["games"] * r[k] for r in some) / n
        err = lambda k: sum((r["games"] * (r[k] or 0)) ** 2 for r in some) ** 0.5 / n
        out.append({"draft": d, "games": n, "win": round(mean("win"), 3), "win_err": round(err("win_err"), 3), "margin": round(mean("margin"), 2), "margin_err": round(err("margin_err"), 2)})
    return out


def knows(net):
    """Has this network places for the pieces of the expansion?"""
    with open(net, "rb") as f:
        head = f.read(4 + 14 * 4)
    return head[:4] == struct.pack("<I", 0x414F4932) and struct.unpack("<14i", head[4:])[13] == 1


def say(name, against, rows, drafts=()):
    err = lambda x: "?" if x is None else f"{x:.1f}"
    short = "  ".join(f"{r['players']}p {r['margin']:+.1f}±{err(r['margin_err'])} VP, win x{r['win']:.2f}" for r in rows)
    print(f"{time.strftime('%d.%m. %H:%M')} {name} vs {against}: {short}", flush=True)
    if drafts:
        print("    by draft: " + "  ".join(f"{DRAFTS[r['draft']]} {r['margin']:+.1f}±{r['margin_err']:.1f} VP, win x{r['win']:.2f}" for r in drafts), flush=True)


LEAST = 3e-5  # learning rate


def settle(run, past):
    """Smaller steps once the big ones bring little: if the last five networks
    with this learning rate raised the best by less than two points in all, cut
    it. Where the games without search are known (`alone`) they decide instead,
    whose error is .2 points a network instead of .5: less than one point."""
    f = run / "options.json"
    options = json.loads(f.read_text()) if f.exists() else {}
    lr = options.get("lr", 1e-3)
    last = past[-5:]
    # what it learns about the expansion counts as well
    gain = sum(max(r.get("lead", 0), r.get("extra_lead", 0), 0) for r in last)
    least = 2
    if all(r.get("alone") for r in last):
        gain, least = sum(r["alone"][0]["lead"] for r in last), 1
    if len(last) == 5 and all(r.get("lr") == lr for r in last) and gain < least and lr > LEAST:
        options["lr"] = max(round(lr / 3, 6), LEAST)
        new = f.with_suffix(".new")
        new.write_text(json.dumps(options))
        os.replace(new, f)
        print(f"progress is slow, learning rate {lr} -> {options['lr']}", flush=True)


def ahead(rows):
    """Is the first one better, by points and by games won? Together they weigh
    as in Utility of the engine: a point of margin 0.006, a game won 0.4."""
    worth = [0.006 * r["margin"] + 0.4 * (r["win"] - 1) / r["players"] for r in rows]
    return sum(worth) / len(worth)


LITTLE = 0.006  # as much as a point of margin, about the error of a comparison


def promote(binary, run, best, sims, setups, seed):
    """Let the newest kept network challenge the one in use."""
    log = run / "best.jsonl"
    past = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    tried = {r["net"] for r in past}
    nets = sorted((run / "nets").glob("*.bin"))
    if not nets or nets[-1].name in tried:
        return
    net = nets[-1]
    row = {"time": round(time.time()), "net": net.name, "sims": sims}
    # the same file is there already if we were stopped before the end last time
    if best.exists() and best.read_bytes() != net.read_bytes():
        holder = next((r["net"] for r in reversed(past) if r["best"]), best.name)
        rows, drafts = match(binary, run, f"{net}:{sims}", f"{best}:{sims}", setups, seed + len(past))
        say(net.name, holder, rows, drafts)
        lead = sum(r["margin"] for r in rows) / len(rows)
        wins = sum(r["win"] for r in rows) / len(rows)
        score = ahead(rows)
        if knows(net) and knows(best):
            more, by = match(binary, run, f"{net}:{sims}", f"{best}:{sims}", setups // 2, seed + len(past), 1)
            say(net.name + " with the expansion", holder, more, by)
            row |= {"extra_lead": round(sum(r["margin"] for r in more) / len(more), 2), "extra": more, "extra_drafts": by}
            score = (2 * score + ahead(more)) / 3
        elif knows(net):  # that is worth a little
            score += LITTLE
        row |= {"against": holder, "lead": round(lead, 2), "wins": round(wins, 3), "best": score > 0, "rows": rows, "drafts": drafts}
        # what it learnt with, as far as that is known
        options = run / "options.json"
        row["lr"] = json.loads(options.read_text()).get("lr", 1e-3) if options.exists() else 1e-3
        row["people"] = examine(run, net)
    else:
        row["best"] = True
    if row["best"]:
        best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(net, f"{best}.new")
        os.replace(f"{best}.new", best)
        best.with_suffix(".txt").write_text(net.stem.lstrip("0") + "\n")  # its name, which the helper shows
        print(f"{net.name} is now {best}", flush=True)
    with open(log, "a") as f:
        f.write(json.dumps(row) + "\n")
    if "rows" in row:  # it takes minutes, so only now that nothing waits for it
        row["pace"] = pace(run, net)
        row["alone"] = alone(binary, run, net, seed + len(past))
        settle(run, past + [row])
        lines = log.read_text().splitlines()
        lines[-1] = json.dumps(row)
        new = log.with_suffix(".new")
        new.write_text("\n".join(lines) + "\n")
        os.replace(new, log)


ALONE = 2400  # setups, a minute and a half on the graphics chip beside the training


def alone(binary, run, net, seed):
    """What the choices of the network are worth by themselves: base games in which both sides take its first idea, without
    any search. One costs a fiftieth of a game with 32 simulations, so there can be so many that .2 points show. Against
    the kept network before it, and against the one ten before, which shows whether it still gets better. What its
    forecasts are worth does not show here, for that there are `pace` and the matches with a search."""
    kept, out = sorted(n for n in (run / "nets").glob("*.bin") if n.name < net.name), []
    try:
        for other in [*kept[-1:], *(kept[-10:-9])]:
            rows, _ = match(binary, run, f"{net}:1:1", f"{other}:1:1", ALONE, seed, ane=False)
            n = len(rows)
            out.append({"against": other.name, "lead": round(sum(r["margin"] for r in rows) / n, 2), "err": round(sum(r["margin_err"] ** 2 for r in rows) ** 0.5 / n, 2),
                        "wins": round(sum(r["win"] for r in rows) / n, 3), "rows": rows})
        print("    without search: " + "; ".join(f"{r['lead']:+.2f}±{r['err']:.2f} VP, win x{r['wins']:.2f} against {r['against']}" for r in out), flush=True)
    except (Exception, SystemExit) as e:  # nothing here depends on it
        print(f"    no games without search: {e}", flush=True)
    return out


def examine(run, net):
    """What it makes of games of people, see exam.py. Says nothing about its strength."""
    if not (run / "people/list.jsonl").exists():
        return {}
    try:
        from .exam import Exam, line
        said = Exam(run)(net)
        print(f"    games of people: {line(said)}", flush=True)
        return said
    except Exception as e:  # nothing here depends on it
        print(f"    no exam: {e}", flush=True)
        return {}


def pace(run, net):
    """How much less its answers cost than those of the kept network before it, see pace.py. Finer than the matches,
    and in a program of its own, because whatever happens there must not stop this one."""
    before = sorted(n for n in (run / "nets").glob("*.bin") if n.name < net.name)[-1:]
    if not before:
        return {}
    try:
        from .pace import line
        out = subprocess.run([sys.executable, "-m", "aoi.pace", str(before[0]), str(net), "--dir", str(run), "--rows", "2048", "--json"],
                             cwd=ROOT, capture_output=True, text=True, timeout=1200)
        if out.returncode:
            raise RuntimeError(" ".join(out.stderr.split())[-300:])
        said = json.loads(out.stdout)
        print(f"    pace: {line(said)}", flush=True)
        return said
    except Exception as e:  # nothing here depends on it
        print(f"    no pace: {e}", flush=True)
        return {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="runs/main")
    p.add_argument("--anchor", action="append", help='"heur", "heur:2000" or "file.bin:sims:top"; may be repeated')
    p.add_argument("--sims", default="64:16", help="search of the measured network, sims:top")
    p.add_argument("--setups", type=int, default=400, help="over all table sizes and draft modes")
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--every", type=int, default=1, help="measure only every n-th network")
    p.add_argument("--watch", action="store_true", help="keep waiting for new networks")
    p.add_argument("--best", default="", help="keep the strongest network in this file")
    p.add_argument("--ane", action="store_true", help="play on the Neural Engine instead of the GPU")
    a = p.parse_args()
    global ANE
    ANE = a.ane
    run = (ROOT / a.dir).resolve()
    binary = run / "bin/aoi"
    if not binary.exists():
        binary = ROOT.parents[1] / "game/engine/target/release/aoi"
    log = run / "eval.jsonl"
    while a.best:
        promote(binary, run, (ROOT / a.best).resolve(), a.sims, a.setups, a.seed)
        if not a.watch or (run / "stop").exists():
            return
        time.sleep(30)
    while True:
        seen = set()
        if log.exists():
            seen = {(r["net"], r["anchor"], r["sims"]) for r in map(json.loads, log.read_text().splitlines())}
        for net in sorted((run / "nets").glob("*.bin"))[:: a.every]:
            for anchor in a.anchor or ["heur"]:
                if (net.name, anchor, a.sims) in seen or (ROOT / anchor.split(":")[0]).resolve() == net:
                    continue
                rows, drafts = match(binary, run, f"{net}:{a.sims}", anchor, a.setups, a.seed)
                with open(log, "a") as f:
                    for r in rows:
                        r = {"time": round(time.time()), "net": net.name, "anchor": anchor, "sims": a.sims, **r}
                        f.write(json.dumps(r) + "\n")
                say(net.name, anchor, rows, drafts)
        if not a.watch or (run / "stop").exists():
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
