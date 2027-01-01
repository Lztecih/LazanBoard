"""Access to the Rust engine: sizes of the encoding and the replay buffer."""

import ctypes as C
import os
import queue
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# a long training run points this at its own copy of the engine
_path = os.environ.get("AOI_LIB", str(ROOT.parents[1] / "game/engine/target/release/libaoi_engine.dylib"))
_lib = C.CDLL(_path)
VERSION = 4  # of the functions below, see engine/src/ffi.rs
if not hasattr(_lib, "aoi_version") or _lib.aoi_version() != VERSION:
    raise ImportError(f"{_path} does not fit this version of the Python code: build the engine again")
_lib.replay_new.restype = C.c_void_p
_lib.replay_free.argtypes = [C.c_void_p]
_lib.replay_load.argtypes = [C.c_void_p, C.c_char_p, C.c_float, C.c_int]
_lib.replay_load.restype = C.c_int64
_lib.replay_trim.argtypes = [C.c_void_p, C.c_uint64]
_lib.replay_stats.argtypes = [C.c_void_p, C.c_void_p]
_lib.replay_sample.argtypes = [
    C.c_void_p, C.c_int, C.c_uint64, C.c_int, C.c_float, C.c_float, C.c_float,
    C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
]

_lib.net_run.argtypes = [C.c_char_p, C.c_int, C.c_void_p, C.c_void_p]

_s = (C.c_int32 * 10)()
_lib.aoi_sizes(_s)
PLANES, ROWS, COLS, FLAT, POLICY, VALUES, TARGETS, SEATS, HEX_OUT, GLOBAL_OUT = list(_s)
CELLS = ROWS * COLS
INPUTS = PLANES * CELLS + FLAT

# Wide samples, for networks that are also shown what is certain by the rules
# (model2.py). A row is [all planes | flat | flat of relate.rs | actions]; the
# actions are NUMS lines with MOVES places. An older engine has none of this.
# What "Future & Past" brought has places of its own, 0 without the expansion:
# the last NEW_PLANES planes, the first NEW_SHARED of the XFLAT numbers, those
# from BASE_PLAYER on of every player, the actions off the map from
# BASE_GLOBAL on. What engine/src/ahead.rs tells ends the numbers of every
# player (TIME of them) and of every action (STEPS, before the two that name
# it); the kind of an action is given from KINDS_AT on.
_x = (C.c_int32 * 12)()
WIDE = hasattr(_lib, "aoi_wide_sizes") and _lib.aoi_wide_sizes(_x) == 3
XPLANES, XFLAT, MOVES, NUMS, WIDE_TARGETS, NEW_PLANES, NEW_SHARED, BASE_PLAYER, BASE_GLOBAL, TIME, STEPS, KINDS_AT = list(_x)
WIDE_ROW = INPUTS + XPLANES * CELLS + XFLAT
WIDE_INPUTS = WIDE_ROW + MOVES * NUMS
# The last of the NEW_SHARED numbers is a spare one (`spare` in engine/src/more.rs)
# that the engine leaves at 0. In rows from games without searches the trainer sets
# it to 1, see Feeder: a network that is told which they are need not take their
# lower points for what games with searches bring.
UNSEARCHED = INPUTS + XPLANES * CELLS + NEW_SHARED - 1
if WIDE:
    _lib.replay_sample_wide.argtypes = _lib.replay_sample.argtypes


# positions beside the games, see `Look` in engine/src/record.rs
ASIDE = hasattr(_lib, "replay_aside")
if ASIDE:
    _lib.replay_aside.argtypes = [C.c_void_p, C.c_float]
    _lib.replay_aside.restype = C.c_int64

# which rows are drawn, see `draw` in engine/src/replay.rs
FRESH = hasattr(_lib, "replay_fresh")
if FRESH:
    _lib.replay_fresh.argtypes = [C.c_void_p, C.c_int]
    _lib.replay_fresh.restype = None


def tell(version):
    """What wide rows say about players and actions from now on: a network has to
    be shown the version it was taught with (`TOLD` in engine/src/acts.rs)."""
    if version > (_lib.aoi_told(version) if hasattr(_lib, "aoi_told") else 0):
        raise ImportError(f"{_path} does not know version {version} of the inputs: build the engine again")


class Replay:
    """Window of recent games; hands out random training batches."""

    def __init__(self, lam=0.9, threads=6, wide=False):
        if wide and not WIDE:
            raise ImportError(f"{_path} has no wide samples: build the engine again")
        self.h = _lib.replay_new()
        self.lam, self.threads = lam, threads
        self.fill = _lib.replay_sample_wide if wide else _lib.replay_sample
        self.sizes = (WIDE_INPUTS, WIDE_TARGETS) if wide else (INPUTS, TARGETS)
        self.lock = threading.Lock()

    def load(self, path, lam=None):
        with self.lock:
            return _lib.replay_load(self.h, str(path).encode(), self.lam if lam is None else lam, self.threads)

    def free(self):
        with self.lock:
            _lib.replay_free(self.h)
            self.h = None

    def trim(self, decisions):
        with self.lock:
            _lib.replay_trim(self.h, int(decisions))

    def aside(self, share):
        """So many of the rows of wide samples are from now on positions that a
        search looked into and the game did not go to. Returns how many there are."""
        with self.lock:
            return _lib.replay_aside(self.h, share) if ASIDE else 0

    def fresh(self, many):
        """Every row is from now on the least used of so many random ones."""
        with self.lock:
            if FRESH:
                _lib.replay_fresh(self.h, many)
            elif many > 1:
                print(f"{_path} draws rows only as before: build the engine again", flush=True)

    def stats(self):
        out = np.zeros(4, np.uint64)
        _lib.replay_stats(self.h, out.ctypes.data)
        return dict(zip(("games", "decisions", "full", "rejected"), map(int, out)))

    def room(self, n):
        return {
            "x": np.empty((n, self.sizes[0]), np.float16),
            "policy": np.empty((n, POLICY), np.float16),
            "mask": np.empty((n, POLICY), np.uint8),
            "target": np.empty((n, self.sizes[1]), np.float32),
            "occ": np.empty((n, SEATS, ROWS, COLS), np.uint8),
        }

    def sample(self, n, seed, full_share=0.5, mix=0.5, mix_points=None, buf=None):
        b = buf or self.room(n)
        with self.lock:
            self.fill(
                self.h, n, seed, self.threads, full_share, mix, mix if mix_points is None else mix_points,
                b["x"].ctypes.data, b["policy"].ctypes.data, b["mask"].ctypes.data,
                b["target"].ctypes.data, b["occ"].ctypes.data,
            )
        return b


class Feeder:
    """Prepares batches in the background. `more`: other replay buffers, with how
    many of the rows come from each and what is learnt there: "ends", only how its
    games ended; "light", the same, and the network is told that nobody searched
    in them; "moves", also the choices, taken for good ones; "all", the same as
    from the first buffer."""

    def __init__(self, replay, n, seed, full_share, mix, mix_points=None, depth=3, more=()):
        self.replay, self.n, self.args = replay, n, (full_share, mix, mix_points)
        self.more = list(more)
        self.seed = seed
        self.q = queue.Queue(depth)
        self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stop:
            self.seed += 1
            b = self._batch()
            while not self.stop:
                try:
                    self.q.put(b, timeout=0.5)
                    break
                except queue.Full:
                    pass

    def _batch(self):
        b, left = self.replay.room(self.n), self.n
        for k, (other, m, what) in enumerate(self.more):
            if not m or not other.stats()["decisions"]:
                continue
            z = {name: v[left - m : left] for name, v in b.items()}
            other.sample(m, self.seed ^ 0x5EED + k, *(self.args if what == "all" else (0.0, 1.0, 1.0)), buf=z)
            if what in ("ends", "light"):  # there are no choices to learn there
                z["policy"][:] = 0
                z["target"][:, 20] = 0
            if what == "light" and z["x"].shape[1] == WIDE_INPUTS:
                z["x"][:, UNSEARCHED] = 1
            left -= m
        self.replay.sample(left, self.seed, *self.args, buf={name: v[:left] for name, v in b.items()})
        return b

    def next(self):
        return self.q.get()

    def close(self):
        self.stop = True
        self.t.join()


def net_run(path, x):
    """Outputs of an exported network, computed by the engine's GPU backend. For
    wide rows the scores of the actions come last; they add to the policy."""
    x = np.ascontiguousarray(x, np.float16)
    out = np.empty((len(x), POLICY + VALUES + (MOVES if x.shape[1] > INPUTS else 0)), np.float16)
    if _lib.net_run(str(path).encode(), len(x), x.ctypes.data, out.ctypes.data):
        raise RuntimeError(f"cannot run {path}")
    return out
