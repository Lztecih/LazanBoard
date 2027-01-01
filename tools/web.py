#!/usr/bin/env python3
"""Build the static browser opponent, from the exported Boardroom tree.

Needs a recent stable rustc and cargo with wasm32-unknown-unknown installed.
Run python3 -B tools/web.py. Publish games/aoi/game/ui/aoi.wasm with the UI
and serve that file as application/wasm. Everything including the weights is
inside that single module. Do not copy the engine source, trainer or native
executables to the static host. Requires WebAssembly SIMD. Use a Web Worker
so that the neural search does not block the UI. Verify the build with
node tools/web_check.cjs --full (Node 18 or newer).
No downloaded Rust dependencies, network imports or server-side state.

Call alloc(n), fill n bytes of memory at the returned address with a UTF-8
/api/... URL, then request(address,n). Copy response_len() UTF-8 bytes at
its return address before the next request. Refresh memory.buffer after both
calls, since WASM memory can grow. Each instance owns one game. The browser
search uses a bounded simulation count (1–64), not elapsed wall time. The
Mac-only Metal planner is not part of the portable CPU opponent.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / 'games/aoi/game'
TARGET = 'wasm32-unknown-unknown'

HALF = """
// IEEE 754 binary16, ties to even. Subnormals round using the f32 grid at 0.5.
#[inline]
pub fn half(x: f32) -> u16 {
    let sign = ((x.to_bits() >> 16) & 0x8000) as u16;
    let v = x.abs();
    let b = v.to_bits();
    sign | if v.is_nan() { 0x7e00 }
    else if v >= 65520.0 { 0x7c00 }
    else if b < 0x38800000 { ((v + 0.5).to_bits() - 0x3f000000) as u16 }
    else { ((b - 0x38000000 + 0xfff + ((b >> 13) & 1)) >> 13) as u16 }
}
#[inline]
pub fn unhalf(h: u16) -> f32 {
    let b = (h as u32) & 0x7fff;
    let value = match b >> 10 {
        0 => ((b as f32) / 16777216.0).to_bits(),
        31 => 0x7f800000 | ((b & 1023) << 13),
        _ => (b << 13) + 0x38000000,
    };
    f32::from_bits(value | ((h as u32 & 0x8000) << 16))
}
"""

MATRIX = """
// Row-major SGEMM, contiguous across output columns for SIMD. Sparse inputs
// (notably the board planes and legal action features) omit all-zero rows.
pub(crate) fn matmul(a: &[f32], b: &[f32], out: &mut [f32], k: usize) {
    let (m, n) = (a.len() / k, b.len() / k);
    assert_eq!((m * k, k * n, m * n), (a.len(), b.len(), out.len()));
    out.fill(0.);
    for (x, y) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
        for (&v, weights) in x.iter().zip(b.chunks_exact(n)) {
            if v != 0. {
                for (d, &w) in y.iter_mut().zip(weights) {
                    *d += v * w;
                }
            }
        }
    }
}
"""

START = """
use crate::{amend, data::*, hex::name, mcts::*, net::Weights, rng::Rng, state::*, trace::*};
use std::{collections::HashMap, cell::RefCell, fmt::Write as _};
mod bga;

struct Server {
    setup: Setup,
    rng: Rng,
    past: Vec<State>,
    moves: Vec<(u8,Said,bool)>,
    cpu: Weights,
}
"""
INIT = """
impl Server {
    fn new() -> Self {
        let mut rng = Rng::new(1);
        let setup = Setup::random(Config {players:4,draft:0,map:0,exp:0}, &mut rng);
        let past = vec![State::from_setup(&setup)];
        let cpu = Weights::from_bytes(include_bytes!("aoi2.bin")).expect("embedded weights");
        let notes = include_str!("aoi2.amend");
        if notes.lines().any(|l| !l.trim().is_empty() && !l.trim().starts_with('#')) {
            amend::install(Some(amend::Amend::read(notes).expect("embedded amendments")));
        }
        Self { setup, past, rng, moves: vec![], cpu }
    }
"""
ABI = r"""
}

thread_local! {
    static SERVER: RefCell<Server> = RefCell::new(Server::new());
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    if n > 131072 { return std::ptr::null_mut(); }
    INPUT.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.resize(n, 0);
        buf.as_mut_ptr()
    })
}

fn respond(ptr: *const u8, n: usize) -> Result<String, String> {
    INPUT.with(|cell| {
        let buf = cell.borrow();
        if ptr != buf.as_ptr() || n != buf.len() {
            return Err("invalid request buffer".into());
        }
        let url = std::str::from_utf8(&buf).map_err(|_|"invalid URL")?;
        let (path, query) = url.split_once('?').unwrap_or((url, ""));
        if path == "/api/version" {
            return Ok(format!("{{\"model\":\"{}\",\"has_net\":true,\"backend\":\"WASM\"}}",
                escape(include_str!("aoi2.txt").trim())));
        }
        let q: Query = query.split('&').filter_map(|field| field.split_once('='))
            .map(|(k,v)| (decode(k), decode(v))).collect();
        SERVER.with(|s| s.borrow_mut().handle(path, &q))
    })
}

#[no_mangle]
pub extern "C" fn request(ptr: *const u8, n: usize) -> *const u8 {
    let json = respond(ptr,n).unwrap_or_else(|error| {
        let clean: String = error.chars().filter(|c| !c.is_control()).collect();
        format!("{{\"error\":\"{}\"}}", escape(&clean))
    });
    OUTPUT.with(|cell| {
        let mut buf = cell.borrow_mut();
        *buf = json.into_bytes();
        buf.as_ptr()
    })
}

#[no_mangle]
pub extern "C" fn response_len() -> usize {
    OUTPUT.with(|cell| cell.borrow().len())
}
"""


def section(s, start, end):
    i = s.index(start)
    return s[i:s.index(end, i + len(start))]


def replace(s, start, end, new):
    return s.replace(section(s, start, end), new, 1)


def server(s):
    """Share the Mac player's setup, structured view and replay validation."""
    start = START + section(s, 'type Query', '/// The best way found') + section(s, 'fn decode(', 'impl Server {')
    core = INIT + section(s, '    fn now(', '        let mut legal = Vec::new();')
    core = core.replace('self.gpu.as_ref().map(|g| g.arch.exp).or_else(|| self.cpu.as_ref().map(|n| n.arch.exp))',
                        'Some(self.cpu.arch.exp)')
    core += section(s, '        next.apply(a);', '        let known = next.over()') + '        self.past.push(next);\n    }\n'
    core += section(s, '    fn view(', '    /// CPU inference').replace('self.gpu.is_some() || self.cpu.is_some()', 'true')
    core += """
    fn cpu_turn(&mut self, sims: usize) -> usize {
        let net = &self.cpu;
        let params = Params { sims, amend: amend::current(), ..Params::default() };
    """
    turn = section(s[s.index('    fn cpu_turn('):], '        let mut state = self.now().clone();', '        let elapsed =')
    core += turn.replace('let start = Instant::now();', '') + '}\n'
    core += section(s[s.index('    fn cpu_turn('):], '        let edge = tree.choose();', '        // `seconds`')
    core += """
        let seconds = q.get("seconds").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.);
        let sims = num("sims", (4. * seconds).round() as usize).clamp(1, 64);
    """
    handler = s[s.index('    fn handle('):]
    handler = section(handler, '        match path {', '                } else if self.cpu.is_some()')
    handler = '\n'.join(line for line in handler.splitlines() if not line.strip().startswith(
        ('self.tree ', 'self.tried.', 'self.allowed.', 'self.aim ', 'self.courses ')))
    core += handler.replace('0..num("n", 1)', '0..num("n", 1).min(self.moves.len())')
    core += """
                } else { self.cpu_turn(sims) };
                self.act(a);
            }
            _ => return Err("unknown request".into()),
        }
        Ok(self.view())
    }
    """
    return start + core + ABI


def prepare(tmp):
    src = tmp / 'src'
    shutil.copytree(GAME / 'engine/src', src, ignore=shutil.ignore_patterns('bin'))
    for file in ['aoi2.bin', 'aoi2.txt', 'aoi2.amend']:
        shutil.copyfile(GAME.parent / 'ai/models' / file, src / file)

    def edit(name, fn):
        p = src / (name + '.rs')
        p.write_text(fn(p.read_text()))

    edit('lib', lambda s: s.replace('pub mod ffi;', '').replace('mod go_prior;', ''))
    edit('serve', server)
    (src / 'serve/bga.rs').write_text('pub(crate) mod cpu;\n')
    edit('serve/bga/cpu', lambda s: replace(replace(s, '#[link(', 'struct Layers', MATRIX),
                                           '    if let Some(tower) = tower {', '    out\n}', ''))
    edit('encode', lambda s: replace(s, '/// f32 to IEEE half', '/// `half` for tables', HALF))
    edit('mcts', lambda s: replace(s, 'fn prefetch<T>', '/// What the network', 'fn prefetch<T>(_: *const T, _: usize) {}\n'))
    edit('play', lambda s: replace(s, 'impl Gate {', '/// Plans for the last round', """
impl Gate {
    pub fn open(_: &str, _: bool) -> Option<Gate> { None }
    pub fn pass(&self) {}
    pub fn hold(&self, _: u64) {}
}
"""))
    edit('acts', lambda s: replace(s, '        use std::arch::aarch64::*;', '/// The free spades', """
        for (c, dst) in out.chunks_exact_mut(MOVES).enumerate() {
            for i in 0..BLOCK {
                dst[at+i] = crate::encode::half(self.0[i][c] + 0.);
            }
        }
    }
}
"""))
    edit('state', lambda s: replace(s, '        use std::arch::aarch64::*;', '    /// Hexes next to', """
        let mut result = 0u32;
        for i in 0..self.n_bridge as usize {
            if who < MAXP && who != self.bridge_owner[i] as usize { continue; }
            let (a,b) = self.bridge[i];
            if from & bit(a as usize) != 0 { result |= 1 << i; }
            if from & bit(b as usize) != 0 { result |= 1 << (16 + i); }
        }
        result
    }
"""))
    (tmp / 'Cargo.toml').write_text("""
[package]
name = "aoi"
version = "0.1.0"
edition = "2021"
[lib]
crate-type = ["cdylib"]
[profile.release]
panic = "abort"
strip = true
""")


def build(tmp, out):
    prepare(tmp)
    env = os.environ.copy()
    cmd = ['cargo', 'build', '--offline', '--release', '--target', TARGET]
    sysroot = Path(subprocess.check_output(['rustc', '--print', 'sysroot'], text=True).strip())
    lib = sysroot / 'lib/rustlib'
    if not (lib / TARGET / 'lib').is_dir():
        vendor = lib / 'src/rust/library/vendor'
        if not vendor.is_dir():
            raise SystemExit('Install the target with rustup target add ' + TARGET)
        # Homebrew includes vendored std sources instead of rustup targets.
        (tmp / '.cargo').mkdir()
        (tmp / '.cargo/config.toml').write_text(
            '[source.crates-io]\nreplace-with="vendor"\n[source.vendor]\ndirectory="' + str(vendor) + '"\n')
        env['RUSTC_BOOTSTRAP'] = '1'
        cmd.append('-Zbuild-std=std,panic_abort')
    env['RUSTFLAGS'] = env.get('RUSTFLAGS', '') + ' -Ctarget-feature=+simd128 -Awarnings'
    subprocess.run(cmd, cwd=tmp, env=env, check=True)
    target = tmp / env.get('CARGO_TARGET_DIR', 'target')
    binary = target / TARGET / 'release/aoi.wasm'
    with binary.open('rb') as f:
        if f.read(8) != b'\0asm\1\0\0\0':
            raise RuntimeError('Expected a WebAssembly v1 module')
    shutil.copyfile(binary, out)
    print(f'{out} ({out.stat().st_size:,} bytes)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=GAME / 'ui/aoi.wasm')
    with tempfile.TemporaryDirectory(prefix='boardroom-web-') as d:
        build(Path(d), parser.parse_args().out.resolve())
