//! C interface for Python (see aoi/lib.py).

use crate::acts::{KINDS_AT, MOVES, NUMS};
use crate::ahead::{STEPS, TIME};
use crate::encode::*;
use crate::mcts::NV;
use crate::more::{BASE_PLAYER, SHARED, YPLANE};
use crate::relate::{XFLAT, XPLANE};
use crate::replay::*;
use crate::state::*;
use std::ffi::{c_char, CStr};

fn text<'a>(p: *const c_char) -> &'a str {
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
}

/// Sizes the Python side needs: planes, rows, columns, flat, policy, values,
/// targets, seats, hex policy planes, global actions.
#[no_mangle]
pub extern "C" fn aoi_sizes(out: *mut i32) {
    let v = [NPLANE, crate::hex::ROWS, GW, NFLAT, NPOLICY, NV, NTARGET_PLAIN, MAXP, PLANES, NGLOBAL];
    for (i, x) in v.into_iter().enumerate() {
        unsafe { *out.add(i) = x as i32 };
    }
}

/// Raised whenever a function here changes, so that a program written for
/// another version stops instead of passing arguments that are not read.
#[no_mangle]
pub extern "C" fn aoi_version() -> i32 {
    4
}

/// The same for the wide samples: planes and flat numbers after those of
/// `encode`, legal actions and numbers for each, targets; then, for what the
/// expansion brought: how many of the planes are for it, how many of the flat
/// numbers (they come first), where its numbers begin among those of a player,
/// how many of the actions off the map are of the base game; then, for what
/// `ahead.rs` tells: the last so many numbers of a player, and of an action
/// before the two that name it; last, where the kind of an action is. Returns
/// a version of its own.
#[no_mangle]
pub extern "C" fn aoi_wide_sizes(out: *mut i32) -> i32 {
    let v = [XPLANE, SHARED + XFLAT, MOVES, NUMS, NTARGET, YPLANE, SHARED, BASE_PLAYER, NGLOBAL_BASE, TIME, STEPS, KINDS_AT];
    for (i, x) in v.into_iter().enumerate() {
        unsafe { *out.add(i) = x as i32 };
    }
    3
}

/// Which version of the numbers wide samples hold from now on, see
/// `acts::TOLD`. Returns the newest one there is.
#[no_mangle]
pub extern "C" fn aoi_told(version: i32) -> i32 {
    crate::acts::tell_all(version);
    crate::acts::TOLD
}

#[no_mangle]
pub extern "C" fn replay_new() -> *mut Replay {
    Box::into_raw(Box::default())
}

#[no_mangle]
pub extern "C" fn replay_free(r: *mut Replay) {
    drop(unsafe { Box::from_raw(r) });
}

/// Number of games added, or -1 if the file cannot be read.
#[no_mangle]
pub extern "C" fn replay_load(r: *mut Replay, path: *const c_char, lambda: f32, threads: i32) -> i64 {
    match unsafe { &mut *r }.load(text(path), lambda, threads as usize) {
        Ok(n) => n as i64,
        Err(e) => {
            eprintln!("{e}");
            -1
        }
    }
}

/// Share of the rows of wide samples that are positions beside the games, see
/// `record::Look`. Returns how many of those there are.
#[no_mangle]
pub extern "C" fn replay_aside(r: *mut Replay, share: f32) -> i64 {
    let r = unsafe { &mut *r };
    r.aside = share;
    r.asides() as i64
}

/// How rows are drawn from now on, see `Replay::draw`: each as the least used of
/// `fresh` random ones.
#[no_mangle]
pub extern "C" fn replay_fresh(r: *mut Replay, fresh: i32) {
    unsafe { &mut *r }.fresh = fresh.max(1) as usize;
}

#[no_mangle]
pub extern "C" fn replay_trim(r: *mut Replay, max: u64) {
    unsafe { &mut *r }.trim(max);
}

/// games, decisions, full decisions, rejected games
#[no_mangle]
pub extern "C" fn replay_stats(r: *const Replay, out: *mut u64) {
    let r = unsafe { &*r };
    for (i, x) in [r.games() as u64, r.decisions(), r.full_decisions(), r.rejected].into_iter().enumerate() {
        unsafe { *out.add(i) = x };
    }
}

/// Random samples; `wide`: with all inputs and targets, see `replay::Form`.
#[allow(clippy::too_many_arguments)]
fn sample(
    r: *const Replay,
    n: i32,
    seed: u64,
    threads: i32,
    full_share: f32,
    mix: [f32; 2],
    form: Form,
    x: *mut u16,
    policy: *mut u16,
    mask: *mut u8,
    target: *mut f32,
    occ: *mut u8,
) {
    let n = n as usize;
    let (inputs, targets) = form.sizes();
    let b = unsafe {
        Batch {
            x: std::slice::from_raw_parts_mut(x, n * inputs),
            policy: std::slice::from_raw_parts_mut(policy, n * NPOLICY),
            mask: std::slice::from_raw_parts_mut(mask, n * NPOLICY),
            target: std::slice::from_raw_parts_mut(target, n * targets),
            occ: std::slice::from_raw_parts_mut(occ, n * MAXP * CELLS),
        }
    };
    unsafe { &*r }.sample(n, seed, threads as usize, full_share, mix, form, b);
}

#[no_mangle]
pub extern "C" fn replay_sample(
    r: *const Replay,
    n: i32,
    seed: u64,
    threads: i32,
    full_share: f32,
    mix: f32,
    mix_points: f32,
    x: *mut u16,
    policy: *mut u16,
    mask: *mut u8,
    target: *mut f32,
    occ: *mut u8,
) {
    sample(r, n, seed, threads, full_share, [mix, mix_points], Form::Plain, x, policy, mask, target, occ);
}

#[no_mangle]
pub extern "C" fn replay_sample_wide(
    r: *const Replay,
    n: i32,
    seed: u64,
    threads: i32,
    full_share: f32,
    mix: f32,
    mix_points: f32,
    x: *mut u16,
    policy: *mut u16,
    mask: *mut u8,
    target: *mut f32,
    occ: *mut u8,
) {
    sample(r, n, seed, threads, full_share, [mix, mix_points], Form::Wide, x, policy, mask, target, occ);
}

/// Run rows of encoded inputs through the engine's own GPU backend, or that for
/// the Neural Engine if AOI_ANE is set (`rows` a multiple of 32 then), or the
/// processor's if AOI_CPU is, so that Python can compare it with PyTorch.
/// Returns 0 on success.
#[no_mangle]
pub extern "C" fn net_run(path: *const c_char, rows: i32, x: *const u16, out: *mut u16) -> i32 {
    use crate::net::{Gpu, Weights};
    let w = match Weights::read(text(path)) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let n = rows as usize;
    if std::env::var_os("AOI_CPU").is_some() {
        let x = unsafe { std::slice::from_raw_parts(x, n * w.arch.row()) };
        let y = crate::serve::bga::cpu::forward(&w, x);
        unsafe { std::slice::from_raw_parts_mut(out, y.len()) }.copy_from_slice(&y);
        return 0;
    }
    let neural = std::env::var_os("AOI_ANE").is_some();
    let g = if neural { Gpu::on_ane(&w, n, 1) } else { Gpu::new(&w, n, 1, 1) };
    let g = match g {
        Ok(g) => g,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    for i in 0..n {
        let row = g.input(0, i);
        let len = row.len();
        row.copy_from_slice(unsafe { std::slice::from_raw_parts(x.add(i * len), len) });
    }
    g.submit(0, n);
    g.wait(0);
    for i in 0..n {
        let y = g.output(0, i);
        unsafe { std::slice::from_raw_parts_mut(out.add(i * y.len()), y.len()) }.copy_from_slice(y);
    }
    0
}
