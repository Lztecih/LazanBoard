//! Policy/value network on the GPU or the Neural Engine: weight files, batched
//! asynchronous evaluation, and the reading of its outputs.

use crate::acts::{tell_all, LOCKS_AT, MOVES, NMOVES, NUMS, SHOWN, TIME_AT, TOLD};
use crate::ahead::TIME;
use crate::encode::*;
use crate::more::{BASE_PLAYER, SHARED, YPLANE, YPLAYER};
use crate::relate::{FIRST, XFLAT, XPLANE, XPLAYER};
use crate::state::*;
use std::cell::RefCell;
use std::ffi::{c_char, c_void};

pub use crate::encode::{NOUT, VALUE_OUT};
const MAGIC: u32 = 0x414F_4931; // "AOI1"
const MAGIC2: u32 = 0x414F_4932; // "AOI2": more numbers in the head

extern "C" {
    fn gpu_new(shape: *const i32, batch: i32, lanes: i32, sizes: i32) -> *mut c_void;
    fn gpu_load(h: *mut c_void, w: *const f32, count: usize) -> usize;
    fn gpu_row(h: *mut c_void, lane: i32, i: i32) -> *mut u16;
    fn gpu_output(h: *mut c_void, lane: i32) -> *mut u16;
    fn gpu_submit(h: *mut c_void, lane: i32, rows: i32);
    fn gpu_wait(h: *mut c_void, lane: i32);
    fn gpu_free(h: *mut c_void);
    fn rows_new(shape: *const i32, source: *const c_char, batch: i32, lanes: i32) -> *mut c_void;
    fn rows_load(h: *mut c_void, w: *const f32, count: usize) -> usize;
    fn rows_row(h: *mut c_void, lane: i32, i: i32) -> *mut u16;
    fn rows_output(h: *mut c_void, lane: i32) -> *mut u16;
    fn rows_submit(h: *mut c_void, lane: i32, rows: i32);
    fn rows_wait(h: *mut c_void, lane: i32);
    fn rows_free(h: *mut c_void);
    fn ane_new(shape: *const i32, batch: i32, lanes: i32) -> *mut c_void;
    fn ane_load(h: *mut c_void, w: *const f32, count: usize) -> usize;
    fn ane_row(h: *mut c_void, lane: i32, i: i32) -> *mut u16;
    fn ane_output(h: *mut c_void, lane: i32) -> *mut u16;
    fn ane_open(h: *mut c_void, lane: i32, rows: i32);
    fn ane_block(h: *mut c_void, lane: i32, at: i32, n: i32, x: *const u16, wide: *mut u16);
    fn ane_submit(h: *mut c_void, lane: i32, rows: i32);
    fn ane_wait(h: *mut c_void, lane: i32);
    fn ane_free(h: *mut c_void);
    /// Of the system: the queue null stands for the one that suits the caller.
    fn dispatch_apply_f(n: usize, queue: *const c_void, context: *mut c_void, work: unsafe extern "C" fn(*mut c_void, usize));
}

/// Size of the network: hex channels, residual hex blocks, channels handed to
/// the trunk, trunk width, trunk layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arch {
    pub channels: i32,
    pub blocks: i32,
    pub squeeze: i32,
    pub width: i32,
    pub layers: i32,
    /// Hex planes and flat numbers it is shown: those of `encode`, or those of
    /// `relate` as well.
    pub planes: i32,
    pub flat: i32,
    /// Width of the layers that judge every legal action by what it brings
    /// (`acts.rs`), 0 for none; whether the trunk sees these actions, too.
    pub acts: i32,
    pub pool: i32,
    /// Whether the trunk also scales what these layers find.
    pub gate: i32,
    /// Width and number of the layers that read every player with the same
    /// weights, 0 for none. The values of a player are then read there, too.
    pub seats: i32,
    pub seat_layers: i32,
    /// Which version of the numbers in `acts` and `relate` it was taught with.
    pub told: i32,
    /// Whether it has seen the pieces of "Future & Past". One that has not
    /// plays the base game only.
    pub exp: i32,
    /// 1: the network of aoi/model3.py, a row of `width` numbers for each player
    /// and `layers` layers with the same weights for all of them. `seats` is
    /// then the width of the layer that reads the map as a player sees it,
    /// `seat_layers` that of the last one before the forecast.
    pub rows: i32,
}

/// Inputs of one player among the flat ones: in `encode`, and in `relate`.
pub const PER_SEAT: usize = 219;
pub const PER_SEAT_X: usize = XPLAYER;
/// Width of the last layer before a player's own values.
const OWN: usize = 128;
/// Parts of the map that are looked at for each player, see `View` in aoi/model3.py.
pub const MASKS: usize = 4;

impl Default for Arch {
    fn default() -> Arch {
        Arch {
            channels: 32,
            blocks: 2,
            squeeze: 4,
            width: 1024,
            layers: 4,
            planes: NPLANE as i32,
            flat: NFLAT as i32,
            acts: 0,
            pool: 0,
            gate: 0,
            seats: 0,
            seat_layers: 0,
            told: 0,
            exp: 0,
            rows: 0,
        }
    }
}

impl Arch {
    /// Number of weights, in the order `gpu_load` reads them.
    pub fn count(&self) -> usize {
        let (c, w, sq) = (self.channels as usize, self.width as usize, self.squeeze as usize);
        let dense = |a: usize, b: usize| a * b + b;
        let conv = |a: usize, b: usize, k: usize| a * b * k * k + b;
        let (planes, flat, d) = (self.planes as usize, self.flat as usize, self.acts as usize);
        if self.rows > 0 {
            let (own, shared, legal) = (PER_SEAT + PER_SEAT_X, FIRST - MAXP * PER_SEAT, flat - FIRST - MAXP * PER_SEAT_X);
            let (eye, far, told) = (self.seats as usize, self.seat_layers as usize, VALUE_OUT / MAXP);
            return conv(planes, c, 3) + dense(flat, c) + self.blocks as usize * 2 * conv(c, c, 3) + conv(c, sq, 1)
                + SHOWN * d + 2 * d * w + (legal + sq * CELLS + own + shared) * w
                + dense(MASKS * (planes + 3 + c + 1), eye) + eye * w + MAXP * w
                + self.layers as usize * (w * w + dense(2 * w, w))
                + dense(w, c) + conv(c, PLANES, 1) + dense(w, NGLOBAL)
                + dense(w, far) + dense(far, told) + dense(2 * own, told)
                + dense(w, d) + dense(d, d) + dense(d, 1);
        }
        let (e, deep) = (self.seats as usize, self.seat_layers as usize);
        let gates = 1 + self.gate as usize;
        let acts = if d > 0 { SHOWN * d + 2 * d * w * self.pool as usize + gates * dense(w, d) + dense(d, d) + dense(d, 1) } else { 0 };
        let seats = if e > 0 {
            (PER_SEAT + PER_SEAT_X + FIRST - MAXP * PER_SEAT + MAXP) * 2 * e
                + dense(2 * e, e)
                + deep * (e * 2 * e + dense(e, 2 * e) + dense(2 * e, e))
                + MAXP * e * w
                + dense(w, OWN)
                + dense(e, OWN)
                + dense(OWN, VALUE_OUT / MAXP)
        } else {
            0
        };
        acts + seats
            + conv(planes, c, 3)
            + dense(flat, c)
            + self.blocks as usize * 2 * conv(c, c, 3)
            + conv(c, sq, 1)
            + dense(flat + sq * CELLS, w)
            + self.layers as usize * dense(w, w)
            + dense(w, c)
            + conv(c, PLANES, 1)
            + dense(w, NGLOBAL)
            + dense(w, 256)
            + dense(256, VALUE_OUT)
    }

    /// Length of an input row.
    pub fn row(&self) -> usize {
        self.planes as usize * CELLS + self.flat as usize + if self.acts > 0 { NMOVES } else { 0 }
    }

    /// Length of an answer: policy, values, then what the actions got on top.
    pub fn out(&self) -> usize {
        NOUT + if self.acts > 0 { MOVES } else { 0 }
    }

    fn shape(&self) -> [i32; 24] {
        [
            self.planes,
            crate::hex::ROWS as i32,
            GW as i32,
            self.flat,
            self.channels,
            self.blocks,
            self.squeeze,
            self.width,
            self.layers,
            PLANES as i32,
            NGLOBAL as i32,
            VALUE_OUT as i32,
            MOVES as i32,
            NUMS as i32,
            self.acts,
            self.pool,
            self.gate,
            self.seats,
            self.seat_layers,
            MAXP as i32,
            PER_SEAT as i32,
            PER_SEAT_X as i32,
            FIRST as i32,
            self.rows,
        ]
    }
}

/// The weights of an older network with room for what has been added to its
/// inputs since. What they add is 0, so it plays as it did. Before "Future &
/// Past" (`exp` 0) its pieces were missing, before version 3 what `ahead.rs`
/// tells.
fn widen(arch: Arch, w: &[f32]) -> Option<(Arch, Vec<f32>)> {
    struct Copy<'a> {
        left: &'a [f32],
        out: Vec<f32>,
    }
    impl Copy<'_> {
        fn keep(&mut self, n: usize) -> Option<()> {
            self.rows(1, n, n, |i| i)
        }
        /// `old` pieces of `size` numbers become `new` ones, each going to its place.
        fn rows(&mut self, size: usize, old: usize, new: usize, to: impl Fn(usize) -> usize) -> Option<()> {
            let (now, left) = (self.left.get(..size * old)?, &self.left[size * old..]);
            let at = self.out.len();
            self.out.resize(at + size * new, 0.0);
            for (i, x) in now.chunks_exact(size).enumerate() {
                self.out[at + size * to(i)..][..size].copy_from_slice(x);
            }
            self.left = left;
            Some(())
        }
    }
    let wide = arch.planes as usize != NPLANE;
    let (c, sq, w1) = (arch.channels as usize, arch.squeeze as usize, arch.width as usize);
    let (d, e) = (arch.acts as usize, arch.seats as usize);
    let new = if wide { Arch { planes: (NPLANE + XPLANE) as i32, flat: (FIRST + XFLAT) as i32, ..arch } } else { arch };
    let (flat, wider) = (arch.flat as usize, new.flat as usize);
    // what it was shown: shared numbers of the expansion, numbers of a player,
    // legal actions off the map, numbers of an action
    let taught = arch.exp > 0;
    let extra = if taught { SHARED } else { 0 };
    let player = if taught { BASE_PLAYER + YPLAYER } else { BASE_PLAYER };
    let globals = if taught { NGLOBAL } else { NGLOBAL_BASE };
    let shown = if taught { TIME_AT } else { TIME_AT - 2 };
    // the flat numbers: those of `encode` and the shared ones, of each player,
    // the legal actions off the map, how many there are of each kind
    let place = |i: usize| {
        let (first, more) = (NFLAT + extra, MAXP * player);
        match i {
            _ if i < first => i,
            _ if i < first + more => FIRST + (i - first) / player * XPLAYER + (i - first) % player,
            _ if i < first + more + globals => FIRST + MAXP * XPLAYER + i - first - more,
            _ => FIRST + MAXP * XPLAYER + NGLOBAL + i - first - more - globals,
        }
    };
    let mut a = Copy { left: w, out: Vec::with_capacity(new.count()) };
    for _ in 0..c {
        a.rows(9, arch.planes as usize, new.planes as usize, |i| i)?;
    }
    a.keep(c)?;
    a.rows(c, flat, wider, place)?;
    a.keep(c + arch.blocks as usize * 2 * (c * c * 9 + c) + c * sq + sq)?;
    a.rows(w1, flat, wider, place)?;
    a.keep((sq * CELLS + 1) * w1)?;
    if d > 0 {
        for _ in 0..d {
            a.rows(1, shown, SHOWN, |i| if taught || i < LOCKS_AT { i } else { i + 2 })?;
        }
        a.keep(2 * d * w1 * arch.pool as usize)?;
    }
    if e > 0 {
        a.rows(2 * e, PER_SEAT + player, PER_SEAT + XPLAYER, |i| i)?;
        let shared = NFLAT - MAXP * PER_SEAT;
        a.rows(2 * e, shared + extra, shared + SHARED, |i| i)?;
        let deep = arch.seat_layers as usize * (4 * e * e + 2 * e + 2 * e * e + e);
        a.keep(MAXP * 2 * e + 2 * e * e + e + deep + MAXP * e * w1)?;
    }
    a.keep(arch.layers as usize * (w1 * w1 + w1) + w1 * c + c + c * PLANES + PLANES)?;
    for _ in 0..w1 + 1 {
        a.rows(1, globals, NGLOBAL, |i| i)?;
    }
    a.keep(a.left.len())?;
    (a.out.len() == new.count()).then_some((new, a.out))
}

/// Weight file: magic, 5 architecture numbers, input sizes, count, floats.
pub struct Weights {
    pub arch: Arch,
    pub w: Vec<f32>,
}

impl Weights {
    pub fn read(path: &str) -> std::io::Result<Weights> {
        Self::decode(path, &std::fs::read(path)?)
    }

    pub fn from_bytes(b: &[u8]) -> std::io::Result<Weights> {
        Self::decode("embedded AOI model", b)
    }

    /// The file for these weights.
    pub fn to_bytes(&self) -> Vec<u8> {
        let a = &self.arch;
        let mut head = vec![MAGIC2 as i32, a.channels, a.blocks, a.squeeze, a.width, a.layers, a.planes, a.flat];
        head.extend([a.acts, a.pool, a.gate, a.seats, a.seat_layers, a.told, a.exp, a.rows, self.w.len() as i32]);
        head.iter().flat_map(|x| x.to_le_bytes()).chain(self.w.iter().flat_map(|x| x.to_le_bytes())).collect()
    }

    fn decode(path: &str, b: &[u8]) -> std::io::Result<Weights> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{path}: {m}"));
        if b.len() < 36 || b.len() % 4 != 0 {
            return Err(bad("truncated"));
        }
        let int = |i: usize| i32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        // the head: magic, 5 numbers of the shape, input sizes, (acts, pool,
        // gate, seats, seat_layers, version of the inputs, whether it knows the
        // expansion, whether every player has a row of his own),
        // number of weights
        let head = match int(0) as u32 {
            MAGIC => 9,
            MAGIC2 if b.len() >= 68 => 17,
            _ => return Err(bad("not a weight file")),
        };
        let more = |i: usize| if head > 9 { int(i) } else { 0 };
        // the sizes of `encode` alone and with all the rest, those before
        // `ahead.rs`, and those before the expansion
        let known = [(NPLANE, NFLAT), (NPLANE + XPLANE, FIRST + XFLAT)];
        let timeless = (NPLANE + XPLANE, FIRST + XFLAT - MAXP * TIME);
        let before = (NPLANE + XPLANE - YPLANE, NFLAT + XFLAT - MAXP * (YPLAYER + TIME) - (NGLOBAL - NGLOBAL_BASE));
        let arch = Arch {
            channels: int(1),
            blocks: int(2),
            squeeze: int(3),
            width: int(4),
            layers: int(5),
            planes: int(6),
            flat: int(7),
            acts: more(8),
            pool: more(9),
            gate: more(10),
            seats: more(11),
            seat_layers: more(12),
            told: more(13),
            exp: more(14),
            rows: more(15),
        };
        let size = (arch.planes as usize, arch.flat as usize);
        let odd = arch.acts.max(arch.seats) > 0 && size == known[0]
            || !matches!(arch.told, 0..=2 | 4..=TOLD)
            || arch.exp != (size == known[1] || size == timeless) as i32
            || size == timeless && arch.told > 2
            || !(0..=1).contains(&arch.rows)
            || arch.rows > 0 && (size != known[1] || arch.told < 4 || arch.acts < 1 || arch.seats < 1 || arch.seat_layers < 1);
        if odd || !known.contains(&size) && size != timeless && size != before {
            return Err(bad("made for another input encoding"));
        }
        let count = int(head - 1) as usize;
        if b.len() != 4 * head + 4 * count {
            return Err(bad("wrong length"));
        }
        let w: Vec<f32> = b[4 * head..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let old = arch.exp == 0 || size == timeless;
        let (arch, w) = if old { widen(arch, &w).ok_or_else(|| bad("wrong length"))? } else { (arch, w) };
        // who reads a network shows it the numbers it was taught with
        tell_all(arch.told);
        Ok(Weights { arch, w })
    }
}

/// Where a network runs.
struct Place {
    load: unsafe extern "C" fn(*mut c_void, *const f32, usize) -> usize,
    row: unsafe extern "C" fn(*mut c_void, i32, i32) -> *mut u16,
    output: unsafe extern "C" fn(*mut c_void, i32) -> *mut u16,
    submit: unsafe extern "C" fn(*mut c_void, i32, i32),
    wait: unsafe extern "C" fn(*mut c_void, i32),
    free: unsafe extern "C" fn(*mut c_void),
}


static METAL: Place =
    Place { load: gpu_load, row: gpu_row, output: gpu_output, submit: gpu_submit, wait: gpu_wait, free: gpu_free };
/// The GPU for the network of aoi/model3.py: a third faster, and hardly any work for the processor.
static KERNELS: Place =
    Place { load: rows_load, row: rows_row, output: rows_output, submit: rows_submit, wait: rows_wait, free: rows_free };
static NEURAL: Place =
    Place { load: ane_load, row: ane_row, output: ane_output, submit: ane_submit, wait: ane_wait, free: ane_free };
static DUMMY: Place =
    Place { load: dummy_load, row: dummy_row, output: dummy_output, submit: dummy_submit, wait: dummy_wait, free: dummy_free };

/// Stands in for a network in tests, and where the speed of everything else is
/// measured. Its answers are random, but depend on nothing except the inputs.
struct Dummy {
    batch: usize,
    /// Lengths of a row and of an answer.
    nin: usize,
    nout: usize,
    input: Vec<u16>,
    output: Vec<u16>,
    table: Vec<u16>,
}

unsafe extern "C" fn dummy_load(_: *mut c_void, _: *const f32, count: usize) -> usize {
    count
}
unsafe extern "C" fn dummy_row(h: *mut c_void, lane: i32, i: i32) -> *mut u16 {
    let d = h as *mut Dummy;
    let at = (lane as usize * (*d).batch + i as usize) * (*d).nin;
    (*d).input.as_mut_ptr().add(at)
}
unsafe extern "C" fn dummy_output(h: *mut c_void, lane: i32) -> *mut u16 {
    let d = h as *mut Dummy;
    (*d).output.as_mut_ptr().add(lane as usize * (*d).batch * (*d).nout)
}
unsafe extern "C" fn dummy_submit(h: *mut c_void, lane: i32, rows: i32) {
    let table = &(*(h as *mut Dummy)).table;
    let (nin, nout) = ((*(h as *mut Dummy)).nin, (*(h as *mut Dummy)).nout);
    for i in 0..rows {
        let x = dummy_row(h, lane, i);
        let mut sum = [7u64, 77, 777, 7777];
        let mix = |a: u64, w: u64| (a ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
        for k in 0..nin / 16 {
            for (j, a) in sum.iter_mut().enumerate() {
                *a = mix(*a, (x.add(16 * k + 4 * j) as *const u64).read_unaligned());
            }
        }
        if nin > NIN {
            (nin / 16 * 16..nin).for_each(|k| sum[0] = mix(sum[0], *x.add(k) as u64));
        }
        let hash = sum.iter().fold(0u64, |a, &w| (a.rotate_left(17) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 20;
        let out = std::slice::from_raw_parts_mut(dummy_output(h, lane).add(i as usize * nout), nout);
        out.copy_from_slice(&table[hash as usize % (table.len() - nout)..][..nout]);
        // values are smaller than the logits of a policy
        for y in &mut out[NPOLICY..NOUT] {
            *y = half(unhalf(*y) * 0.1);
        }
    }
}
unsafe extern "C" fn dummy_wait(_: *mut c_void, _: i32) {}
unsafe extern "C" fn dummy_free(h: *mut c_void) {
    drop(Box::from_raw(h as *mut Dummy));
}

/// Do pieces 0 .. n of some work on all cores.
fn share(n: usize, work: &(dyn Fn(usize) + Sync)) {
    unsafe extern "C" fn call(work: *mut c_void, i: usize) {
        (*(work as *const &(dyn Fn(usize) + Sync)))(i)
    }
    let mut work = work;
    unsafe { dispatch_apply_f(n, std::ptr::null(), &mut work as *mut _ as *mut c_void, call) }
}

/// Memory of which every piece of some shared work takes another part.
struct Shared(*mut u16);
unsafe impl Sync for Shared {}

/// One network on the GPU, or on the Neural Engine. Several lanes can be in
/// flight at once.
pub struct Gpu {
    h: *mut c_void,
    at: &'static Place,
    pub batch: usize,
    pub lanes: usize,
    pub arch: Arch,
}

// The Objective-C side guards the shared graph with a lock; every lane is used
// by one thread at a time.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    /// `sizes`: also prepare batches of 1/2, 1/4, .. of the full size, for
    /// callers that cannot always fill one. With AOI_GRAPH set in the
    /// environment every network is left to MPSGraph, to compare the two.
    pub fn new(weights: &Weights, batch: usize, lanes: usize, sizes: usize) -> Result<Gpu, String> {
        let shape = weights.arch.shape();
        let source = concat!(include_str!("rows.metal"), "\0").as_ptr() as *const c_char;
        let own = std::env::var_os("AOI_GRAPH").is_none();
        let h = if own { unsafe { rows_new(shape.as_ptr(), source, batch as i32, lanes as i32) } } else { std::ptr::null_mut() };
        let (h, at) = match h.is_null() {
            true => (unsafe { gpu_new(shape.as_ptr(), batch as i32, lanes as i32, sizes as i32) }, &METAL),
            false => (h, &KERNELS),
        };
        if h.is_null() {
            return Err("no Metal GPU".into());
        }
        let g = Gpu { h, at, batch, lanes, arch: weights.arch };
        g.load(weights)?;
        Ok(g)
    }

    /// The same on the Neural Engine. `batch`: a multiple of 32; partly filled
    /// batches take as long as full ones.
    pub fn on_ane(weights: &Weights, batch: usize, lanes: usize) -> Result<Gpu, String> {
        let shape = weights.arch.shape();
        let h = unsafe { ane_new(shape.as_ptr(), batch as i32, lanes as i32) };
        if h.is_null() {
            return Err("no Neural Engine, or a batch size it cannot take".into());
        }
        let g = Gpu { h, at: &NEURAL, batch, lanes, arch: weights.arch };
        g.load(weights)?;
        Ok(g)
    }

    /// No network at all: random answers from a stand-in.
    pub fn dummy(batch: usize, lanes: usize) -> Gpu {
        let mut rng = crate::rng::Rng::new(11);
        let table = (0..65521).map(|_| half(2.5 * rng.gumbel())).collect();
        let d = Dummy { batch, nin: NIN, nout: NOUT, input: vec![0; batch * lanes * NIN], output: vec![0; batch * lanes * NOUT], table };
        let arch = Arch { channels: 0, blocks: 0, squeeze: 0, width: 0, layers: 0, ..Arch::default() };
        Gpu { h: Box::into_raw(Box::new(d)) as *mut c_void, at: &DUMMY, batch, lanes, arch }
    }

    /// The same, but it is shown all that the network of aoi/model3.py is: to measure
    /// the speed of everything else.
    pub fn dummy_wide(batch: usize, lanes: usize) -> Gpu {
        let mut rng = crate::rng::Rng::new(11);
        let table = (0..65521).map(|_| half(2.5 * rng.gumbel())).collect();
        let arch = Arch {
            channels: 0, blocks: 0, squeeze: 0, width: 0, layers: 0,
            planes: (NPLANE + XPLANE) as i32, flat: (FIRST + XFLAT) as i32,
            acts: 1, pool: 1, told: TOLD, exp: 1, rows: 1, ..Arch::default()
        };
        let (nin, nout) = (arch.row(), arch.out());
        let d = Dummy { batch, nin, nout, input: vec![0; batch * lanes * nin], output: vec![0; batch * lanes * nout], table };
        Gpu { h: Box::into_raw(Box::new(d)) as *mut c_void, at: &DUMMY, batch, lanes, arch }
    }

    /// Replace the weights; batches already submitted finish with the old ones.
    pub fn load(&self, weights: &Weights) -> Result<(), String> {
        if weights.arch != self.arch {
            return Err(format!("network shape changed: {:?} to {:?}", self.arch, weights.arch));
        }
        let need = unsafe { (self.at.load)(self.h, weights.w.as_ptr(), weights.w.len()) };
        if need == 0 {
            return Err("the Neural Engine did not take the network".into());
        }
        if need != weights.w.len() {
            return Err(format!("{} weights given, {need} needed", weights.w.len()));
        }
        Ok(())
    }

    /// Input row `i` of a lane. Rows must be written in order, 0, 1, 2, ..: on
    /// the Neural Engine a row is gone once the next one is asked for.
    #[allow(clippy::mut_from_ref)]
    pub fn input(&self, lane: usize, i: usize) -> &mut [u16] {
        assert!(lane < self.lanes && i < self.batch);
        unsafe { std::slice::from_raw_parts_mut((self.at.row)(self.h, lane as i32, i as i32), self.arch.row()) }
    }

    pub fn output(&self, lane: usize, i: usize) -> &[u16] {
        assert!(lane < self.lanes && i < self.batch);
        let n = self.arch.out();
        unsafe { std::slice::from_raw_parts((self.at.output)(self.h, lane as i32).add(i * n), n) }
    }

    /// Write the first `rows` rows of a lane, on several threads if there are
    /// many: `row` fills row i.
    pub fn fill(&self, lane: usize, rows: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync)) {
        assert!(lane < self.lanes && rows <= self.batch);
        let neural = std::ptr::eq(self.at, &NEURAL);
        if rows < 16 {
            return (0..rows).for_each(|i| row(i, self.input(lane, i)));
        }
        if !neural {
            return share(rows.div_ceil(4), &|k| (4 * k..rows.min(4 * k + 4)).for_each(|i| row(i, self.input(lane, i))));
        }
        // the Neural Engine takes blocks of 32
        let (nin, flat) = (self.arch.row(), self.arch.flat as usize);
        thread_local!(static ROOM: RefCell<(Vec<u16>, Vec<u16>)> = const { RefCell::new((Vec::new(), Vec::new())) });
        ROOM.with_borrow_mut(|(x, wide)| {
            let room = rows.next_multiple_of(32);
            x.resize(room * nin, 0);
            wide.resize(room * flat, 0);
            // every piece of work has its own part of both
            let (x, wide) = (Shared(x.as_mut_ptr()), Shared(wide.as_mut_ptr()));
            let (x, wide) = (&x, &wide);
            share(rows.div_ceil(4), &|k| {
                (4 * k..rows.min(4 * k + 4)).for_each(|i| row(i, unsafe { std::slice::from_raw_parts_mut(x.0.add(i * nin), nin) }))
            });
            unsafe { ane_open(self.h, lane as i32, rows as i32) }
            share(rows.div_ceil(32), &|k| unsafe {
                let (at, n) = (32 * k, 32.min(rows - 32 * k));
                ane_block(self.h, lane as i32, at as i32, n as i32, x.0.add(at * nin), wide.0.add(at * flat))
            });
        });
    }

    /// Start the evaluation of the first `rows` rows of a lane.
    pub fn submit(&self, lane: usize, rows: usize) {
        assert!(lane < self.lanes && rows <= self.batch);
        unsafe { (self.at.submit)(self.h, lane as i32, rows as i32) }
    }

    pub fn wait(&self, lane: usize) {
        unsafe { (self.at.wait)(self.h, lane as i32) }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { (self.at.free)(self.h) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acts::tell_here;
    use crate::late::fill;
    use crate::rng::Rng;
    use crate::state::{Config, State};

    /// Positions out of random games. Made-up numbers will not do: our own kernels leave out empty seats, which
    /// always come last, and answer as they like where that is not so.
    fn positions(rng: &mut Rng, n: usize) -> Vec<(State, Vec<u16>)> {
        let mut found = vec![];
        while found.len() < n {
            let cfg = Config { players: 2 + rng.below(4) as u8, draft: rng.below(5) as u8, map: 0, exp: rng.below(2) as u8 };
            let mut st = State::new(cfg, rng);
            let mut legal = vec![];
            while !st.over() && found.len() < n {
                st.legal(&mut legal);
                if legal.len() > 1 && rng.below(20) == 0 {
                    found.push((st.clone(), legal.clone()));
                }
                st.apply(legal[rng.below(legal.len())] as usize);
            }
        }
        found
    }

    /// Replacing the network while batches are in flight must not change
    /// their results (its weights once were freed too early).
    #[test]
    fn loading_does_not_disturb_running_batches() {
        let rows = Arch {
            width: 512, planes: (NPLANE + XPLANE) as i32, flat: (FIRST + XFLAT) as i32,
            acts: 64, pool: 1, seats: 128, seat_layers: 192, told: TOLD, exp: 1, rows: 1, ..Arch::default()
        };
        [Arch::default(), rows].into_iter().for_each(loading);
    }

    fn loading(arch: Arch) {
        let mut rng = Rng::new(3);
        let w = Weights { arch, w: (0..arch.count()).map(|_| (rng.unit() - 0.5) * 0.05).collect() };
        let (batch, lanes) = (256, 12);
        let g = Gpu::new(&w, batch, lanes, 1).unwrap();
        tell_here(arch.told);
        for (i, (st, legal)) in positions(&mut rng, batch).iter().enumerate() {
            for lane in 0..lanes {
                fill(st, legal, g.input(lane, i));
            }
        }
        g.submit(0, batch);
        g.wait(0);
        let want: Vec<Vec<u16>> = (0..batch).map(|i| g.output(0, i).to_vec()).collect();
        let done = std::sync::atomic::AtomicBool::new(false);
        let wrong = std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..8 {
                    g.load(&w).unwrap();
                }
                done.store(true, std::sync::atomic::Ordering::Relaxed);
            });
            (0..lanes).for_each(|l| g.submit(l, batch));
            let (mut wrong, mut lane) = (0, 0);
            while !done.load(std::sync::atomic::Ordering::Relaxed) {
                g.wait(lane);
                wrong += (0..batch).filter(|&i| g.output(lane, i) != want[i]).count();
                g.submit(lane, batch);
                lane = (lane + 1) % lanes;
            }
            (0..lanes).for_each(|l| g.wait(l));
            wrong
        });
        assert_eq!(wrong, 0);
    }
}
