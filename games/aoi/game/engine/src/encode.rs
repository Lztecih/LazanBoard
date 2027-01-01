//! Turns a position into network inputs, seen by the player who must decide.
//!
//! Two blocks, both written as half-precision floats:
//!   * hex planes on a 9 x 17 axial grid, so a 3x3 kernel covers the six
//!     neighbours of a hex;
//!   * a flat vector with players, tiles and the pending decision.
//! Player slot 0 is the decider, the others follow in this round's turn order.
//! The hidden area tile of the 2-player game is only shown from round 6 on.

use crate::data::*;
use crate::hex::*;
use crate::state::*;
use std::cell::RefCell;
use std::sync::OnceLock;

pub const GW: usize = 17;
pub const CELLS: usize = ROWS * GW;

/// Cell of a hex in the axial grid.
pub const fn cell(i: usize) -> usize {
    let (r, c) = rc(i);
    r * GW + 4 + c - (r - (r & 1)) / 2
}

const fn cells() -> [u16; N] {
    let mut t = [0u16; N];
    let mut i = 0;
    while i < N {
        t[i] = cell(i) as u16;
        i += 1;
    }
    t
}
pub static CELL: [u16; N] = cells();

/// Entries of a table that needs no check for the indices of `each`, more than there are hexes.
pub(crate) const HEXES: usize = 128;
/// `CELL` like that.
pub(crate) static AT: [u8; HEXES] = {
    let mut t = [0; HEXES];
    let mut i = 0;
    while i < N {
        t[i] = cell(i) as u8;
        i += 1;
    }
    t
};

/// Cells in whole steps of 16.
const STEPS: usize = CELLS.next_multiple_of(16);

/// For every cell the sum of the values of those hexes of `from` that touch it: on this grid the
/// six neighbours always lie at the same distances, and across its edges there are no hexes.
#[inline(always)]
fn around(from: Mask, value: impl Fn(usize) -> u8) -> [u8; STEPS] {
    // with a row before the first and one after the last
    let mut v = [0; GW + STEPS + GW];
    each(from, |x| v[GW + AT[x] as usize] = value(x));
    let mut sum = [0; STEPS];
    // 16 cells in one number: six values of a building never fill a byte
    for (k, sum) in sum.chunks_exact_mut(16).enumerate() {
        let at = |far: usize| u128::from_le_bytes(v[16 * k + far..][..16].try_into().unwrap());
        let all = at(0) + at(1) + at(GW - 1) + at(GW + 1) + at(2 * GW - 1) + at(2 * GW);
        sum.copy_from_slice(&all.to_le_bytes());
    }
    sum
}

/// Policy output layout: 13 hex planes on the grid, then the global actions.
pub const NGLOBAL: usize = NACT - G0;
/// Those of the base game, which come first.
pub const NGLOBAL_BASE: usize = NACT_BASE - G0;
pub const NPOLICY: usize = PLANES * CELLS + NGLOBAL;
/// Values, and all numbers a network gives for a position.
pub const VALUE_OUT: usize = 15;
pub const NOUT: usize = NPOLICY + VALUE_OUT;

#[inline(always)]
pub fn policy_index(a: usize) -> usize {
    if a < G0 {
        (a / N) * CELLS + CELL[a % N] as usize
    } else {
        a - G0 + PLANES * CELLS
    }
}

pub const NPLANE: usize = 61;
pub const NFLAT: usize = 1871;
pub const NIN: usize = NPLANE * CELLS + NFLAT;

/// Points still to come, on average, at the start of round 0..=6 and after the
/// end; the network predicts the difference from this.
pub const VP_LEFT: [f32; 8] = [135.0, 130.0, 122.0, 110.0, 95.0, 75.0, 50.0, 0.0];

const ONE: u16 = 0x3C00;

/// f32 to IEEE half precision, by the processor's own instruction (the program
/// only runs on Apple chips).
#[inline(always)]
pub fn half(x: f32) -> u16 {
    let h: u32;
    unsafe {
        std::arch::asm!("fcvt {v:h}, {v:s}", "fmov {h:w}, {v:s}", v = inout(vreg) x => _, h = lateout(reg) h,
            options(pure, nomem, nostack, preserves_flags));
    }
    h as u16
}

#[inline(always)]
pub fn unhalf(h: u16) -> f32 {
    let x: f32;
    unsafe {
        std::arch::asm!("fmov {v:s}, {h:w}", "fcvt {v:s}, {v:h}", h = in(reg) h as u32, v = lateout(vreg) x,
            options(pure, nomem, nostack, preserves_flags));
    }
    x
}

/// `half` for tables, which the compiler works out; for 0 and numbers from 1/16384 on.
pub(crate) const fn half_of(x: f32) -> u16 {
    let b = x.to_bits();
    // 13 digits less, rounded to an even one in the middle, and another zero for the exponent
    let r = (b + 0xFFF + (b >> 13 & 1)) >> 13;
    if b == 0 { 0 } else { (r - ((127 - 15) << 10)) as u16 }
}

/// Small whole numbers over `D`: `half(x as f32 / D as f32)`.
struct Over<const D: usize>;

impl<const D: usize> Over<D> {
    const OF: &'static [u16; 256] = &{
        let mut t = [0; 256];
        let mut i = 0;
        while i < t.len() {
            t[i] = half_of(i as f32 / D as f32);
            i += 1;
        }
        t
    };
}

/// `half(x as f32 * 0.2)` for a sum of power.
static FIFTHS: [u16; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < t.len() {
        t[i] = half_of(i as f32 * 0.2);
        i += 1;
    }
    t
};

/// Seats in slot order: the decider first, then the others in turn order.
pub fn slots(st: &State) -> [usize; MAXP] {
    let n = st.n();
    let me = st.to_move();
    let mut out = [usize::MAX; MAXP];
    let at = (0..n).find(|&i| st.order[i] as usize == me).unwrap_or(0);
    for k in 0..n {
        out[k] = st.order[(at + k) % n] as usize;
    }
    out
}

/// From 0 river hexes to 5: 3 by steps of sailing, 1 by a competency, and 1 by a bonus tile or to
/// see what another step would bring.
const RANGES: usize = 6;

/// For every hex those beside it and those across up to 0, 1, .. hexes of river: what
/// `State::beside` and `State::by_sail` say of it together, but for bridges.
fn across(map: u8) -> &'static [[Mask; HEXES]; RANGES] {
    static TABLES: OnceLock<[[[Mask; HEXES]; RANGES]; 2]> = OnceLock::new();
    let make = |side: u8| {
        let river = crate::map::map(side).river;
        let mut t = [[0; HEXES]; RANGES];
        t[0][..N].copy_from_slice(&NEXT_TO);
        for s in 1..RANGES {
            t[s] = t[s - 1].map(|near| near | expand(near & river));
        }
        t
    };
    &TABLES.get_or_init(|| [make(0), make(1)])[map as usize]
}

/// A group of a player's buildings, and what counts when it is to be a city.
#[derive(Clone, Copy)]
pub(crate) struct Group {
    pub at: Mask,
    /// The hexes beside it, see `State::beside`.
    pub by: Mask,
    /// Buildings with their annexes, and their power with that of bridges.
    pub count: u8,
    pub power: u8,
    /// How many buildings are asked for.
    pub need: u8,
    /// Is some of it in a city, is all of it?
    pub city: bool,
    pub done: bool,
}

/// Buildings that count as one area, or some of them; what they are in reach of by the measure
/// for areas, and with one more step of sailing. Of the hexes in reach only those on land count.
#[derive(Clone, Copy)]
pub(crate) struct Part {
    pub at: Mask,
    pub near: Mask,
    further: Mask,
}

/// How many are above each level of a discipline, and how many on it: a digit of four bits for
/// every level. The neutral player of a game for two counts too.
#[derive(Clone, Copy)]
pub(crate) struct Levels {
    above: u64,
    on: u64,
}

impl Levels {
    /// Level 0 brings nothing, as if three were above it, whoever is.
    const NOBODY: Levels = Levels { above: 3, on: 0 };

    #[inline(always)]
    fn add(&mut self, level: u8) {
        let on = 1 << (4 * level.min(15));
        self.above += (on - 1) & 0x1111_1111_1111_1110;
        self.on += on;
    }
    #[inline(always)]
    pub(crate) fn at(&self, level: u8) -> (usize, usize) {
        let digit = |x: u64| (x >> (4 * level) & 15) as usize;
        (digit(self.above), digit(self.on))
    }
}

/// More than a player has buildings and projections.
const MOST: usize = 32;

/// So many things from the front of a list, the rest is left over from before.
pub(crate) struct List<T> {
    all: [T; MOST],
    n: usize,
}

impl<T: Copy> List<T> {
    const fn new(x: T) -> List<T> {
        List { all: [x; MOST], n: 0 }
    }
    #[inline(always)]
    fn push(&mut self, x: T) {
        self.all[self.n] = x;
        self.n += 1;
    }
    /// Take one out; the others keep their order.
    fn remove(&mut self, i: usize) {
        self.all.copy_within(i + 1..self.n, i);
        self.n -= 1;
    }
}

impl<T> std::ops::Deref for List<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        &self.all[..self.n]
    }
}

impl<T> std::ops::DerefMut for List<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.all[..self.n]
    }
}

/// Put together the parts that touch.
fn join(parts: &mut List<Part>, near: impl Fn(&Part) -> Mask) {
    let mut n = 0;
    for i in 0..parts.n {
        let mut x = parts[i];
        let by = near(&x);
        let mut k = 0;
        while k < n {
            let y = parts[k];
            if by & y.at != 0 {
                x = Part { at: x.at | y.at, near: x.near | y.near, further: x.further | y.further };
                n -= 1;
                parts[k] = parts[n];
            } else {
                k += 1;
            }
        }
        parts[n] = x;
        n += 1;
    }
    parts.n = n;
}

/// What both halves of a row look at, worked out once. All by slot.
pub(crate) struct Board {
    pub slot: [usize; MAXP],
    pub occupied: Mask,
    /// Hexes beside buildings of the decider's opponents, see `State::adjacent`.
    pub near_others: Mask,
    /// The power of the building on each hex, and 256 for it; an annex counts like one more.
    pub weight: [u16; HEXES],
    /// Where each player can build: projections keep a hex for their owner.
    pub free: [Mask; MAXP],
    /// Free hexes in reach.
    pub reach: [Mask; MAXP],
    /// Land by the spades it takes to make it a player's home; none before there is a home.
    pub land: [[Mask; 4]; MAXP],
    /// How much of it is within reach.
    pub room: [[u8; 4]; MAXP],
    /// Places for a bridge of the decider, see `State::bridge_spots`.
    pub spots: [Mask; BRIDGE_DIRS],
    /// The groups of each player, in the order of `State::groups`.
    pub groups: [List<Group>; MAXP],
    /// The players on each level of the four disciplines.
    pub levels: [Levels; 4],
    /// Buildings in the largest area, and with one more step of sailing.
    pub size: [u8; MAXP],
    pub further: [u8; MAXP],
    /// The areas of the decider.
    pub parts: List<Part>,
    list: List<Part>,
}

thread_local! {
    /// Room for the board: too much to clear it for every position.
    static BOARD: RefCell<Board> = const {
        const GROUP: Group = Group { at: 0, by: 0, count: 0, power: 0, need: 0, city: false, done: false };
        const PART: Part = Part { at: 0, near: 0, further: 0 };
        RefCell::new(Board {
            slot: [0; MAXP],
            occupied: 0,
            near_others: 0,
            weight: [0; HEXES],
            free: [0; MAXP],
            reach: [0; MAXP],
            land: [[0; 4]; MAXP],
            room: [[0; 4]; MAXP],
            spots: [0; BRIDGE_DIRS],
            groups: [const { List::new(GROUP) }; MAXP],
            levels: [Levels::NOBODY; 4],
            size: [0; MAXP],
            further: [0; MAXP],
            parts: List::new(PART),
            list: List::new(PART),
        })
    };
}

impl Board {
    /// Work out the board of a position, and use it.
    pub(crate) fn with<R>(st: &State, f: impl FnOnce(&Board) -> R) -> R {
        BOARD.with_borrow_mut(|b| {
            b.look(st);
            f(b)
        })
    }

    fn look(&mut self, st: &State) {
        let (n, m) = (st.n(), st.m());
        self.slot = slots(st);
        self.occupied = st.occupied();
        let me = self.slot[0];
        self.near_others = st.adjacent(self.occupied & !st.p[me].occ);
        self.spots = st.bridge_spots(me, st.p[me].faction == MOLES);
        self.weight = [0; HEXES];
        for k in 0..KINDS {
            each(st.kinds[k], |x| self.weight[x] = 0x100 + POWER_VALUE[k] as u16);
        }
        each(st.annex, |x| self.weight[x] += 0x101);
        for d in 0..4 {
            self.levels[d] = Levels::NOBODY;
            (0..n).for_each(|q| self.levels[d].add(st.p[q].sci[d]));
            if n == 2 {
                self.levels[d].add(st.ghost[d]);
            }
        }
        // without projections everybody can build on the same hexes
        let shared = st.projections() == 0;
        for k in 0..MAXP {
            self.groups[k].n = 0;
            if k >= n {
                (self.free[k], self.reach[k], self.land[k]) = (0, 0, [0; 4]);
                (self.size[k], self.further[k]) = (0, 0);
                continue;
            }
            let q = self.slot[k];
            self.free[k] = m.land & !if shared { self.occupied } else { st.closed(q) };
            let home = st.p[q].home as usize;
            self.land[k] = if home < 7 {
                let at = |d: usize| st.terr[(home + d) % 7];
                [at(0), at(1) | at(6), at(2) | at(5), at(3) | at(4)]
            } else {
                [0; 4]
            };
            self.find(st, k, q);
            self.areas(st, k, q);
            self.room[k] = self.land[k].map(|m| (self.reach[k] & m).count_ones() as u8);
            if k == 0 {
                self.parts.n = self.list.n;
                self.parts.copy_from_slice(&self.list);
            }
            if st.p[q].sail < 3 && self.list.n > 1 {
                join(&mut self.list, |x| x.further);
                self.further[k] = self.largest(st, q);
            } else {
                self.further[k] = self.size[k];
            }
        }
    }

    /// The groups of a player, and the same as parts of an area.
    fn find(&mut self, st: &State, k: usize, q: usize) {
        let p = &st.p[q];
        let sea = across(st.cfg.map);
        let (beside, near, further) = (&sea[0], &sea[p.range() as usize], &sea[p.range() as usize + 1]);
        let groups = &mut self.groups[k];
        self.list.n = 0;
        let mut left = p.occ;
        while left != 0 {
            let mut g = Group { at: left & left.wrapping_neg(), by: 0, count: 0, power: 0, need: 4, city: false, done: false };
            let mut part = Part { at: 0, near: 0, further: 0 };
            let (mut todo, mut weight) = (g.at, 0);
            left ^= g.at;
            while todo != 0 {
                let x = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                g.by |= beside[x];
                part.near |= near[x];
                part.further |= further[x];
                weight += self.weight[x];
                let new = beside[x] & left;
                (g.at, todo, left) = (g.at | new, todo | new, left ^ new);
            }
            part.at = g.at;
            [g.power, g.count] = weight.to_le_bytes();
            groups.push(g);
            self.list.push(part);
        }
        if p.bridges > 0 {
            for i in (0..st.n_bridge as usize).filter(|&i| st.bridge_owner[i] as usize == q) {
                self.bridge(k, st.bridge[i]);
            }
        }
        for g in self.groups[k].iter_mut() {
            g.power += st.bridge_power(q, g.at);
            if g.at & st.kinds[MONUMENT] != 0 {
                g.need = 2;
            } else if g.at & st.kinds[UNIVERSITY] != 0 {
                g.need = 3;
            }
            g.city = g.at & st.city != 0;
            g.done = g.at & !st.city == 0;
        }
    }

    /// An own bridge joins the groups at its ends, or leads on from a group at one end.
    fn bridge(&mut self, k: usize, ends: (u8, u8)) {
        let (groups, list) = (&mut self.groups[k], &mut self.list);
        let (a, b) = (bit(ends.0 as usize), bit(ends.1 as usize));
        let of = |x: Mask| groups.iter().position(|g| g.at & x != 0);
        let (i, j) = match (of(a), of(b)) {
            // the first of the two stays where it is
            (Some(i), Some(j)) => (i.min(j), i.max(j)),
            (Some(i), None) | (None, Some(i)) => (i, i),
            (None, None) => return,
        };
        if i != j {
            let (g, x) = (groups[j], list[j]);
            let to = &mut groups[i];
            (to.at, to.by, to.count, to.power) = (to.at | g.at, to.by | g.by, to.count + g.count, to.power + g.power);
            list[i] = Part { at: to.at, near: list[i].near | x.near, further: list[i].further | x.further };
            groups.remove(j);
            list.remove(j);
        }
        // the ends that are built on do no harm among the hexes in reach
        groups[i].by |= a | b;
        list[i].near |= a | b;
        list[i].further |= a | b;
    }

    /// Reach and areas of a player whose groups are in the list.
    fn areas(&mut self, st: &State, k: usize, q: usize) {
        let (p, m) = (&st.p[q], st.m());
        let sea = across(st.cfg.map);
        // projections join what lies around them
        each(p.chrono, |x| {
            let by = st.bridged(q, bit(x));
            let range = p.range() as usize;
            self.list.push(Part { at: bit(x), near: sea[range][x] | by, further: sea[range + 1][x] | by });
        });
        let more = st.sailing(q) > p.range();
        let all = self.list.iter().fold(0, |m, x| m | if more { x.further } else { x.near });
        self.reach[k] = all & self.free[k];
        // tunnels and flights lead on over anything
        if p.palace_is(9) || p.faction == MOLES {
            let board = m.land | m.river;
            for x in self.list.iter_mut() {
                let mut two = expand(expand(x.at) & board);
                if p.palace_is(9) {
                    two |= expand(two & board);
                }
                x.near |= two;
                x.further |= two;
            }
        }
        join(&mut self.list, |x| x.near);
        self.size[k] = self.largest(st, q);
    }

    /// Buildings in the largest part.
    fn largest(&self, st: &State, q: usize) -> u8 {
        self.list.iter().map(|x| (x.at & st.p[q].occ).count_ones() as u8).max().unwrap_or(0)
    }
}

/// Eight cells of a plane, for every set of eight hexes side by side.
static EIGHT: [[u16; 8]; 256] = {
    let mut t = [[0; 8]; 256];
    let mut i = 0;
    while i < 8 * 256 {
        t[i / 8][i % 8] = (i / 8 >> (i % 8) & 1) as u16 * ONE;
        i += 1;
    }
    t
};

/// The planes still to be written, with old numbers in them.
struct Planes<'a>(std::slice::ChunksExactMut<'a, u16>);

impl<'a> Planes<'a> {
    fn old(&mut self) -> &'a mut [u16; CELLS] {
        self.0.next().unwrap().try_into().unwrap()
    }
    /// The next plane, all of it zero.
    #[inline(always)]
    fn next(&mut self) -> &'a mut [u16; CELLS] {
        let p = self.old();
        p.fill(0);
        p
    }
    /// A plane with ones on the hexes of `m`.
    #[inline(always)]
    fn mask(&mut self, m: Mask) {
        let p = self.next();
        each(m, |x| p[AT[x] as usize] = ONE);
    }
    /// The same if there are several of them: a row at a time, whatever is in it.
    #[inline(always)]
    fn full(&mut self, mut m: Mask) {
        if m == 0 {
            self.next();
            return;
        }
        let p = self.old();
        p[..cell(0)].fill(0);
        for r in 0..ROWS {
            // 13 hexes, then 3 or 4 cells that belong to none
            let end = if r + 1 < ROWS { cell((r + 1) * COLS) } else { CELLS };
            let row = &mut p[cell(r * COLS)..end];
            row[..8].copy_from_slice(&EIGHT[m as usize & 255]);
            row[8..16].copy_from_slice(&EIGHT[(m >> 8) as usize & 31]);
            row[16..].fill(0);
            m >>= COLS;
        }
    }
}

/// A part of the flat vector, all of it zero so far. Its size is known to the
/// compiler, which then needs no checks when it is filled from front to back.
struct Flat<'a, const L: usize> {
    v: &'a mut [u16; L],
    at: usize,
}

impl<const L: usize> Flat<'_, L> {
    #[inline(always)]
    fn num(&mut self, x: f32) {
        self.v[self.at] = half(x);
        self.at += 1;
    }
    #[inline(always)]
    fn flag(&mut self, b: bool) {
        self.v[self.at] = b as u16 * ONE;
        self.at += 1;
    }
    /// One-hot of `k` out of `n`; nothing if out of range.
    #[inline(always)]
    fn one(&mut self, k: usize, n: usize) {
        if k < n {
            self.v[self.at + k] = ONE;
        }
        self.at += n;
    }
    /// A small whole number over `D`.
    #[inline(always)]
    fn over<const D: usize>(&mut self, x: u8) {
        self.v[self.at] = Over::<D>::OF[x as usize];
        self.at += 1;
    }
    /// `n` flags from the low bits of `m`.
    #[inline(always)]
    fn bits(&mut self, m: u32, n: usize) {
        for k in (0..n).step_by(8) {
            let some = (n - k).min(8);
            self.v[self.at + k..][..some].copy_from_slice(&EIGHT[(m >> k & 255) as usize][..some]);
        }
        self.at += n;
    }
    /// Thermometer code: flags for x >= 1, 2, .., K.
    #[inline(always)]
    fn steps<const K: usize>(&mut self, x: i32) {
        const { assert!(K <= 16) };
        static FLAGS: [u16; 32] = {
            let mut t = [0; 32];
            let mut i = 0;
            while i < 16 {
                t[i] = ONE;
                i += 1;
            }
            t
        };
        let from = 16 - x.clamp(0, K as i32) as usize;
        self.v[self.at..self.at + K].copy_from_slice(&FLAGS[from..from + K]);
        self.at += K;
    }
}

/// The planes that only depend on the map.
const NFIXED: usize = 4;

fn fixed(map: u8) -> &'static [u16] {
    static ROWS: OnceLock<[Vec<u16>; 2]> = OnceLock::new();
    let make = |side: u8| {
        let m = crate::map::map(side);
        let mut v = vec![0; NFIXED * CELLS];
        let mut planes = Planes(v.chunks_exact_mut(CELLS));
        for x in [m.land, m.river, m.border, m.near_river] {
            planes.mask(x);
        }
        v
    };
    &ROWS.get_or_init(|| [make(0), make(1)])[map as usize]
}

const PER_PLAYER: usize = 219;

/// Write the inputs for the player to move into `out` (length `NIN`).
pub fn encode(st: &State, out: &mut [u16]) {
    assert_eq!(out.len(), NIN);
    let (planes, flat) = out.split_at_mut(NPLANE * CELLS);
    Board::with(st, |b| encode_parts(st, b, planes, flat));
}

/// The same with the board of the position, and the planes and the flat numbers in two places.
pub(crate) fn encode_parts(st: &State, b: &Board, planes: &mut [u16], flat: &mut [u16]) {
    assert!(planes.len() == NPLANE * CELLS && flat.len() == NFLAT);
    planes[..NFIXED * CELLS].copy_from_slice(fixed(st.cfg.map));
    flat.fill(0);
    let n = st.n();
    let Board { slot, occupied, free, groups, reach, land, room, spots, size: areas, levels, .. } = b;
    let me = slot[0];
    let m = st.m();
    let acting = st.phase == PH_ACTION;
    // where the decider can build
    let empty = free[0];

    // ---- hex planes, after the fixed ones ----
    let mut planes = Planes(planes[NFIXED * CELLS..].chunks_exact_mut(CELLS));
    let home = st.p[me].home;
    for d in 0..4 {
        planes.full(land[0][d]);
    }
    // empty hexes of the other players' home terrain or one spade away from it
    for k in 1..MAXP {
        planes.full(land[k][0] & free[k]);
        planes.full(land[k][1] & free[k]);
    }
    for k in 0..MAXP {
        planes.full(if k < n { st.p[slot[k]].occ } else { 0 });
    }
    planes.full(st.kinds[WORKSHOP]);
    for k in 1..KINDS {
        planes.mask(st.kinds[k]);
    }
    planes.mask(st.neutral);
    planes.mask(st.annex);
    planes.full(st.city);
    // reach of every player
    for k in 0..MAXP {
        planes.full(reach[k]);
    }
    let own = st.p[me].occ;
    let far = {
        let s = st.sailing(me) + 1;
        let from = st.p[me].roots();
        (st.by_sail(from, s) | expand(expand(from))) & empty & !reach[0]
    };
    planes.full(far);
    // bridge spots by direction, for the decider
    for &m in spots {
        planes.mask(m);
    }
    let t = st.top();
    planes.mask(if (t.kind == T_SPADES || t.kind == T_LIZBUILD) && (t.c as usize) < N { bit(t.c as usize) } else { 0 });
    planes.full(groups[0].iter().fold(0, |m, g| m | g.by) & empty);
    // targets of a tunnel or flight; Moles with Palace 9 have both
    let mole = st.p[me].faction == MOLES;
    let mode = if t.d == MODE_FLIGHT || !mole { MODE_FLIGHT } else { MODE_TUNNEL };
    planes.mask(if mole || st.p[me].palace == 9 { st.targets(me, mode) } else { 0 });
    // five planes of numbers: neighbours' power around a hex, own power around
    // it, size and power of the own open group it belongs to or would join
    let near_own = st.adjacent(own) & m.land;
    for (from, near) in [(*occupied & !own, b.near_others & m.land), (own, near_own)] {
        let power = |x: usize| b.weight[x] as u8;
        let mut around = around(from, power);
        for &(i, j) in &st.bridge[..st.n_bridge as usize] {
            for (i, j) in [(i as usize, j as usize), (j as usize, i as usize)] {
                around[CELL[j] as usize] += power(i) * (from >> i & 1) as u8;
            }
        }
        let plane = planes.next();
        each(near, |x| {
            let c = AT[x] as usize;
            plane[c] = FIFTHS[around[c] as usize];
        });
    }
    // sums over the groups a hex belongs to or would join: buildings, and power below them
    let mut sums = [0u16; HEXES];
    // hexes with a city among them, a Monument, a University
    let (mut closed, mut monument, mut university) = (0, 0, 0);
    for g in groups[0].iter() {
        let beside = g.by & empty;
        let sum = u16::from_be_bytes([g.count, g.power]);
        each(g.at | beside, |x| sums[x] += sum);
        if g.city {
            closed |= g.at | beside;
        }
        match g.need {
            2 => monument |= beside,
            3 => university |= beside,
            _ => {}
        }
    }
    // one more Workshop on a hex would found a city if the others come to `need`
    let need = if st.p[me].palace_is(8) { 5 } else { 6 };
    let mut founds = 0;
    let (counts, powers) = (planes.next(), planes.next());
    each((own | near_own & empty) & !closed, |x| {
        let [count, power] = sums[x].to_be_bytes();
        let c = AT[x] as usize;
        counts[c] = Over::<4>::OF[count as usize];
        powers[c] = Over::<7>::OF[power as usize];
        let asked = if monument >> x & 1 == 1 {
            1
        } else if university >> x & 1 == 1 {
            2
        } else {
            3
        };
        if count >= asked && power >= need {
            founds |= bit(x);
        }
    });
    planes.mask(founds & empty);
    // terrain as seen from the decider's home on the terraforming circle
    let zero = if home < 7 { home as usize } else { 0 };
    for t in 0..7 {
        planes.full(st.terr[(zero + t) % 7]);
    }
    // ends of the bridges on the map by direction, own ones first
    let mut ends = [[0 as Mask; BRIDGE_DIRS]; 2];
    for k in 0..st.n_bridge as usize {
        let (i, j) = st.bridge[k];
        let side = (st.bridge_owner[k] as usize != me) as usize;
        ends[side][bridge_dir(i, j)] |= bit(i as usize) | bit(j as usize);
    }
    for &m in ends.iter().flatten() {
        planes.mask(m);
    }
    assert_eq!(planes.0.len(), 0);

    // ---- flat vector ----
    let (flat, shared) = flat.split_at_mut(MAXP * PER_PLAYER);
    let round = st.round as usize;
    let rounds_left = 6 - round.max(1);
    let mean_vp = (0..n).map(|q| st.p[q].vp as f32).sum::<f32>() / n as f32;
    for (k, part) in flat.chunks_exact_mut(PER_PLAYER).enumerate().take(n) {
        let mut f = Flat::<PER_PLAYER> { v: part.try_into().unwrap(), at: 0 };
        let q = slot[k];
        let p = &st.p[q];
        f.flag(true);
        f.flag(p.passed);
        f.one((0..n).find(|&i| st.order[i] as usize == q).unwrap(), 5);
        f.one((0..n).find(|&i| st.next_order[i] as usize == q).unwrap_or(9), 5);
        f.num(p.vp as f32 / 100.0);
        f.num((p.vp as f32 - mean_vp) / 30.0);
        f.num(p.coins as f32 / 12.0);
        f.steps::<8>(p.coins as i32 - 2);
        f.num(p.tools as f32 / 6.0);
        f.steps::<7>(p.tools as i32);
        f.over::<3>(p.scholars);
        f.steps::<3>(p.scholars as i32);
        f.over::<5>(p.scholars_left());
        let books = p.books_total();
        for d in 0..4 {
            f.over::<3>(p.books[d]);
            f.flag(p.books[d] >= 2);
        }
        f.over::<5>(books);
        f.steps::<5>(books as i32 - 2);
        for b in 0..3 {
            f.over::<7>(p.bowl[b]);
        }
        f.num(p.power_cap() as f32 / 7.0);
        f.steps::<7>(p.power_cap() as i32 - 1);
        f.steps::<3>(p.sail as i32);
        f.steps::<2>(p.tf as i32);
        for d in 0..4 {
            f.over::<8>(p.sci[d]);
            f.flag(p.sci[d] >= 7);
            f.flag(p.sci[d] >= 8);
            f.flag(p.sci[d] >= 9);
        }
        f.over::<1>(p.keys);
        f.over::<3>(p.city_count());
        for i in 0..NCITY {
            f.over::<1>(p.cities[i]);
        }
        f.over::<6>(p.cnt[0]);
        f.over::<3>(p.cnt[1]);
        f.over::<2>(p.cnt[2]);
        f.over::<1>(p.cnt[3]);
        f.over::<1>(p.cnt[4]);
        f.over::<12>(p.occ.count_ones() as u8);
        f.over::<12>(areas[k]);
        f.over::<2>(p.annex);
        f.over::<3>(p.bridges);
        f.over::<3>(p.n_innov);
        f.one(p.faction as usize, NFACTIONS);
        f.one(p.home as usize, 7);
        f.one((p.palace as usize).wrapping_sub(1), NPALACES);
        f.flag(p.palace_on);
        f.one(p.bonus as usize, NBONUS);
        f.bits(p.comps as u32, NCOMP);
        f.bits(p.innov, NINNOV);
        f.bits(!p.used as u32, 15);
        // income of the next round and points for passing
        let (c, tl, s, pw, b, vp) = st.income_of(q);
        let left = rounds_left as f32 / 5.0;
        f.num(c as f32 / 10.0);
        f.num(tl as f32 / 6.0);
        f.num(s as f32 / 3.0);
        f.num(pw as f32 / 10.0);
        f.num(b as f32 / 2.0);
        f.num(vp as f32 / 6.0);
        f.num(left * c as f32 / 10.0);
        f.num(left * tl as f32 / 6.0);
        f.num(left * s as f32 / 3.0);
        let schools = st.count_kind(q, SCHOOL) as f32;
        let guilds = st.count_kind(q, GUILD) as f32;
        let big = (st.count_kind(q, UNIVERSITY) + st.count_kind(q, PALACE)) as f32;
        let mut pass = 0.0;
        if p.palace_is(7) {
            pass += 3.0 * schools;
        }
        if p.has_innov(IN_TRADE) {
            pass += 2.0 * guilds;
        }
        if p.has_comp(CP_CITY) {
            pass += 2.0 * p.city_count() as f32;
        }
        if p.palace_is(19) {
            pass += 3.0 * p.city_count() as f32;
        }
        if p.has_comp(CP_LOWEST) {
            pass += *p.sci.iter().min().unwrap() as f32;
        }
        f.num(pass / 10.0);
        f.num(left * pass / 10.0);
        f.num(match p.bonus {
            _ if p.passed => 0.0,
            RB_BIG => big * 0.4,
            RB_BRIDGES => p.bridges as f32 * 0.3,
            RB_WORKSHOPS => st.count_kind(q, WORKSHOP) as f32 * 0.1,
            _ => 0.0,
        });
        f.num(st.leftover_coins(q) as f32 / 25.0);
        // the best two open groups
        let mut best = [(0f32, 0f32); 2];
        let value = if p.palace_is(8) { 6.0 } else { 7.0 };
        for g in groups[k].iter().filter(|g| !g.done) {
            let g = ((g.count as f32 / g.need as f32).min(1.0), (g.power as f32 / value).min(1.0));
            if g.0 + g.1 > best[0].0 + best[0].1 {
                best = [g, best[0]];
            } else if g.0 + g.1 > best[1].0 + best[1].1 {
                best[1] = g;
            }
        }
        for g in best {
            f.num(g.0);
            f.num(g.1);
        }
        // room to build: reachable empty hexes by spades needed
        for d in 0..4 {
            f.over::<5>(room[k][d]);
        }
        // science places if the game ended now
        for d in 0..4 {
            f.over::<2>(levels[d].at(p.sci[d]).0 as u8);
        }
        // who is not there has no area
        f.over::<2>((0..MAXP).filter(|&o| areas[o] > areas[k]).count() as u8);
        assert_eq!(f.at, PER_PLAYER);
    }

    // shared part
    let mut f = Flat::<{ NFLAT - MAXP * PER_PLAYER }> { v: shared.try_into().unwrap(), at: 0 };
    f.one(n - 2, 4);
    f.one(st.cfg.map as usize, 2);
    f.one(st.cfg.draft as usize, NDRAFT);
    f.one(st.phase as usize, 5);
    f.one(round, 7);
    f.num(rounds_left as f32 / 5.0);
    f.over::<4>(st.n_passed);
    // round tiles: this round, the next one, and all rounds still to come
    let tile = |r: usize| if (1..=6).contains(&r) { st.round_tiles[r - 1] as usize } else { 99 };
    f.one(tile(round.max(1)), NROUND);
    f.one(tile(round.max(1) + 1), NROUND);
    f.one(tile(round.max(1) + 2), NROUND);
    let mut ahead = 0u32;
    for r in round.max(1)..=6 {
        ahead |= 1 << tile(r);
    }
    f.bits(ahead, NROUND);
    f.one(tile(6), NROUND);
    f.one(st.final_tile as usize, NFINAL);
    f.flag(round == 6);
    // shared actions
    f.bits(!st.used_power as u32, 6);
    let mut book = 0u32;
    for &k in &st.book_actions {
        book |= 1 << k;
    }
    f.bits(book & !(st.used_book as u32), NBOOKACT);
    f.bits(book, NBOOKACT);
    // tiles on offer
    let payable: [bool; INNOV_CLASSES] = std::array::from_fn(|c| acting && st.can_pay_innovation(me, c as u8));
    for i in 0..NINNOV {
        let class = st.innov_at[i];
        f.one(class as usize, INNOV_CLASSES);
        f.flag(class != NONE && payable[class as usize]);
    }
    for c in 0..NCOMP {
        let place = st.comp_at[c] as usize;
        if place == NONE as usize {
            // not in this game
            f.at += 9;
            continue;
        }
        f.one(place / 3, 4);
        f.one(place % 3, 3);
        f.over::<4>(st.comp_left[c]);
        f.flag(st.comp_left[c] > 0 && !st.p[me].has_comp(c));
    }
    f.bits(st.palaces >> 1, NPALACES);
    f.bits(st.bonus as u32, NBONUS);
    for b in 0..NBONUS {
        f.over::<2>(st.bonus_coins[b]);
    }
    for i in 0..NCITY {
        f.over::<3>(st.city_left[i]);
    }
    for d in 0..4 {
        f.flag(st.slots[d] & 1 == 0);
        f.over::<3>(3 - (st.slots[d] >> 1).count_ones() as u8);
        f.flag(st.top12[d] == NONE);
        f.over::<8>(if n == 2 { st.ghost[d] } else { 0 });
    }
    f.one(if n == 2 && round == 6 { st.area_tile as usize - 12 } else { 99 }, 4);
    // the draft
    f.bits(st.colors as u32, 7);
    f.bits(st.factions as u32, NFACTIONS);
    if st.phase == PH_DRAFT {
        for c in 0..7 {
            f.one(if st.colors >> c & 1 == 1 { st.set_faction[c] as usize } else { 99 }, NFACTIONS);
            f.one(if st.colors >> c & 1 == 1 { st.set_bonus[c] as usize } else { 99 }, NBONUS);
        }
        // picks until each player's next pick
        let now = if t.kind == T_DRAFT { t.a as usize } else { 0 };
        for k in 0..MAXP {
            let mut wait = 0.0;
            if k < n {
                let mut i = now + 1;
                while let Some((q, _)) = draft_picker(st.cfg, i) {
                    if q as usize == slot[k] {
                        wait = 1.0 / (i - now) as f32;
                        break;
                    }
                    i += 1;
                }
            }
            f.num(wait);
        }
        f.one(now / n, 4);
    } else {
        f.at += 7 * (NFACTIONS + NBONUS) + 5 + 4;
    }
    // the pending decision
    f.one(t.kind as usize, TASK_KINDS);
    f.num(t.a as f32 / 4.0);
    f.one(t.a as usize, 13);
    f.one(t.b as usize & 7, 8);
    f.flag(t.b & SP_LATE != 0);
    f.flag(t.b & SP_MORE != 0);
    f.one(t.d as usize, 3);
    f.flag(t.c != NONE);
    f.steps::<13>(st.conv_min as i32);
    // decisions waiting below it on the stack
    let mut below = 0u32;
    for x in st.tasks().iter().rev().skip(1) {
        if x.who as usize == me {
            below |= 1 << x.kind;
        }
    }
    f.bits(below, TASK_KINDS);
    // power on offer to each player from builds not yet settled
    let mut offer = [0u32; MAXP];
    for (q, pw) in st.pending_power() {
        offer[(0..n).find(|&k| slot[k] == q as usize).unwrap()] += pw as u32;
    }
    for k in 0..MAXP {
        f.num(offer[k] as f32 / 5.0);
    }
    // what is being paid for right now: innovation, book action or bonus tile
    for (kind, n) in [(T_INNOV, NINNOV), (T_BOOKEFF, NBOOKACT), (T_PASS2, NBONUS + 1)] {
        let x = st.tasks().iter().rev().find(|x| x.kind == kind && x.who as usize == me);
        f.one(
            match x {
                None => 99,
                // no new bonus tile in the last round
                Some(x) if kind == T_PASS2 && x.a == NONE => NBONUS,
                Some(x) if kind == T_PASS2 && x.a as usize >= NBONUS => 99,
                Some(x) => x.a as usize,
            },
            n,
        );
    }
    // whose turn it is while others answer power offers
    let turn = st.tasks().iter().rev().find(|x| x.kind == T_ENDTURN);
    f.one(turn.and_then(|x| (0..n).find(|&k| slot[k] == x.who as usize)).unwrap_or(9), MAXP);
    // round tile three rounds ahead; together with the others this gives them all
    f.one(tile(round.max(1) + 3), NROUND);
    // the others: home relative to the decider's, and choices they still have to make
    let mut due = [[-0f32; 3]; MAXP];
    for x in st.tasks() {
        let kind = [T_GAINBOOK, T_SPADES, T_ADVANCE].iter().position(|&k| k == x.kind);
        let who = (0..n).find(|&k| slot[k] == x.who as usize);
        if let (Some(kind), Some(k)) = (kind, who) {
            due[k][kind] += x.a as f32;
        }
    }
    for k in 1..MAXP {
        let h = if k < n { st.p[slot[k]].home } else { NONE };
        f.one(if h < 7 { (h as usize + 7 - zero) % 7 } else { 9 }, 7);
        due[k].into_iter().for_each(|x| f.num(x / 3.0));
    }
    assert_eq!(f.at, f.v.len());
}

/// Results of a finished game per seat: (win share, place score, final points).
/// The place score is 1 for first and 0 for last, ties share.
pub fn results(vp: &[i16]) -> Vec<(f32, f32, f32)> {
    let n = vp.len();
    let top = *vp.iter().max().unwrap();
    let winners = vp.iter().filter(|&&v| v == top).count() as f32;
    (0..n)
        .map(|q| {
            let below = vp.iter().filter(|&&v| v < vp[q]).count() as f32;
            let same = vp.iter().filter(|&&v| v == vp[q]).count() as f32 - 1.0;
            let win = if vp[q] == top { 1.0 / winners } else { 0.0 };
            (win, (below + 0.5 * same) / (n - 1) as f32, vp[q] as f32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn half_round_trip() {
        for x in [0.0f32, 1.0, -1.0, 0.5, 0.2, 3.75, 100.0, 0.001, -0.33] {
            assert!((unhalf(half(x)) - x).abs() <= x.abs() * 0.001, "{x}");
        }
        assert_eq!(half(1.0), ONE);
    }

    #[test]
    fn axial_grid_keeps_neighbours() {
        for i in 0..N {
            for j in Bits(expand(bit(i))) {
                let (a, b) = (cell(i), cell(j));
                let (dr, dq) = ((b / GW) as i32 - (a / GW) as i32, (b % GW) as i32 - (a % GW) as i32);
                assert!([(0, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-1, 1)].contains(&(dr, dq)), "{i} {j}");
            }
        }
    }

    /// What the compiler works out is what the processor would.
    #[test]
    fn tables_agree_with_half() {
        for x in (0x3880_0000..=0x477F_E000).step_by(997).map(f32::from_bits) {
            assert_eq!(half_of(x), half(x), "{x}");
        }
        fn over<const D: usize>() {
            (0..256).for_each(|x| assert_eq!(Over::<D>::OF[x], half(x as f32 / D as f32), "{x} over {D}"));
        }
        for f in [over::<1> as fn(), over::<2>, over::<3>, over::<4>, over::<5>, over::<6>, over::<7>, over::<8>, over::<12>] {
            f();
        }
        (0..256).for_each(|x| assert_eq!(FIFTHS[x], half(x as f32 * 0.2), "{x}"));
    }

    /// Planes a row at a time and sums over neighbours, against hex by hex.
    #[test]
    fn rows_agree_with_hexes() {
        let mut rng = Rng::new(3);
        for i in 0..3000 {
            let m = (0..N).filter(|_| rng.below(8) < i % 9).fold(0, |m, x| m | bit(x));
            // old numbers have to go
            let (mut a, mut b) = ([7; CELLS], [8; CELLS]);
            Planes(a.chunks_exact_mut(CELLS)).full(m);
            Planes(b.chunks_exact_mut(CELLS)).mask(m);
            assert_eq!(a, b);
            let value = |x: usize| (x % 6) as u8;
            let sums = around(m, value);
            for x in 0..N {
                assert_eq!(sums[cell(x)], Bits(expand(bit(x)) & m).map(value).sum::<u8>(), "{}", name(x));
            }
        }
    }

    /// Groups, reach and room as the rules have them, one by one.
    #[test]
    fn board_agrees_with_the_rules() {
        let mut legal = Vec::new();
        let (mut seen, mut bridged, mut ponte) = (0, 0, 0);
        for g in 0..500u64 {
            let mut rng = Rng::new(40 + g);
            let cfg = Config { players: 2 + (g % 4) as u8, draft: (g / 4 % 5) as u8, map: (g / 20 % 2) as u8, exp: (g % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            while !st.over() {
                let slot = slots(&st);
                Board::with(&st, |b| {
                    for k in 0..st.n() {
                        let q = slot[k];
                        let p = &st.p[q];
                        let free = st.m().land & !st.closed(q);
                        assert_eq!((b.slot[k], b.free[k], b.reach[k]), (q, free, st.reach(q) & free));
                        for t in 0..7u8 {
                            let there = st.reach(q) & free & st.terr[t as usize];
                            let d = if p.home < 7 { spades_between(t, p.home) as usize } else { 0 };
                            assert_eq!(there & b.land[k][d], if p.home < 7 { there } else { 0 });
                        }
                        assert_eq!(b.room[k], b.land[k].map(|m| (m & b.reach[k]).count_ones() as u8));
                        let rules = st.groups(q);
                        assert_eq!(b.groups[k].len(), rules.len());
                        for (g, &at) in b.groups[k].iter().zip(rules.iter()) {
                            assert_eq!((g.at, g.by & !p.occ), (at, st.beside(q, at) & !p.occ));
                            assert_eq!(g.count as u32, at.count_ones() + (at & st.annex).count_ones());
                            assert_eq!(g.power, st.power_sum(at) + st.bridge_power(q, at));
                            let value = if p.palace_is(8) { 6 } else { 7 };
                            assert_eq!(g.count >= g.need && g.power >= value, st.is_city(q, at));
                            assert_eq!((g.city, g.done), (at & st.city != 0, at & !st.city == 0));
                            seen += 1;
                            bridged += (st.bridged(q, at) != 0) as u32;
                            ponte += (st.bridge_power(q, at) > 0) as u32;
                        }
                    }
                });
                st.legal(&mut legal);
                if st.top().kind == T_MAIN && rng.below(5) == 0 {
                    // some goods from nowhere, or random players never get far
                    let p = &mut st.p[slot[0]];
                    p.coins += 4;
                    p.tools += 2;
                    p.books[rng.below(4)] += 1;
                    st.legal(&mut legal);
                }
                let busy: Vec<u16> =
                    legal.iter().copied().filter(|&a| !is_pass(a as usize) && !is_conversion(a as usize)).collect();
                let from = if busy.is_empty() || rng.below(20) == 0 { &legal } else { &busy };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
        assert!(seen > 500_000 && bridged > 10_000 && ponte > 100, "{seen} {bridged} {ponte}");
    }

    /// Networks and recorded games only fit the inputs they were made with.
    #[test]
    fn inputs_stay_the_same() {
        let (mut sum, mut seen) = (0u64, 0);
        let mut row = vec![0u16; NIN];
        let mut legal = Vec::new();
        for g in 0..200u64 {
            let mut rng = Rng::new(900 + g);
            let players = 2 + (g % 4) as u8;
            let cfg = Config { players, draft: (g / 4 % 5) as u8, map: (g / 20 % 2) as u8, exp: 0 };
            let mut st = State::new(cfg, &mut rng);
            while !st.over() {
                encode(&st, &mut row);
                sum = row.iter().fold(sum, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3).rotate_left(7));
                seen += 1;
                st.legal(&mut legal);
                // passing is rare, so that rich positions come up
                let pass = |a: u16| is_pass(a as usize) || is_conversion(a as usize);
                let rich = legal.iter().copied().filter(|&a| !pass(a)).collect::<Vec<_>>();
                let from = if rich.is_empty() || rng.unit() < 0.04 { &legal } else { &rich };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
        assert_eq!((seen, sum), (29837, 5529216618595905655));
    }

    #[test]
    fn hidden_tile_stays_hidden() {
        let mut rng = Rng::new(5);
        let mut st = State::new(Config { players: 2, draft: 1, map: 1, exp: 0 }, &mut rng);
        let mut legal = Vec::new();
        let (mut a, mut b) = (vec![0u16; NIN], vec![0u16; NIN]);
        while !st.over() {
            let mut other = st.clone();
            other.area_tile = 12 + (st.area_tile - 11) % 4;
            encode(&st, &mut a);
            encode(&other, &mut b);
            assert_eq!(a == b, st.round < 6);
            st.legal(&mut legal);
            let act = legal[rng.below(legal.len())] as usize;
            st.apply(act);
        }
    }
}
