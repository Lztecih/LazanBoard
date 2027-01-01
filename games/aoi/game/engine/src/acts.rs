//! What every legal action brings, worked out by trying it.
//!
//! The engine knows for certain what an action costs and yields: goods, power,
//! levels, points now, points at the end if nothing else happened, income of
//! the next round, what can still be paid for afterwards. The network sees
//! these numbers for each legal action, the same numbers for all kinds of
//! them, and learns what they are worth in the position at hand.

use crate::ahead::{Ahead, Turned, STEPS};
use crate::data::*;
use crate::encode::*;
use crate::hex::*;
use crate::more::BIG;
use crate::relate::{after_steps, encode_all, left_behind, pass_points, place, AREA, NROW, SCIENCE};
use crate::stand::{city_value, Block, Blocks, Step, Worth};
use crate::state::*;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

/// Actions told apart; further ones only get what the rest of the network says.
pub const MOVES: usize = 128;
/// Numbers of each action. The last two name it, for the training only.
pub const NUMS: usize = TIME_AT + STEPS + 2;
pub const NMOVES: usize = MOVES * NUMS;
/// Those the network is shown: the last two only name the action.
pub const SHOWN: usize = NUMS - 2;
/// Points if all passed, the open power, what can be paid for, whose turn it is, and
/// the best tile that can be paid afterwards.
const TOTAL_AT: usize = 39;
const OPEN_AT: usize = 45;
const CAN_AT: usize = 47;
const TURN_AT: usize = 62;
const PAYABLE_AT: usize = 71;
/// Lock Breakers and projections, more or less than before.
pub(crate) const LOCKS_AT: usize = 72;
/// The kind of action: one of these numbers is 1.
pub const KINDS_AT: usize = 74;
pub const KINDS_OF: usize = 18;
/// What `ahead.rs` says about it.
pub const TIME_AT: usize = KINDS_AT + KINDS_OF;
/// A row with everything: `encode_all`, then the actions.
pub const NFULL: usize = NROW + NMOVES;

/// What the numbers say has changed, and a network has to be shown those it
/// was taught with: 0, an action as it is; 1, with its plain questions answered
/// (`settle`) and with the tiles that are within reach; 2, with the power the
/// Illusionists save and with the hexes that tunnels and flights lead to; 4,
/// with what `ahead.rs` says about the time left and the others; 5, with the
/// hexes others can reserve with a projection among those they can take. In
/// version 3 some of that was wrong or left out: networks taught with it are
/// not read.
pub const TOLD: i32 = 5;
static ALL: AtomicI32 = AtomicI32::new(0);
thread_local!(static HERE: Cell<i32> = const { Cell::new(-1) });

/// The version for the whole program.
pub fn tell_all(version: i32) {
    ALL.store(version, Relaxed);
}

/// The version for what this thread encodes next: in a match the networks may differ.
pub fn tell_here(version: i32) {
    HERE.set(version);
}

pub fn told() -> i32 {
    match HERE.get() {
        -1 => ALL.load(Relaxed),
        v => v,
    }
}

/// Everything the network is shown; `acts` in the order of its answer.
pub fn encode_full(st: &State, legal: &[u16], acts: impl Iterator<Item = u16>, row: &mut [u16]) {
    assert_eq!(row.len(), NFULL);
    let (a, b) = row.split_at_mut(NROW);
    encode_all(st, legal, a);
    consequences(st, acts, b);
}

/// Things that change seldom, worked out once per position.
struct Seen {
    /// Of the areas.
    size: Each<u8>,
    /// Points for them, and for each discipline.
    area: Each<i16>,
    science: [Each<i16>; 4],
    levels: Each<i16>,
    alone: Each<i16>,
    goods: Each<u64>,
    /// Points for a pass, and those the own projections cost.
    pass: Each<i16>,
    /// Points if all passed now, and the most any of the others would have.
    total: i16,
    best: i16,
    income: (i16, i16, u8, u8, u8, i16),
    near: [u32; 3],
    open: u8,
    can: u32,
}

/// What is as it was before an action.
#[derive(Clone, Copy)]
pub(crate) struct Kept {
    /// The round, the innovations, competencies, Palace and bonus tile, tracks and cities.
    pub calm: bool,
    /// Not so the own buildings, bridges, projections or cities.
    pub moved: bool,
    pub income: bool,
    /// The free hexes within reach, whatever land they are.
    pub places: bool,
    /// The goods of the others and all bridges.
    pub idle: bool,
}

/// Power a player has to have for an action that costs 3, 4 or 6.
#[inline]
pub(crate) fn power_flags(p: &Player) -> [bool; 3] {
    let less = (told() > 1 && p.faction == ILLUSIONISTS) as i16;
    [3, 4, 6].map(|k| p.power_cap() >= k - less)
}

/// What a player has to pay with; `power` is what can be spent, `Player::power_cap`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Purse {
    pub tools: i16,
    pub coins: i16,
    pub power: i16,
    pub scholars: i16,
}

impl Purse {
    #[inline(always)]
    pub fn of(p: &Player) -> Purse {
        Purse { tools: p.tools, coins: p.coins, power: p.power_cap(), scholars: p.scholars as i16 }
    }

    /// Which of these prices, in tools, coins and power, can be paid, a bit for
    /// each; `stay` scholars are not to be spent on it. What `Player::can_pay`
    /// finds by trying, for all prices at once: power and scholars stand in for
    /// tools, power and spare tools for coins. As few tools as possible come
    /// from power, at 3 for each. `old` is that of the player, or NONE if all at
    /// hand can be converted.
    #[inline(always)]
    pub fn pays<const L: usize>(self, old: [u8; 3], [tools, coins, power, stay]: [[i16; L]; 4]) -> u32 {
        let mut out = [0u16; L];
        for i in 0..L {
            let left = self.power - power[i];
            let free = left.min((old[0] as i16 - power[i]).max(0));
            let (no_tools, no_coins) = ((tools[i] - self.tools).max(0), (coins[i] - self.coins).max(0));
            let men = (self.scholars - stay[i]).min(old[1] as i16);
            let spare = (self.tools - tools[i]).max(0).min(old[2] as i16);
            let ok = (left >= 0) & ((no_tools + no_coins == 0) | (men >= 0) & (no_coins + 3 * (no_tools - men).max(0) <= free + spare));
            out[i] = (ok as u16) << i;
        }
        out.iter().sum::<u16>() as u32
    }
}

/// What a player can pay for in the middle of an action, a bit for each.
#[inline]
pub(crate) fn flags(p: &Player) -> u32 {
    flags_with(p, p.old)
}

/// The same; `old` as in `Purse::pays`.
pub(crate) fn flags_with(p: &Player, old: [u8; 3]) -> u32 {
    let (spade, plain) = (p.spade_rate(), if p.home == PLAINS { 1 } else { 5 });
    let dig = if p.faction == GOBLINS { 0 } else { 2 };
    let v = Purse::of(p).pays(old, [
        [2, 2, 3, 4, 5, 0, 1, 0, 0, 0, 1, spade + 1, 2 * spade + 1, 3 * spade + 1, 0, 0],
        [GUILD_COINS_NEAR, 6, 5, 6, 8, 4, plain, 0, 0, 0, 2, dig, dig, dig, 0, 0],
        [0; 16],
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]);
    // a scholar goes along with the fifth and the sixth
    let v = v & if p.scholars > 0 { 0x3C7F } else { 0x3C1F };
    power_flags(p).iter().enumerate().fold(v, |v, (i, &b)| v | (b as u32) << (7 + i))
}

/// Classes of innovations a player has the books for, or would have with `more`
/// of the right ones, a bit for each: what `State::books_missing` says for all.
pub(crate) fn read(p: &Player, more: u8) -> u8 {
    let need = 5 + match p.n_innov {
        0 => 0,
        1 => (p.home != WASTELAND) as u8,
        2 => 2,
        _ => return 0,
    };
    if p.books_total() + more < need {
        return 0;
    }
    // two of a discipline, or two of either of a pair
    let short = p.books.map(|b| 2u8.saturating_sub(b));
    let short = [short[0], short[1], short[2], short[3], short[0] + short[1], short[2] + short[3]];
    short.iter().enumerate().fold(0, |m, (i, &s)| m | ((s <= more) as u8) << i)
}

/// Has a player the coins for an innovation? `old` as in `Purse::pays`.
pub(crate) fn tile_paid(st: &State, q: usize, old: [u8; 3]) -> bool {
    st.count_kind(q, PALACE) > 0 || Purse::of(&st.p[q]).pays(old, [[0], [5], [0], [0]]) != 0
}

/// A number for each player, the one to move first; the rest is 0.
type Each<T> = [T; 8];

/// Points of a player who shares a place with others, by how many are above and
/// how many are on it, that player included.
const fn shared(points: [i16; 3]) -> [[i16; 8]; 8] {
    let mut out = [[0; 8]; 8];
    let mut i = 0;
    while i < 64 {
        let (above, same) = (i / 8, i % 8);
        let mut k = above;
        while k < 3 && k < above + same {
            out[above][same] += points[k];
            k += 1;
        }
        if same > 0 {
            out[above][same] /= same as i16;
        }
        i += 1;
    }
    out
}

/// What `relate::place` gives each of the numbers in `v` among the others, for all at once.
#[inline(always)]
fn places(v: &Each<u8>, shared: &[[i16; 8]; 8]) -> Each<i16> {
    let mut out = [0; 8];
    for k in 0..MAXP {
        let x = v[k];
        if x > 0 {
            let above = v.iter().fold(0, |m, &y| m + (y > x) as u8);
            let same = v.iter().fold(0, |m, &y| m + (y == x) as u8);
            out[k] = shared[above as usize & 7][same as usize & 7];
        }
    }
    out
}

/// Points for one discipline.
fn science(st: &State, slot: &[usize; MAXP], n: usize, d: usize) -> Each<i16> {
    static SHARED: [[i16; 8]; 8] = shared(SCIENCE);
    let mut v = [0; 8];
    (0..n).for_each(|k| v[k] = st.p[slot[k]].sci[d]);
    if n == 2 {
        v[n] = st.ghost[d];
    }
    places(&v, &SHARED)
}

/// Points for areas of this size.
fn areas(st: &State, n: usize, size: &Each<u8>) -> Each<i16> {
    static SHARED: [[i16; 8]; 8] = shared(AREA);
    let mut v = *size;
    if n == 2 {
        v[n] = if st.round >= 6 { st.area_tile } else { 13 };
    }
    places(&v, &SHARED)
}

/// Points for science and areas if all passed now.
fn shares(st: &State, levels: &Each<i16>, area: &Each<i16>) -> Each<i16> {
    if st.over() {
        // they are among the points already
        return [0; 8];
    }
    std::array::from_fn(|k| levels[k] + area[k])
}

/// Points for all disciplines together.
fn levels(science: &[Each<i16>; 4]) -> Each<i16> {
    std::array::from_fn(|k| science[0][k] + science[1][k] + science[2][k] + science[3][k])
}

/// Coins, tools and power of a player as one number.
#[inline]
fn goods(p: &Player) -> u64 {
    let [a, b, c] = p.bowl;
    u32::from_le_bytes([a, b, c, 0]) as u64 | (p.coins as u16 as u64) << 32 | (p.tools as u16 as u64) << 48
}

/// Points for a pass now, and those the projections cost.
fn at_pass(st: &State, q: usize) -> i16 {
    left_behind(st, q) + if st.phase == PH_ACTION { pass_points(st, q) } else { 0 }
}

/// What a player has, and would get for passing now, without the `shares`; `pass` is what `at_pass` says.
fn alone(st: &State, q: usize, pass: impl FnOnce() -> i16) -> i16 {
    st.p[q].vp + if st.over() { 0 } else { st.leftover_coins(q) / 5 + pass() }
}

/// The points of the first, and the most any other has.
fn points(shares: &Each<i16>, alone: &Each<i16>, n: usize) -> (i16, i16) {
    (shares[0] + alone[0], (1..n).fold(i16::MIN, |m, k| m.max(shares[k] + alone[k])))
}

/// Points of one player if all passed now.
pub fn if_all_passed(st: &State, q: usize) -> i16 {
    let n = st.n();
    let mut slot = [NONE as usize; MAXP];
    slot[0] = q;
    (0..n).filter(|&p| p != q).enumerate().for_each(|(k, p)| slot[k + 1] = p);
    let mut size = [0; 8];
    (0..n).for_each(|k| size[k] = st.area(slot[k]));
    let science = std::array::from_fn(|d| science(st, &slot, n, d));
    shares(st, &levels(&science), &areas(st, n, &size))[0] + alone(st, q, || at_pass(st, q))
}

/// Hexes only a tunnel, or only a flight, of the player leads to.
pub(crate) fn leaps(st: &State, q: usize) -> [Mask; 2] {
    let p = &st.p[q];
    let to = |can: bool, mode: u8| if can && told() > 1 { st.targets(q, mode) & !st.reach(q) } else { 0 };
    [to(p.faction == MOLES, MODE_TUNNEL), to(p.palace_is(9), MODE_FLIGHT)]
}

/// Free hexes within reach that need no spade, one, two.
#[cfg(test)]
pub(crate) fn lands(st: &State, q: usize) -> [Mask; 3] {
    split(st, q, reached(st, q))
}

/// Free hexes within reach, whatever land they are.
fn reached(st: &State, q: usize) -> Mask {
    if st.p[q].home >= 7 || st.phase < PH_SETUP {
        return 0;
    }
    let [tunnel, flight] = leaps(st, q);
    st.reach(q) & st.m().land & !st.closed(q) | tunnel | flight
}

/// Those of `free` that need no spade, one, two.
fn split(st: &State, q: usize, free: Mask) -> [Mask; 3] {
    let home = st.p[q].home as usize;
    if home >= 7 {
        return [0; 3];
    }
    // the circle of lands: up to three spades either way
    let on = |k: usize| st.terr[if home + k < 7 { home + k } else { home + k - 7 }];
    [on(0), on(1) | on(6), on(2) | on(5)].map(|land| free & land)
}

/// How many of them there are.
fn near(lands: &[Mask; 3]) -> [u32; 3] {
    lands.map(|m| m.count_ones())
}

fn kind_of(a: usize) -> usize {
    if a < G0 {
        return match a / N {
            p if p <= H_UNIV => p,
            p if p >= H_BRIDGE => 8,
            _ => 7,
        };
    }
    match a {
        A_SAIL | A_TERRA => 9,
        A_SCHOLAR..A_POWER => 11,
        A_POWER..A_BOOK => 12,
        a if INNOVS.has(a) => 10,
        a if BOOKS.has(a) => 13,
        a if SPECIALS.has(a) => 14,
        a if is_pass(a) => 15,
        a if is_conversion(a) => 16,
        _ => 17,
    }
}

/// The first of the best.
fn best(legal: &[u16], mut worth: impl FnMut(usize) -> i32) -> u16 {
    let (mut a, mut most) = (legal[0], i32::MIN);
    if legal.len() == 1 {
        return a;
    }
    for &x in legal {
        let v = worth(x as usize);
        if v > most {
            (a, most) = (x, v);
        }
    }
    a
}

/// The groups that something on a hex touches, as one.
#[derive(Clone, Copy, Default)]
struct Touched {
    size: i32,
    parts: i32,
    /// Is one of them a city? Only what the others are worth is added up.
    city: bool,
    worth: Worth,
}

impl Touched {
    /// With one more of the groups; `open`: it is no city yet.
    #[inline(always)]
    fn add(&mut self, g: &Block, open: bool) {
        self.size += g.size;
        self.parts += 1;
        if open {
            self.worth = self.worth.and(&g.worth);
        } else {
            self.city = true;
        }
    }

    /// What they are worth to something that brings `new` power, a `building` or not.
    #[inline(always)]
    fn points(&self, p: &Player, building: bool, new: i32) -> i32 {
        let (count, power) = (self.worth.count + building as i32, self.worth.power + new);
        let city = !self.city && count >= self.worth.need() && power >= city_value(p);
        40 * city as i32 + 2 * power.min(7) + self.size + 6 * (self.parts - 1).max(0)
    }
}

/// Those with one of the hexes `on`, or beside one of `by`.
fn touched(own: &Blocks, on: Mask, by: Mask) -> Touched {
    let mut out = Touched::default();
    let open = own.open().len();
    for (i, g) in own.all().iter().enumerate() {
        if g.hexes & on | g.by & by != 0 {
            out.add(g, i < open);
        }
    }
    out
}

/// How good is a hex for what is built, upgraded or bridged there? `own` are the
/// groups of the player, `last` what was asked about before: it is often about
/// the same hex.
fn site(b: &State, me: usize, own: &Blocks, t: Task, a: usize, last: &mut (usize, Touched)) -> i32 {
    if a >= G0 {
        return if a == A_SKIP { 0 } else { -100 };
    }
    let (plane, x, p) = (a / N, a % N, &b.p[me]);
    if t.kind == T_CHRONO {
        // it is there to be built on later: cheap land, beside more of it
        let far = |x: usize| spades_between(b.terrain_at(x), p.home) as i32;
        let next = expand(bit(x)) & b.m().land & !b.developed();
        let more: i32 = Bits(next & !b.reach(me)).map(|y| 2 - far(y).min(2)).sum();
        return 12 - 5 * far(x) + 2 * more + 2 * (p.occ & expand(bit(x)) == 0) as i32;
    }
    // whether it touches what stands beside it
    let (beside, first, new) = match plane {
        H_TB => (true, 12, POWER_VALUE[WORKSHOP]),
        H_PLACE if t.kind == T_NEUTRAL => (true, 12, POWER_VALUE[t.a as usize]),
        H_PLACE => (true, 12, POWER_VALUE[GUILD]),
        H_T => (true, 4, 0),
        H_TP => (true, 1, 0),
        H_GUILD => (false, 0, POWER_VALUE[GUILD] - POWER_VALUE[WORKSHOP]),
        _ => (false, 0, 0),
    };
    let g = if !beside {
        let to = if plane >= H_BRIDGE { bridge_target(x, plane - H_BRIDGE).map_or(0, bit) } else { 0 };
        touched(own, bit(x) | to, 0)
    } else {
        if last.0 != x {
            // here every bridge counts, among those beside a group only the own ones do
            *last = (x, touched(own, bit(x) | b.bridged(MAXP, bit(x)), bit(x)));
        }
        last.1
    };
    let tools = match t.kind {
        T_SPADES | T_NEUTRAL if plane <= H_T || plane == H_PLACE => {
            let free = if t.kind == T_SPADES { t.a } else { 0 };
            spades_between(b.terrain_at(x), p.home).saturating_sub(free) as i32 * p.spade_rate() as i32
        }
        _ => 0,
    };
    first + g.points(p, matches!(plane, H_TB | H_PLACE), new as i32) - 6 * tools
}

/// The first of the best actions in a list, if what is worth the same is looked at together.
struct Choice {
    act: u16,
    worth: i32,
    /// Where it is in the list.
    place: usize,
}

impl Choice {
    #[inline(always)]
    fn weigh(&mut self, act: usize, worth: i32, place: usize) {
        if worth > self.worth || worth == self.worth && place < self.place {
            *self = Choice { act: act as u16, worth, place };
        }
    }
}

/// The answer to free spades: the best hex by `site`. Those that touch the same groups and have as far to go
/// are worth the same.
fn dig(b: &State, me: usize, own: &Blocks, t: Task) -> u16 {
    let p = &b.p[me];
    let (free, may) = b.spade_sites(me, t);
    let land = b.terr.map(|m| m & free);
    // to stop here, the last in the list, is worth nothing
    let mut best = Choice { act: A_SKIP as u16, worth: 0, place: usize::MAX };
    let mut judge = |on: Mask, g: Touched| {
        let (built, flat) = (g.points(p, true, POWER_VALUE[WORKSHOP] as i32), g.points(p, false, 0));
        for (k, land) in land.iter().map(|m| m & on).enumerate().filter(|x| x.1 != 0) {
            let (far, x) = (spades_between(k as u8, p.home), land.trailing_zeros() as usize);
            let (full, build, part) = may[far as usize];
            let tools = far.saturating_sub(t.a) as i32 * p.spade_rate() as i32;
            for (may, plane, worth) in [(build, H_TB, 12 + built - 6 * tools), (full, H_T, 4 + flat - 6 * tools), (part, H_TP, 1 + flat)] {
                if may {
                    best.weigh(plane * N + x, worth, (k * N + x) * 3 + plane);
                }
            }
        }
    };
    // as in `site` every bridge counts, among those beside a group only the own ones do
    let by = |g: &Block| g.by | b.bridged(MAXP, g.hexes);
    let (mut once, mut twice) = (0, 0);
    for by in own.all().iter().map(by) {
        twice |= once & by;
        once |= by;
    }
    judge(!once, Touched::default());
    for (i, g) in own.all().iter().enumerate() {
        let mut one = Touched::default();
        one.add(g, i < own.open().len());
        judge(by(g) & !twice, one);
    }
    for x in Bits(twice & free) {
        judge(bit(x), touched(own, bit(x) | b.bridged(MAXP, bit(x)), bit(x)));
    }
    best.act
}

/// The answer to a question that needs no list of what can be done, if it is one of these.
fn quick(b: &State, me: usize, t: Task, before: Option<(&State, &Blocks)>) -> Option<u16> {
    let p = &b.p[me];
    match t.kind {
        T_KEY => Some(A_YES as u16),
        T_ORDER15 => Some(A_FIRST as u16),
        // to stop is always possible then
        T_SPADES if t.c != NONE && (t.b & SP_MORE != 0 || t.d == MODE_NORMAL) => Some(A_SKIP as u16),
        // the Lizards may have a free Workshop to place first
        T_SPADES if t.a > 0 && t.b & SP_MORE == 0 && t.d == MODE_NORMAL && p.chrono == 0 && p.faction != LIZARDS => match before {
            Some((st, own)) if own.hold(st, b, me) => Some(dig(b, me, own, t)),
            _ => Some(dig(b, me, &Blocks::new(b, me), t)),
        },
        _ => None,
    }
}

/// The plain answer to a question an action leaves open. `before` is a position
/// whose groups are known.
fn answer(b: &State, me: usize, t: Task, legal: &[u16], before: Option<(&State, &Blocks)>) -> u16 {
    let p = &b.p[me];
    match t.kind {
        T_PAYBOOK => best(legal, |a| p.books[a - A_PAY] as i32),
        T_GAINBOOK => best(legal, |a| p.books[a - A_GAIN] as i32),
        T_KEY => A_YES as u16,
        T_CITY => best(legal, |a| CITIES.of(a).map_or(0, |i| CITY_VP[i] as i32)),
        T_ADVANCE | T_ADVONE => best(legal, |a| {
            let d = a - A_DISC;
            let (old, new) = (p.sci[d], after_steps(b, me, d, t.a));
            let mut v = [0u8; MAXP];
            let mut m = 0;
            for q in (0..b.n()).filter(|&q| q != me) {
                v[m] = b.p[q].sci[d];
                m += 1;
            }
            if b.n() == 2 {
                v[m] = b.ghost[d];
                m += 1;
            }
            let points = place(new, &v[..m], &SCIENCE) - place(old, &v[..m], &SCIENCE);
            let power: u8 = (old + 1..=new).map(|l| LEVEL_POWER[l as usize]).sum();
            let tile = &ROUND_TILES[b.round_tiles[b.round.max(1) as usize - 1] as usize];
            let reward = if tile.disc == d && b.round < 6 { new / tile.per - old / tile.per } else { 0 };
            20 * points as i32 + 10 * power as i32 + 30 * reward as i32 + old as i32
        }),
        T_ORDER15 => A_FIRST as u16,
        // a Workshop that is paid for waits for the spades left
        T_SPADES if t.c != NONE && legal.contains(&(A_SKIP as u16)) => A_SKIP as u16,
        _ => {
            let found;
            let own = match before {
                Some((st, own)) if own.hold(st, b, me) => own,
                _ => {
                    found = Blocks::new(b, me);
                    &found
                }
            };
            let mut last = (N, Touched::default());
            best(legal, |a| site(b, me, own, t, a, &mut last))
        }
    }
}

/// Answer the questions an action leaves to the player who took it, as only
/// then it shows what the action brings. Competencies and Palace tiles stay
/// open: their worth lies in more than could be seen here. Which kinds of
/// questions there were is told as well, a bit for each.
pub fn settle(b: &mut State, me: usize, round: u8, legal: &mut Vec<u16>) -> u32 {
    settle_from(None, b, me, round, legal)
}

/// The same after an action from the position `before`, for which the groups are known.
fn settle_from(before: Option<(&State, &Blocks)>, b: &mut State, me: usize, round: u8, legal: &mut Vec<u16>) -> u32 {
    let mut met = 0;
    for _ in 0..32 {
        if b.over() || b.phase != PH_ACTION || b.round != round {
            return met;
        }
        let t = b.top();
        if t.who as usize != me || matches!(t.kind, T_MAIN | T_LEECH | T_FLOW | T_ENDTURN) {
            return met;
        }
        if matches!(t.kind, T_COMP | T_PALACE | T_LIBELLA) {
            return met | b.open_tasks(me);
        }
        met |= 1 << t.kind;
        let a = match if keeps() { quick(b, me, t, before) } else { None } {
            Some(a) => a,
            None => {
                b.legal(legal);
                if legal.is_empty() {
                    return met;
                }
                answer(b, me, t, legal, before)
            }
        };
        b.apply(a as usize);
    }
    met
}

/// Goods of the next round: the income and what is there to take once a round.
/// After the last one there is none.
pub(crate) fn yearly(st: &State, q: usize) -> (i16, i16, u8, u8, u8, i16) {
    if st.round >= 6 {
        return (0, 0, 0, 0, 0, 0);
    }
    let (p, mut v) = (&st.p[q], st.income_of(q));
    v.0 += 3 * p.palace_is(13) as i16;
    v.1 += 2 * p.palace_is(1) as i16;
    v.2 += p.has_innov(IN_PROF) as u8;
    v.3 += 4 * p.has_comp(CP_POWER) as u8;
    v.4 += p.palace_is(13) as u8;
    v.5 += 3 * p.has_innov(IN_PROF) as i16;
    if p.has_comp(CP_GUILDS) {
        let guilds = st.count_kind(q, GUILD) as i16;
        v.0 += guilds;
        v.5 += guilds;
    }
    if p.faction == FUTURISTS && st.round % 2 == 1 {
        match p.future[st.round as usize / 2] {
            0 => v.1 += 2,
            1 => v.4 += 2,
            _ => {}
        }
    }
    v
}

/// About how many points a tile brings until the end, bought now.
fn tile_worth(st: &State, q: usize, i: usize) -> f32 {
    let p = &st.p[q];
    let incomes = 6.0 - st.round.clamp(1, 6) as f32;
    let uses = incomes + 1.0;
    let n = |k| st.count_kind(q, k) as f32;
    let step = |x: usize, at: [usize; 3]| [0.0, 8.0, 12.0, 18.0][at.iter().filter(|&&a| x >= a).count()];
    match i {
        IN_DEUS => 7.0 + 4.0 * uses,
        IN_TRADE => 2.0 * uses * n(GUILD),
        IN_PROF => 6.5 * uses,
        IN_ARCH => 10.0 + 1.4 * (0..KINDS).filter(|&k| p.occ & st.kinds[k] != 0).count() as f32,
        IN_CENSUS => step(p.occ.count_ones() as usize, [7, 9, 11]),
        IN_COLLEGE => 5.0 * n(SCHOOL),
        IN_COMMS => step(st.groups(q).len(), [4, 5, 6]),
        IN_LEAGUE => 5.0 * p.city_count() as f32,
        IN_LIBRARY => {
            let mut s = p.sci;
            s.sort_unstable();
            (s[2] + s[3]) as f32
        }
        IN_SEWER => 2.0 * n(WORKSHOP),
        IN_STEAM => 14.0,
        IN_STEEL => step(p.bridges as usize, [1, 2, 3]),
        IN_WORKSHOP => 4.0 + 6.5 * incomes,
        IN_GUILD => 6.0 + 4.0 * incomes,
        IN_SCHOOL => 14.0,
        IN_UNIVERSITY => 9.0 + 2.0 * incomes,
        IN_PALACE => 12.0 + 2.0 * incomes,
        IN_PONTE => 5.0 + 2.0 * p.bridges as f32 + incomes,
        IN_METROPOLIS => st.metropolis(q) as f32,
        IN_CONSTITUTION => st.power_sum(p.occ) as f32,
        _ => 15.0,
    }
}

/// For the tiles a player could still take: how many books are missing for the
/// cheapest, and the best of those that lack no more than one book, or three.
pub fn tiles_ahead(st: &State, q: usize) -> [f32; 3] {
    let mut out = [3.0, 0.0, 0.0f32];
    if st.p[q].n_innov >= 3 || st.phase < PH_SETUP {
        return out;
    }
    let mut missing = [NONE; 6];
    for i in (0..XINNOV).filter(|&i| st.innov_at[i] != NONE) {
        let class = st.innov_at[i] as usize;
        if missing[class] == NONE {
            missing[class] = st.books_missing(q, class as u8);
        }
        let k = missing[class];
        out[0] = out[0].min(k as f32 / 2.0);
        if k <= 3 {
            let w = tile_worth(st, q, i) / 20.0;
            out[2] = out[2].max(w);
            if k <= 1 {
                out[1] = out[1].max(w);
            }
        }
    }
    out
}

#[cfg(test)]
thread_local!(pub(crate) static ANEW: Cell<bool> = const { Cell::new(false) });

/// May numbers that an action cannot have changed be taken from before it? A
/// test compares them with those worked out anew.
#[inline(always)]
fn keeps() -> bool {
    #[cfg(test)]
    return !ANEW.get();
    #[cfg(not(test))]
    true
}

/// Actions written at once: in the output the numbers of one lie far apart.
const BLOCK: usize = 8;

/// Numbers of eight actions, by action.
struct Rows([[f32; NUMS.next_multiple_of(BLOCK)]; BLOCK]);

impl Rows {
    /// Write them as half precision to `out`, from action `at` on.
    fn write(&self, at: usize, out: &mut [u16]) {
        use std::arch::aarch64::*;
        for (c, to) in out.chunks_mut(BLOCK * MOVES).enumerate() {
            let from = self.0.each_ref().map(|x| -> &[f32; BLOCK] { x[c * BLOCK..][..BLOCK].try_into().unwrap() });
            // SAFETY: every Apple chip has these instructions, and `from` are eight numbers each
            let columns = unsafe {
                // a zero has no sign in the output
                let half = |x: *const f32| vcvt_f16_f32(vaddq_f32(vld1q_f32(x), vdupq_n_f32(0.0)));
                let mut r = from.map(|x| vreinterpretq_u16_f16(vcombine_f16(half(x.as_ptr()), half(x.as_ptr().add(4)))));
                // three times the first half of all numbers in turn with the second: rows are columns then
                for _ in 0..3 {
                    let [a, b, c, d, e, f, g, h] = r;
                    r = [vzip1q_u16(a, e), vzip2q_u16(a, e), vzip1q_u16(b, f), vzip2q_u16(b, f), vzip1q_u16(c, g), vzip2q_u16(c, g), vzip1q_u16(d, h), vzip2q_u16(d, h)];
                }
                std::mem::transmute::<[uint16x8_t; BLOCK], [[u16; BLOCK]; BLOCK]>(r)
            };
            for (to, x) in to.chunks_exact_mut(MOVES).zip(&columns) {
                to[at..at + BLOCK].copy_from_slice(x);
            }
        }
    }
}

/// The free spades of an action that turns the land of a hex, if no question
/// comes after it that has to do with the hex; nothing if it is something else.
fn turning(st: &State) -> Option<u8> {
    let t = st.top();
    match (st.tasks(), t.kind) {
        _ if st.phase != PH_ACTION || st.p[t.who as usize].home >= 7 => None,
        (_, T_MAIN) => Some(0),
        ([.., Task { kind: T_ENDTURN, .. }, _], T_SPADES) if t.c == NONE && t.d == MODE_NORMAL && t.b & SP_MORE == 0 => Some(t.a),
        _ => None,
    }
}

/// Is it all the same after a free conversion but for the goods of the player to move? Not if other
/// tasks wait, or if a Futurist can still get goods for points.
fn trading(st: &State) -> bool {
    st.phase == PH_ACTION && matches!(st.tasks(), [Task { kind: T_MAIN, .. }]) && st.p[..st.n()].iter().all(|p| p.profit == [NONE; 2])
}

/// The first numbers: points, goods and power, more or less than before.
#[inline(always)]
fn goods_told(old: &Player, new: &Player, mut num: impl FnMut(f32)) {
    let u = |x: u8, y: u8| x as f32 - y as f32;
    num((new.vp - old.vp) as f32 / 10.0);
    num((new.coins - old.coins) as f32 / 5.0);
    num((new.tools - old.tools) as f32 / 3.0);
    num(u(new.scholars, old.scholars) / 2.0);
    num(u(new.books_total(), old.books_total()) / 3.0);
    for d in 0..4 {
        num(u(new.books[d], old.books[d]) / 2.0);
    }
    for i in 0..3 {
        num(u(new.bowl[i], old.bowl[i]) / 4.0);
    }
}

/// What can be paid for, `can` from `flags`, and how much of it no longer.
#[inline(always)]
fn flags_told(before: u32, can: u32, mut num: impl FnMut(f32)) {
    for i in 0..14 {
        num((can >> i & 1) as f32);
    }
    num(((before & !can).count_ones()) as f32 / 4.0);
}

/// The best of the `tiles` of every price that the player has the books and the coins for.
#[inline(always)]
fn payable(st: &State, me: usize, tiles: &[f32; 6]) -> f32 {
    let read = read(&st.p[me], 0);
    if read != 0 && tile_paid(st, me, st.p[me].old) {
        (0..6).filter(|&k| read >> k & 1 == 1).map(|k| tiles[k]).fold(0.0, f32::max)
    } else {
        0.0
    }
}

/// Room to work in, large enough that it is worth keeping: what is in it is written before it is read.
struct Room {
    own: Blocks,
    other: Blocks,
    rows: Rows,
}
thread_local!(static ROOM: RefCell<Box<Room>> = RefCell::new(Box::new(Room { own: Blocks::none(), other: Blocks::none(), rows: Rows([[0.0; _]; BLOCK]) })));

/// Write the numbers of the actions in `acts`: `out[k * MOVES + i]` is number
/// `k` of the `i`-th.
pub fn consequences(st: &State, acts: impl Iterator<Item = u16>, out: &mut [u16]) {
    ROOM.with_borrow_mut(|room| consequences_in(room, st, acts, out))
}

fn consequences_in(room: &mut Room, st: &State, acts: impl Iterator<Item = u16>, out: &mut [u16]) {
    assert_eq!(out.len(), NMOVES);
    out.fill(0);
    let n = st.n();
    let slot = slots(st);
    let me = slot[0];
    let old = &st.p[me];
    let v1 = told() > 0;
    let mut legal = Vec::new();
    // the best tile of every price
    let mut tiles = [0f32; 6];
    if v1 && st.phase == PH_ACTION && old.n_innov < 3 {
        for i in (0..XINNOV).filter(|&i| st.innov_at[i] != NONE) {
            let k = st.innov_at[i] as usize;
            tiles[k] = tiles[k].max(tile_worth(st, me, i) / 20.0);
        }
    }
    let free = reached(st, me);
    let lands_now = split(st, me, free);
    let Room { own, other, rows } = room;
    own.find(st, me);
    let own = &*own;
    let mut seen = Seen {
        size: [0; 8],
        area: [0; 8],
        science: std::array::from_fn(|d| science(st, &slot, n, d)),
        levels: [0; 8],
        alone: [0; 8],
        goods: [0; 8],
        pass: [0; 8],
        total: 0,
        best: 0,
        income: if v1 { yearly(st, me) } else { st.income_of(me) },
        near: near(&lands_now),
        open: own.power(),
        can: flags(old),
    };
    seen.size[0] = own.area(st, me);
    for k in 1..n {
        seen.size[k] = st.area(slot[k]);
    }
    seen.area = areas(st, n, &seen.size);
    for k in 0..n {
        (seen.pass[k], seen.goods[k]) = (at_pass(st, slot[k]), goods(&st.p[slot[k]]));
        seen.alone[k] = alone(st, slot[k], || seen.pass[k]);
    }
    seen.levels = levels(&seen.science);
    (seen.total, seen.best) = points(&shares(st, &seen.levels, &seen.area), &seen.alone, n);
    let ahead = if told() > 2 { Ahead::new(st, me, own, &lands_now, seen.can, seen.income) } else { None };
    let offered = |st: &State| st.pending_power().fold((0u32, 0u32), |a, x| (a.0 + 1, a.1 + x.1 as u32));
    let before = offered(st);

    // To turn the land of a hex, all of the way or a part of it, does the same wherever it is, but for the hex
    // itself: the numbers of the first action for each of these and each distance from home. An own projection
    // would count for more than its land.
    let spades = if keeps() && old.chrono == 0 { turning(st) } else { None };
    let mut turned: [Option<([f32; NUMS], Option<Turned>)>; 8] = std::array::from_fn(|_| None);

    // a copy for all free conversions
    let trades = keeps() && trading(st);
    let mut traded = None;

    let mut done = 0;
    for a in acts.take(MOVES) {
        if done > 0 && done % BLOCK == 0 {
            rows.write(done - BLOCK, out);
        }
        let row: &mut [f32; NUMS] = rows.0[done % BLOCK].first_chunk_mut().unwrap();
        done += 1;
        // named by two small numbers, as halves are only exact up to 2048
        let p = policy_index(a as usize);
        let name = [(p / 64 + 1) as f32, (p % 64) as f32];
        let (plane, x) = (a as usize / N, a as usize % N);
        let turn = spades.filter(|_| matches!(plane, H_T | H_TP) && free >> x & 1 == 1).and_then(|given| {
            // the only other land in reach is three away
            let far = lands_now.iter().position(|m| m >> x & 1 == 1).unwrap_or(3) as u8;
            let steps = if plane == H_TP { given.max(1) } else { far };
            (given <= steps && steps <= far && far > 0).then_some((far as usize, steps as usize))
        });
        let like = turn.map(|(far, _)| 4 * (plane == H_TP) as usize + far);
        if let (Some((far, steps)), Some((first, more))) = (turn, like.and_then(|k| turned[k].as_ref())) {
            *row = *first;
            if let (Some(t), Some(more)) = (&ahead, more) {
                let mut lands = lands_now;
                if far < 3 {
                    lands[far] &= !bit(x);
                }
                lands[far - steps] |= bit(x);
                t.tell_like(st, a as usize, own, &lands, more, &mut row[TIME_AT..TIME_AT + STEPS]);
            }
            row[SHOWN..].copy_from_slice(&name);
            continue;
        }
        if trades && is_conversion(a as usize) {
            // some goods for others, and all the rest is as it was
            let b = traded.get_or_insert_with(|| copy(st));
            (b.p[me], b.did) = (st.traded(a as usize), [0; EVENTS]);
            let (new, can) = (&b.p[me], flags(&b.p[me]));
            row.fill(0.0);
            let mut to = row.iter_mut();
            goods_told(old, new, |x| *to.next().unwrap() = x);
            let total = seen.total - seen.alone[0] + alone(b, me, || seen.pass[0]);
            row[TOTAL_AT] = (total - seen.total) as f32 / 10.0;
            row[TOTAL_AT + 2] = (total - seen.best) as f32 / 30.0;
            row[OPEN_AT] = seen.open as f32 / 7.0;
            let mut to = row[CAN_AT..].iter_mut();
            flags_told(seen.can, can, |x| *to.next().unwrap() = x);
            row[TURN_AT] = 1.0;
            if v1 {
                row[PAYABLE_AT] = payable(b, me, &tiles);
            }
            row[KINDS_AT + kind_of(a as usize)] = 1.0;
            if let Some(t) = &ahead {
                t.tell_traded(b, own, can, &mut row[TIME_AT..TIME_AT + STEPS]);
            }
            row[SHOWN..].copy_from_slice(&name);
            continue;
        }
        row[PAYABLE_AT..TIME_AT].fill(0.0);
        let mut b = copy(st);
        b.did = [0; EVENTS];
        b.apply(a as usize);
        let met = if v1 { settle_from(keeps().then_some((st, own)), &mut b, me, st.round, &mut legal) } else { 0 };
        let new = &b.p[me];
        let mut at = 0;
        let mut num = |x: f32| {
            row[at] = x;
            at += 1;
        };
        let u = |x: u8, y: u8| x as f32 - y as f32;
        goods_told(old, new, &mut num);
        // within a round nobody else builds or goes anywhere, and only the action itself changes what a player has
        let still = keeps() && st.phase == PH_ACTION && b.phase == st.phase && b.round == st.round;
        let moved = new.occ != old.occ || new.cnt != old.cnt || b.n_bridge != st.n_bridge || b.city != st.city || new.chrono != old.chrono || v1 && b.annex != st.annex;
        let tiles_same = new.n_innov == old.n_innov && new.comps == old.comps && (new.palace_on, new.palace, new.bonus) == (old.palace_on, old.palace, old.bonus);
        let calm = still && tiles_same && (new.passed, new.sail, new.tf, new.cities) == (old.passed, old.sail, old.tf, old.cities);
        let level = new.sci == old.sci;
        if level {
            (0..4).for_each(|_| num(0.0));
        } else {
            (0..4).for_each(|d| num(u(new.sci[d], old.sci[d]) / 3.0));
        }
        num(u(new.keys, old.keys));
        if calm && !moved {
            // what the numbers below count is the same
            (0..13).for_each(|_| num(0.0));
        } else {
            num(u(new.city_count(), old.city_count()));
            num(u(new.sail, old.sail));
            num(u(new.tf, old.tf));
            for i in 0..5 {
                num(u(new.cnt[i], old.cnt[i]));
            }
            num(new.occ.count_ones() as f32 - old.occ.count_ones() as f32);
            num(u(new.bridges, old.bridges));
            num(u(new.n_innov, old.n_innov));
            num(new.comps.count_ones() as f32 - old.comps.count_ones() as f32);
            num(new.passed as u8 as f32 - old.passed as u8 as f32);
        }
        // income of the next round: of the levels it only asks which are at 9 or higher
        let high = |p: &Player| p.sci.map(|l| l >= 9);
        let same_sources = still && tiles_same && (level || high(new) == high(old));
        let same_income = same_sources && !moved;
        let yields = if same_income {
            (0..6).for_each(|_| num(0.0));
            seen.income
        } else {
            let y = &seen.income;
            let x = if same_sources && v1 && st.round < 6 && new.bridges == old.bridges && !new.has_comp(CP_GUILDS) {
                // only the buildings count for more or less
                let (now, then) = (old.income_of_buildings(), new.income_of_buildings());
                (y.0 + then.0 - now.0, y.1 + then.1 - now.1, y.2 + then.2 - now.2, y.3 + then.3 - now.3, y.4, y.5)
            } else if v1 {
                yearly(&b, me)
            } else {
                b.income_of(me)
            };
            num((x.0 - y.0) as f32 / 4.0);
            num((x.1 - y.1) as f32 / 2.0);
            num(u(x.2, y.2));
            num(u(x.3, y.3) / 4.0);
            num(u(x.4, y.4));
            num((x.5 - y.5) as f32 / 3.0);
            x
        };
        // rewards for science after this round and the next
        let round = st.round.max(1) as usize;
        for r in [round, round + 1] {
            let mut x = 0.0;
            if r <= 5 && !level {
                let t = &ROUND_TILES[st.round_tiles[r - 1] as usize];
                let more = if v1 && old.faction == BLESSED { 3 } else { 0 };
                x = u((new.sci[t.disc] + more) / t.per, (old.sci[t.disc] + more) / t.per);
            }
            num(x);
        }
        // what counts at the end
        // the own groups are the same as long as neither buildings nor bridges have changed, nor what these
        // count for: an innovation adds the bridges to it, and a Palace tile makes a city of less
        let counts = (new.innov, new.palace_on, new.palace) == (old.innov, old.palace_on, old.palace);
        let same = !moved && b.annex == st.annex && counts;
        let own = if same {
            own
        } else {
            // more hexes with a building, or in a city, but never less, and one bridge at most
            let (fresh, more) = (new.occ & !old.occ, b.n_bridge - st.n_bridge);
            let laid = if more == 1 { b.bridge[st.n_bridge as usize] } else { (0, 0) };
            let step = Step {
                new: fresh,
                ends: if more == 1 { bit(laid.0 as usize) | bit(laid.1 as usize) } else { 0 },
                other: (0..KINDS).fold(b.neutral ^ st.neutral | b.annex ^ st.annex, |m, k| m | b.kinds[k] ^ st.kinds[k]),
                city: b.city & !st.city,
            };
            let simple = still && counts && fresh.count_ones() + more as u32 <= 1 && old.occ & !new.occ == 0 && st.city & !b.city == 0;
            if !(simple && other.find_after(own, &b, me, &step)) {
                other.find(&b, me);
            }
            &*other
        };
        let mut size = seen.size;
        // it hangs on nothing but where buildings, projections and bridges are, and how far these reach
        let spread = |s: &State, p: &Player| (p.occ, p.chrono, s.n_bridge, p.range(), p.palace_on, p.palace);
        if (moved || new.sail != old.sail || new.palace_on != old.palace_on) && !(keeps() && spread(&b, new) == spread(st, old)) {
            size[0] = own.area(&b, me);
        }
        // the others only get power for a building next to theirs, and the Futurists goods
        let idle = still && (1..n).all(|k| goods(&b.p[slot[k]]) == seen.goods[k]);
        let mut alone_then = seen.alone;
        alone_then[0] = alone(&b, me, || if calm && !moved && level { seen.pass[0] } else { at_pass(&b, me) });
        let (total, best) = if idle && level && size[0] == seen.size[0] {
            (seen.total - seen.alone[0] + alone_then[0], seen.best)
        } else {
            if !idle {
                (1..n).for_each(|k| alone_then[k] = alone(&b, slot[k], || if still { seen.pass[k] } else { at_pass(&b, slot[k]) }));
            }
            let area = if still && size[0] == seen.size[0] { seen.area } else { areas(&b, n, &size) };
            // levels change for the player to move, and between rounds for all
            let levels = if still && level {
                seen.levels
            } else {
                levels(&std::array::from_fn(|d| if still && new.sci[d] == old.sci[d] { seen.science[d] } else { science(&b, &slot, n, d) }))
            };
            points(&shares(&b, &levels, &area), &alone_then, n)
        };
        num(u(size[0], seen.size[0]) / 3.0);
        num((total - seen.total) as f32 / 10.0);
        num((best - seen.best) as f32 / 10.0);
        num((total - best) as f32 / 30.0);
        // what can be done next
        // with the same range each new building only adds what is around it, and takes its own hex
        let grown = new.occ ^ old.occ;
        let ways = still && b.n_bridge == st.n_bridge && b.fresh == st.fresh && new.roots() == old.roots() | grown;
        let ways = ways && b.sailing(me) == st.sailing(me) && (new.palace_on, new.palace) == (old.palace_on, old.palace);
        let places = ways && grown == 0;
        let free = if places {
            free
        } else if ways && grown.count_ones() == 1 && new.faction != MOLES && !new.palace_is(9) {
            (free | b.reach_from(me, grown.trailing_zeros() as usize) & !b.closed(me)) & !grown
        } else {
            reached(&b, me)
        };
        let lands_then = split(&b, me, free);
        let r = near(&lands_then);
        for d in 0..3 {
            num((r[d] as f32 - seen.near[d] as f32) / 4.0);
        }
        let o = if moved { own.power() } else { seen.open };
        num(o as f32 / 7.0);
        num(u(o, seen.open) / 3.0);
        let can = flags(new);
        flags_told(seen.can, can, &mut num);
        // whose turn it is then, and what for
        let over = b.over();
        let next = if over { Task::default() } else { b.top() };
        num((!over && b.to_move() == me) as u8 as f32);
        num((over || b.round != st.round) as u8 as f32);
        let questions = if v1 { met } else { (!over as u32) << next.kind };
        let asked = |kinds: &[u8]| (questions & kinds.iter().fold(0, |m, &k| m | 1 << k) != 0) as u8 as f32;
        num(asked(&[T_COMP, T_LIBELLA]));
        num(asked(&[T_CITY]));
        num(asked(&[T_PALACE]));
        num(asked(&[T_SPADES, T_BRIDGE, T_NEUTRAL, T_PLACEGUILD, T_FREEGUILD, T_CHRONO]));
        num(asked(&[T_ADVANCE, T_ADVONE, T_GAINBOOK, T_KEY]));
        let mut after = offered(&b);
        if v1 && !over && next.kind == T_LEECH {
            // the first offer has left the queue already
            after = (after.0 + 1, after.1 + next.a as u32);
        }
        num((after.0 as f32 - before.0 as f32) / 2.0);
        num((after.1 as f32 - before.1 as f32) / 4.0);
        assert_eq!(at, PAYABLE_AT);
        if v1 && !over && b.round == st.round && kind_of(a as usize) != 10 {
            row[PAYABLE_AT] = payable(&b, me, &tiles);
        }
        if st.cfg.exp > 0 {
            row[LOCKS_AT] = BIG * u(new.locks, old.locks);
            row[LOCKS_AT + 1] = BIG * (new.chrono.count_ones() as f32 - old.chrono.count_ones() as f32);
        }
        row[KINDS_AT + kind_of(a as usize)] = 1.0;
        let time = &mut row[TIME_AT..TIME_AT + STEPS];
        let kept = Kept { calm, moved, income: same_income, places, idle: idle && b.n_bridge == st.n_bridge };
        let more = match &ahead {
            Some(t) => t.tell(st, &b, a as usize, &yields, own, &lands_then, can, kept, time),
            None => {
                time.fill(0.0);
                None
            }
        };
        row[SHOWN..].copy_from_slice(&name);
        if let Some(k) = like.filter(|_| calm && !moved && places && more.is_some() == ahead.is_some()) {
            turned[k] = Some((*row, more));
        }
    }
    if done > 0 {
        let rest = (done - 1) % BLOCK + 1;
        rows.0[rest..].iter_mut().for_each(|x| x.fill(0.0));
        rows.write(done - rest, out);
    }
}

/// The whole state at once: `clone` goes from one of its parts to the next.
fn copy(st: &State) -> State {
    const { assert!(!std::mem::needs_drop::<State>()) };
    // SAFETY: all of it is plain numbers, there is nothing that must not be there twice.
    unsafe { std::ptr::read(st) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn consequences_are_those_of_the_action() {
        let mut rng = Rng::new(5);
        let (mut seen, mut most) = (0, 0);
        for seed in 0..60u64 {
            let cfg = Config { players: 2 + (seed % 4) as u8, draft: (seed / 4 % 5) as u8, map: (seed / 20 % 2) as u8, exp: (seed % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            let mut legal = Vec::new();
            let mut out = vec![0u16; NMOVES];
            while !st.over() {
                st.legal(&mut legal);
                consequences(&st, legal.iter().copied(), &mut out);
                most = most.max(legal.len());
                let me = st.to_move();
                for (i, &a) in legal.iter().enumerate().take(MOVES) {
                    let row: Vec<u16> = (0..NUMS).map(|k| out[k * MOVES + i]).collect();
                    let mut b = st.clone();
                    b.apply(a as usize);
                    assert_eq!((unhalf(row[0]) * 10.0).round() as i16, b.p[me].vp - st.p[me].vp);
                    let index = (unhalf(row[NUMS - 2]) as usize - 1) * 64 + unhalf(row[NUMS - 1]) as usize;
                    assert_eq!(index, policy_index(a as usize));
                    assert_eq!(row[KINDS_AT..TIME_AT].iter().filter(|&&x| x != 0).count(), 1);
                    seen += 1;
                }
                let pass = |a: u16| is_pass(a as usize) || is_conversion(a as usize);
                let rich = legal.iter().copied().filter(|&a| !pass(a)).collect::<Vec<_>>();
                let from = if rich.is_empty() || rng.unit() < 0.04 { &legal } else { &rich };
                let a = from[rng.below(from.len())];
                st.apply(a as usize);
            }
        }
        assert!(seen > 80_000 && most > 60, "{seen} {most}");
    }

    /// All prices at once are judged as the rules judge one, and so are the books for an innovation.
    #[test]
    fn prices_and_books_are_judged_as_by_the_rules() {
        let mut rng = Rng::new(12);
        let mut st = State::new(Config::base(3, 1, 0), &mut rng);
        let (mut paid, mut read_all) = (0, 0);
        for _ in 0..200_000 {
            let mut below = |n: usize| rng.below(n) as i16;
            let p = &mut st.p[0];
            (p.tools, p.coins, p.scholars) = (below(8), below(12), below(4) as u8);
            (p.n_innov, p.home) = (below(4) as u8, below(7) as u8);
            p.bowl.iter_mut().for_each(|x| *x = below(5) as u8);
            p.books.iter_mut().for_each(|x| *x = below(4) as u8);
            p.old = if below(2) == 0 { [NONE; 3] } else { [below(9) as u8, below(4) as u8, below(8) as u8] };
            let [tools, coins, power, stay] = [below(9), below(12), below(7), below(2)];
            let can = p.can_pay(tools, coins, power, stay);
            let said = Purse::of(p).pays(p.old, [[0, tools], [0, coins], [0, power], [0, stay]]);
            assert_eq!(said, 1 | (can as u32) << 1, "{tools} tools, {coins} coins, {power} power, {stay} to stay: {p:?}");
            paid += can as u32;
            let more = below(4) as u8;
            let said = read(&st.p[0], more);
            for class in 0..INNOV_CLASSES {
                let has = st.books_missing(0, class as u8) <= more;
                assert_eq!(said >> class & 1 == 1, has, "class {class} with {more} more: {:?}", st.p[0]);
                read_all += has as u32;
            }
        }
        assert!((30_000..170_000).contains(&paid) && read_all > 100_000, "{paid} {read_all}");
    }

    /// Version 2 differs from 1 only for the Illusionists, the Moles and whoever
    /// has the Palace with the flight, and there it says what the rules say.
    #[test]
    fn savings_and_leaps_are_told_from_version_two_on() {
        let mut rng = Rng::new(9);
        let (mut cheaper, mut further, mut same) = (0, 0, 0);
        for seed in 0..80u64 {
            let cfg = Config { players: 2 + (seed % 4) as u8, draft: (seed / 4 % 5) as u8, map: (seed / 20 % 2) as u8, exp: (seed % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            let (mut legal, mut one, mut two) = (Vec::new(), vec![0u16; NMOVES], vec![0u16; NMOVES]);
            while !st.over() {
                st.legal(&mut legal);
                let me = st.to_move();
                let p = st.p[me];
                tell_here(1);
                consequences(&st, legal.iter().copied(), &mut one);
                let (before, old) = (flags(&p), near(&lands(&st, me)));
                tell_here(2);
                consequences(&st, legal.iter().copied(), &mut two);
                let (after, new) = (flags(&p), near(&lands(&st, me)));
                let jumper = |p: &Player| p.faction == MOLES || p.palace_is(9);
                if p.faction == ILLUSIONISTS {
                    for (i, cost) in [3i16, 4, 6].into_iter().enumerate() {
                        assert_eq!(after >> (7 + i) & 1 == 1, p.power_cap() >= cost - 1);
                    }
                    assert_eq!(before & !after, 0);
                    cheaper += (before != after) as u32;
                } else if jumper(&p) {
                    assert_eq!(before, after);
                    assert!((0..3).all(|d| new[d] >= old[d]));
                    further += (new != old) as u32;
                } else {
                    // an action may bring the Palace with the flight, or the faction
                    let gets = legal.iter().any(|&a| {
                        let mut b = st.clone();
                        b.apply(a as usize);
                        jumper(&b.p[me]) || b.p[me].faction == ILLUSIONISTS
                    });
                    assert!(gets || one == two);
                    same += !gets as u32;
                }
                let pass = |a: u16| is_pass(a as usize) || is_conversion(a as usize);
                let rich = legal.iter().copied().filter(|&a| !pass(a)).collect::<Vec<_>>();
                let from = if rich.is_empty() || rng.unit() < 0.04 { &legal } else { &rich };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
        tell_here(-1);
        assert!(cheaper > 100 && further > 300 && same > 5_000, "{cheaper} {further} {same}");
    }

    #[test]
    fn plain_questions_are_answered_first() {
        tell_here(1);
        let mut rng = Rng::new(6);
        let (mut paid, mut cities, mut same) = (0, 0, 0);
        for seed in 0..60u64 {
            let cfg = Config { players: 2 + (seed % 4) as u8, draft: (seed / 4 % 5) as u8, map: (seed / 20 % 2) as u8, exp: (seed % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            let (mut legal, mut out) = (Vec::new(), vec![0u16; NMOVES]);
            while !st.over() {
                st.legal(&mut legal);
                consequences(&st, legal.iter().copied(), &mut out);
                let me = st.to_move();
                let books = st.p[me].books_total() as i32;
                for (i, &a) in legal.iter().enumerate().take(MOVES) {
                    let row: Vec<f32> = (0..NUMS).map(|k| unhalf(out[k * MOVES + i])).collect();
                    assert_eq!((row[NUMS - 2] as usize - 1) * 64 + row[NUMS - 1] as usize, policy_index(a as usize));
                    assert!(row.iter().all(|x| x.is_finite()) && (0.0..3.0).contains(&row[PAYABLE_AT]));
                    let mut b = st.clone();
                    b.apply(a as usize);
                    let asks = !b.over() && b.phase == PH_ACTION && b.round == st.round && b.to_move() == me;
                    let change = (row[4] * 3.0).round() as i32;
                    match b.top().kind {
                        // the price of a tile, of a book action or of a palace's
                        T_PAYBOOK if asks => {
                            let left = b.p[me].books_total() as i32 - books;
                            assert!(change < left || a as usize == A_INNOV || a as usize == A_INNOV + 10, "{change} {left}");
                            paid += 1;
                        }
                        T_CITY if asks => {
                            assert!((row[0] * 10.0).round() as i16 > b.p[me].vp - st.p[me].vp);
                            cities += 1;
                        }
                        _ if !asks => {
                            assert_eq!(change, b.p[me].books_total() as i32 - books);
                            same += 1;
                        }
                        _ => {}
                    }
                }
                let pass = |a: u16| is_pass(a as usize) || is_conversion(a as usize);
                let rich = legal.iter().copied().filter(|&a| !pass(a)).collect::<Vec<_>>();
                let from = if rich.is_empty() || rng.unit() < 0.04 { &legal } else { &rich };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
        tell_here(-1);
        assert!(paid > 100 && cities > 20 && same > 50_000, "{paid} {cities} {same}");
    }
}
