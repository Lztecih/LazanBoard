//! What the time left and the others make of a position and of an action, told
//! to a network from version 4 of its inputs on (`acts::TOLD`).
//!
//! `encode.rs`, `relate.rs` and `acts.rs` say exactly how things are now. What
//! they are worth is often a product of two of them: an income and the rounds it
//! still comes, the points of a later round tile and the pieces left for it, a
//! building that can be paid for next round and what that round gives for it. A
//! network finds few of these by itself (docs/council-report-2026-12-29.html),
//! so they are worked out here:
//!
//!   * for every player the numbers of `stand.rs`: what comes back every round,
//!     what the tiles of the next rounds can still pay, turns against the
//!     others' turns, what can be paid for after the next income;
//!   * for every action: what it would score in a later round, what it brings
//!     every round times the rounds left, which next steps it opens or closes
//!     now and after the income and what these score, how many others can take
//!     the same thing before the next turn, the turns left, the way to a city.
//!
//! All of it is 0 outside the action phase; only the hexes of free spades that
//! science brings at the end of a round have the numbers of an action.

use crate::acts::{flags_with, leaps, read, settle, tile_paid, told, yearly, Kept, Purse};
use crate::data::*;
use crate::encode::half;
use crate::hex::*;
use crate::relate::pass_points;
use crate::stand::{each, extra, known, once, reward, turns, turns_with, way, Blocks, HAVE};
use crate::state::*;

/// Numbers for each player, behind those of `relate` and `more`.
pub const TIME: usize = HAVE;
/// Numbers for each action, behind its kind.
pub const STEPS: usize = 39;
/// The first ones of `stand.rs` count rounds, up to six of them.
const ROUNDS: usize = 10;

/// Next steps of a player: a Workshop, a Guild, a School, a Palace, a
/// University, sailing, terraforming, a scholar for a discipline, an innovation.
const NEXT: usize = 9;
/// Those that are also looked at after the next income: School to terraforming.
const LATER: std::ops::Range<usize> = 2..7;

/// Where the numbers of an action start that tell of the next steps, of their
/// points, and of the others who want the same.
const DOORS: usize = 11;
const POINTS: usize = DOORS + NEXT + LATER.end - LATER.start;
const WANTED: usize = POINTS + 5;

/// The numbers of each player: `out` is the place for the one in slot 0, 1, ….
pub fn time_parts(st: &State, slot: &[usize; MAXP], mut out: impl FnMut(usize, usize, u16)) {
    if !known(st) {
        return;
    }
    let mut place = [0; MAXP];
    (0..st.n()).for_each(|k| place[slot[k]] = k);
    each(st, |q, i, x| {
        if i < TIME {
            out(place[q], i, half(if i < ROUNDS { x / 3.0 } else { x }));
        }
    });
}

/// Points the tiles of a round give for what has been done.
fn given(st: &State, round: usize, did: &[u8; EVENTS]) -> i16 {
    let t = &ROUND_TILES[st.round_tiles[round - 1] as usize];
    let mut v = t.vp * did[t.event as usize] as i16;
    if round == 6 {
        let f = FINAL_TILES[st.final_tile as usize];
        v += f.1 * did[f.0 as usize] as i16;
    }
    v
}

/// Goods of an income: coins, tools, scholars, power, books, and points.
type Goods = (i16, i16, u8, u8, u8, i16);

/// Those a bonus tile brings with the next income.
fn tile_goods(p: &Player) -> (i16, i16, u8, u8, u8) {
    if p.bonus == NONE {
        (0, 0, 0, 0, 0)
    } else {
        BONUS_INCOME[p.bonus as usize]
    }
}

/// The first five of them in a row.
fn goods_of(x: (i16, i16, u8, u8, u8)) -> [i16; 8] {
    [x.0, x.1, x.2 as i16, x.3 as i16, x.4 as i16, 0, 0, 0]
}

/// What an income `y` brings without the bonus tile.
fn regular(p: &Player, y: &Goods) -> [i16; 8] {
    let (y, t) = (goods_of((y.0, y.1, y.2, y.3, y.4)), goods_of(tile_goods(p)));
    std::array::from_fn(|i| y[i] - t[i])
}

/// The next income without that of a bonus tile that goes back before it.
pub(crate) fn sure(p: &Player, y: &Goods) -> Goods {
    let t = if p.passed { (0, 0, 0, 0, 0) } else { tile_goods(p) };
    (y.0 - t.0, y.1 - t.1, y.2.saturating_sub(t.2), y.3.saturating_sub(t.3), y.4.saturating_sub(t.4), y.5)
}

/// Points that every pass brings, whatever the bonus tile.
fn passing(st: &State, q: usize) -> i16 {
    let p = &st.p[q];
    3 * p.palace_is(7) as i16 * st.count_kind(q, SCHOOL) as i16
        + 2 * p.has_innov(IN_TRADE) as i16 * st.count_kind(q, GUILD) as i16
        + (2 * p.has_comp(CP_CITY) as i16 + 3 * p.palace_is(19) as i16) * p.city_count() as i16
        + p.has_comp(CP_LOWEST) as i16 * p.sci.iter().copied().min().unwrap_or(0) as i16
}

/// Is a bonus tile at work in a round? It goes back when its owner passes, and
/// who has passed holds the one for the next round.
fn holds(st: &State, q: usize, round: usize, tile: u8) -> i16 {
    let p = &st.p[q];
    (p.bonus == tile && round == st.round as usize + p.passed as usize) as i16
}

/// Points for `n` times the same event in a round.
fn event(st: &State, round: usize, e: u8, n: u8) -> i16 {
    let t = &ROUND_TILES[st.round_tiles[round - 1] as usize];
    let f = FINAL_TILES[st.final_tile as usize];
    ((t.event == e) as i16 * t.vp + (round == 6 && f.0 == e) as i16 * f.1) * n as i16
}

/// Points of a Workshop on the best hex that can be paid for, and of the city it
/// would found: `lands` from `acts::lands`, `jumps` from `leaps`, `can` from
/// `flags`, what it brings where from `plain`, `own` the groups.
fn workshop(st: &State, q: usize, plain: &Plain, own: &Blocks, lands: &[Mask; 3], jumps: &[Mask; 2], can: u32) -> i16 {
    let p = &st.p[q];
    let Plain { rim, wet, spade, shop, .. } = *plain;
    let place = |land: Mask| {
        if rim + wet == 0 {
            return 0;
        }
        let (m, on) = (st.m(), |m: Mask| land & m != 0);
        if rim > 0 && wet > 0 && on(m.border & m.near_river) {
            return rim + wet;
        }
        (rim * on(m.border) as i16).max(wet * on(m.near_river) as i16)
    };
    let [tunnel, flight] = *jumps;
    let (far, jump) = (tunnel | flight, if p.faction == MOLES { 2 + st.n() as i16 } else { 5 });
    let mut best = 0;
    for d in (0..3).filter(|&d| can >> (10 + d) & 1 == 1) {
        let (near, far) = (lands[d] & !far, lands[d] & far);
        if near != 0 {
            best = best.max(place(near) + spade * d as i16);
        }
        if far != 0 {
            best = best.max(place(far) + spade * d as i16 + jump);
        }
    }
    best + shop + founds(own, lands, can) as i16 * plain.town
}

/// Classes of innovations that can be paid for once the action is over: in the
/// middle of it all at hand counts as well, see `free_flags`.
fn affords(st: &State, q: usize) -> u8 {
    let k = read(&st.p[q], 0);
    if k != 0 && tile_paid(st, q, [NONE; 3]) { k } else { 0 }
}

/// Points of the best innovation of the classes in `paid`, by itself: at once and at the pass.
fn prize(st: &State, q: usize, own: &Blocks, round: usize, paid: u8) -> i16 {
    let (p, track, sail) = (&st.p[q], event(st, round, EV_TRACK, 1), sailed(&st.p[q]));
    let n = |k: usize| st.count_kind(q, k) as i16;
    let step = |x: usize, at: [usize; 3]| [0, 8, 12, 18][at.iter().filter(|&&a| x >= a).count()];
    let levels = |n: u8| event(st, round, EV_LEVEL, n) + (n * p.palace_is(18) as u8) as i16;
    let of = |i: usize| match i {
        IN_DEUS => levels(4),
        IN_TRADE => 2 * n(GUILD),
        IN_ARCH => 10 + levels((0..KINDS).filter(|&k| p.occ & st.kinds[k] != 0).count() as u8),
        IN_CENSUS => step(p.occ.count_ones() as usize, [7, 9, 11]),
        IN_COLLEGE => 5 * n(SCHOOL),
        IN_COMMS => step(own.groups(), [4, 5, 6]),
        IN_LEAGUE => 5 * p.city_count() as i16,
        IN_LIBRARY => {
            let mut s = p.sci;
            s.sort_unstable();
            (s[2] + s[3]) as i16
        }
        IN_SEWER => 2 * n(WORKSHOP),
        IN_STEAM => (p.tf < 2) as i16 * (track + 6 * (p.tf > 0) as i16) + (p.sail < 3) as i16 * (track + sail),
        IN_STEEL => step(p.bridges as usize, [1, 2, 3]),
        IN_MONUMENT => 7,
        IN_METROPOLIS => metropolis(own.largest as u32),
        IN_CONSTITUTION => st.power_sum(p.occ) as i16,
        _ => 0,
    };
    (0..XINNOV).filter(|&i| st.innov_at[i] != NONE && paid >> st.innov_at[i] & 1 == 1).map(of).max().unwrap_or(0)
}

/// Would a Workshop found a city by itself? It is looked at for `lands` only,
/// from `acts::lands`; `can` is from `flags`.
fn founds(own: &Blocks, lands: &[Mask; 3], can: u32) -> bool {
    // only a group of three or more can become one with a Workshop, or two that it joins
    if own.size < 3 {
        return false;
    }
    let land = (0..3).filter(|&d| can >> (10 + d) & 1 == 1).fold(0, |m, d| m | lands[d]) & !own.shut;
    // to join more of them never makes it less
    land & own.ripe != 0 || Bits(land & (own.twice | own.once & own.mixed)).any(|x| own.is_ripe(&own.at(bit(x)).worth))
}

/// Points for the next step of sailing.
fn sailed(p: &Player) -> i16 {
    match (p.sail, p.home == LAKE) {
        (0, _) => 2,
        (1, false) | (2, true) => 0,
        (1, true) => 3,
        _ => 4,
    }
}

/// Points for the next steps in a round, those of its pass included, as far as
/// they hang on nothing but tiles, tracks, Schools and cities.
#[derive(Clone, Copy, Default)]
struct Plain {
    of: [i16; NEXT],
    /// For a level in a discipline, and for a city.
    level: i16,
    town: i16,
    /// For a Workshop: at the border, by the river, for each spade before it, and in any case.
    rim: i16,
    wet: i16,
    spade: i16,
    shop: i16,
}

fn plain(st: &State, q: usize, round: usize) -> Plain {
    let p = &st.p[q];
    let one = |e: u8, n: u8| event(st, round, e, n);
    let level = one(EV_LEVEL, 1) + p.palace_is(18) as i16;
    let bonus = |b: u8| holds(st, q, round, b);
    let sail = sailed(p);
    let track = one(EV_TRACK, 1);
    let big = one(EV_BIG, 1) + 4 * bonus(RB_BIG);
    // what the own Palace pays, if its tile is there already
    let trade = 2 * p.has_innov(IN_TRADE) as i16;
    let best = (0..XCITY).filter(|&c| st.city_left[c] > 0).map(|c| CITY_VP[c]).max().unwrap_or(0);
    let town = best + one(EV_CITY, 1) + 4 * p.has_comp(CP_FOUND) as i16 + 2 * p.has_comp(CP_CITY) as i16;
    let once = |t: usize| match t {
        5 => 2 * level,
        7 => 3 * st.count_kind(q, SCHOOL) as i16,
        11 => town,
        14 => (p.sail..(p.sail + 2).min(3)).map(|s| track + if p.home == LAKE { [2, 3, 0] } else { [2, 0, 4] }[s as usize]).sum(),
        15 => one(EV_SPADE, 2) + one(EV_WORKSHOP, 1),
        16 => one(EV_GUILD, 1) + 3 * bonus(RB_GUILD) + trade,
        17 => 10,
        19 => 3 * p.city_count() as i16,
        20 => 4 * level,
        _ => 0,
    };
    let palace = match p.palace {
        _ if p.palace_on => 0,
        // in a Standard draft the tile is chosen when the Palace stands
        0 => (1..=XPALACES).filter(|&t| st.palaces >> t & 1 == 1).map(once).max().unwrap_or(0),
        t => once(t as usize),
    };
    let of = [
        0,
        one(EV_GUILD, 1) + 3 * p.palace_is(13) as i16 + 3 * bonus(RB_GUILD) + trade - bonus(RB_WORKSHOPS),
        // a competency comes with levels, about two of them
        one(EV_SCHOOL, 1) + 2 * level + 3 * p.palace_is(7) as i16 + bonus(RB_SCHOOL) * level - trade,
        big + palace - trade,
        big + 2 * level - 3 * p.palace_is(7) as i16,
        track + sail,
        track + if p.tf == 0 { 0 } else { 6 },
        2 * bonus(RB_SEND) + 2 * p.has_comp(CP_SEND) as i16,
        one(EV_INNOVATION, 1),
    ];
    Plain {
        of,
        level,
        town: town + 3 * p.palace_is(19) as i16,
        rim: 3 * p.has_comp(CP_BORDER) as i16 + one(EV_BORDER, 1),
        wet: 2 * bonus(RB_RIVER) + 2 * (p.faction == NAVIGATORS) as i16,
        spade: one(EV_SPADE, 1),
        shop: one(EV_WORKSHOP, 1) + 2 * p.palace_is(12) as i16 + bonus(RB_WORKSHOPS),
    }
}

/// Points of a scholar for the levels in the best discipline, `level` for each.
fn climb(st: &State, q: usize, level: i16) -> i16 {
    if level == 0 {
        return 0;
    }
    let p = &st.p[q];
    let up = |d: usize| {
        let n = if st.slots[d] & 1 == 0 { 3 } else if st.slots[d] & 0b1110 != 0b1110 { 2 } else { 1 };
        let top = if p.sci[d] <= 7 && p.keys == 0 { 7 } else if st.top12[d] == NONE { 12 } else { 11 };
        n.min(top.max(p.sci[d]) - p.sci[d])
    };
    level * (0..4).map(up).max().unwrap() as i16
}

impl Plain {
    /// With the points of the cities that Guild, Palace and University found.
    fn with(&self, own: &Blocks) -> [i16; NEXT] {
        let mut out = self.of;
        for (k, i) in [1, 3, 4].into_iter().enumerate() {
            out[i] += (own.ups >> (k + 1) & 1) as i16 * self.town;
        }
        out
    }
}

/// The next steps a player has the pieces for, a bit for each.
fn able(st: &State, q: usize) -> u32 {
    let p = &st.p[q];
    let own = |k: usize| st.own_kind(q, k);
    let room = |k: usize| p.cnt[k] < SUPPLY[k];
    let f: [bool; NEXT] = [
        room(WORKSHOP),
        own(WORKSHOP) && room(GUILD),
        own(GUILD) && room(SCHOOL),
        own(GUILD) && room(PALACE),
        own(SCHOOL) && room(UNIVERSITY),
        p.sail < 3,
        p.tf < 2,
        true,
        true,
    ];
    f.iter().enumerate().fold(0, |a, (i, &b)| a | (b as u32) << i)
}

/// Those of the next steps in `able` a player could take now. `can` is from
/// `flags`, `lands` from `acts`, `tile` whether an innovation can be paid for.
fn steps(st: &State, q: usize, able: u32, lands: &[Mask; 3], can: u32, tile: bool) -> u32 {
    if st.p[q].passed {
        return 0;
    }
    let on = |i: usize| can >> i & 1 == 1;
    let shop = land_for(lands, can);
    let guild = on(1) || on(0) && able >> 1 & 1 == 1 && st.guild_is_cheap(q);
    // the prices of the others have the same places there
    let others = can & 0b1111100;
    able & (shop as u32 | (guild as u32) << 1 | others | ((st.p[q].scholars > 0) as u32) << 7 | (tile as u32) << 8)
}

/// The goods of a player after the reward for science and the next income.
pub(crate) fn richer(st: &State, q: usize, y: &Goods) -> Player {
    let mut p = st.p[q];
    p.old = [NONE; 3];
    let t = &ROUND_TILES[st.round_tiles[st.round as usize - 1] as usize];
    let k = (p.sci[t.disc] + if p.faction == BLESSED { 3 } else { 0 }) / t.per;
    match t.reward {
        RW_SCHOLAR => p.gain_scholars(k),
        RW_POWER4 => p.gain_power(4 * k),
        RW_POWER3 => p.gain_power(3 * k),
        RW_COIN => p.coins += k as i16,
        RW_TOOL => p.tools += k as i16,
        RW_BOOK => p.books[0] += k,
        _ => {}
    }
    p.coins += y.0;
    p.tools += y.1;
    p.gain_scholars(y.2);
    p.gain_power(y.3 + 5 * (p.faction == PSYCHICS) as u8);
    p.books[0] += y.4;
    p
}

/// What there is to pay with then, `Purse::of` the player `richer` gives.
fn purse_then(st: &State, q: usize, y: &Goods) -> Purse {
    let p = &st.p[q];
    let t = &ROUND_TILES[st.round_tiles[st.round as usize - 1] as usize];
    let k = ((p.sci[t.disc] + if p.faction == BLESSED { 3 } else { 0 }) / t.per) as i16;
    let of = |reward: u8| if t.reward == reward { k } else { 0 };
    let power = 4 * of(RW_POWER4) + 3 * of(RW_POWER3) + y.3 as i16 + 5 * (p.faction == PSYCHICS) as i16;
    // from the first bowl to the second, then on to the third
    let [one, two, three] = p.bowl.map(|x| x as i16);
    let up = power.min(one);
    let on = (power - up).min(two + up);
    Purse {
        tools: p.tools + y.1 + of(RW_TOOL),
        coins: p.coins + y.0 + of(RW_COIN),
        power: three + on + (two + up - on) / 2,
        scholars: p.scholars as i16 + (y.2 as i16 + of(RW_SCHOLAR)).min(p.scholars_left() as i16),
    }
}

/// Those of the next steps in `able` and `LATER` that can be paid for after the
/// next income; `y` is from `yearly`.
fn then(st: &State, q: usize, able: u32, y: &Goods) -> u32 {
    if st.round >= 6 {
        return 0;
    }
    let (p, y) = (&st.p[q], sure(&st.p[q], y));
    let purse = purse_then(st, q, &y);
    debug_assert_eq!(purse, Purse::of(&richer(st, q, &y)));
    let paid = purse.pays([NONE; 3], [
        [3, 4, 5, 0, 1, 0, 0, 0],
        [5, 6, 8, 4, if p.home == PLAINS { 1 } else { 5 }, 0, 0, 0],
        [0; 8],
        [0, 0, 0, 1, 1, 0, 0, 0],
    ]);
    // a scholar goes along with the last two
    able & (paid & if purse.scholars > 0 { 0b11111 } else { 0b111 }) << LATER.start
}

/// `flags`, with everything at hand free to be converted: in the middle of an
/// action it is not, but what is asked here comes after it.
fn free_flags(p: &Player) -> u32 {
    flags_with(p, [NONE; 3])
}

/// What another player can take before the next turn, and after the next income.
#[derive(Clone, Copy, Default)]
struct Rival {
    /// Has a turn left in this round.
    here: bool,
    /// Hexes to build on or, from version 5 on, to reserve with a projection, now and then.
    hexes: [Mask; 2],
    /// Schools or Universities, Palaces whose tile is still to be chosen.
    learn: [bool; 2],
    palace: [bool; 2],
    power: [i16; 2],
    /// Book actions with the books and something to do for them.
    reads: [u16; 2],
    /// Can open an action that has been used.
    lock: bool,
    /// Classes of innovations that can be paid for.
    tiles: [u8; 2],
    /// The neutral School of an innovation, which brings a competency too.
    school: [bool; 2],
    man: [bool; 2],
    comps: u32,
}

/// Who has passed takes nothing more in this round, but comes back in the next.
fn rival(st: &State, q: usize) -> Rival {
    let p = &st.p[q];
    let last = st.round >= 6;
    if p.passed && last {
        return Rival::default();
    }
    // some bonus tile it will be: that of now stands for it
    let rich = if last { *p } else { richer(st, q, &yearly(st, q)) };
    // the Psychics take their 5 power before another action of the same turn
    let mut now = *p;
    if p.faction == PSYCHICS && p.used >> S_PSYCH & 1 == 0 {
        now.gain_power(5);
    }
    // what the goods pay for: an innovation, a School, a University, a Palace
    let price = if st.count_kind(q, PALACE) > 0 { 0 } else { 5 };
    let buys = |g: &Player| Purse::of(g).pays(g.old, [[0, 3, 5, 4], [price, 5, 8, 6], [0; 4], [0; 4]]);
    let buys = [buys(&now), if last { 0 } else { buys(&rich) }];
    // what kind the books of the income are is free to choose
    let more = rich.books_total() - p.books_total();
    let tiles = [if buys[0] & 1 == 1 { read(p, 0) } else { 0 }, if buys[1] & 1 == 1 { read(p, more) } else { 0 }];
    let class = |i: usize| if st.innov_at[i] == NONE { 0 } else { 1 << st.innov_at[i] };
    let towers = (IN_WORKSHOP..=IN_MONUMENT).fold(0u8, |m, i| m | class(i));
    let free = st.targets(q, MODE_NORMAL);
    let [tunnel, flight] = leaps(st, q);
    let less = (p.faction == ILLUSIONISTS) as i16;
    let hexes = |g: &Player, later: bool| {
        // a neutral building of an innovation needs the spades of its hex only
        let neutral = tiles[later as usize] & towers != 0;
        let room = g.cnt[WORKSHOP] < SUPPLY[WORKSHOP];
        if g.home >= 7 || !room && !neutral {
            return 0;
        }
        // free spades: how many, the power for them, whether they can be had;
        // a Lock Breaker opens a space that has been used
        let again = later || p.locks > 0;
        let unused = |s: usize| again || g.used >> s & 1 == 0;
        let tile = p.bonus == RB_SPADE && if later { p.passed } else { unused(S_BONUS_SPADE) };
        let power = |k: usize| (POWER_COST[k] as i16 - less, again || st.used_power >> k & 1 == 0);
        let ((one, a), (two, b)) = (power(PA_SPADE1), power(PA_SPADE2));
        let book = |k: usize| st.book_actions.contains(&(k as u8)) && g.books_total() >= BOOK_COST[k] && (again || st.used_book >> k & 1 == 0);
        // more of them never cost more, so of those without power the most count
        let most = if book(BA_SPADES) {
            3
        } else if p.palace_is(2) && unused(S_PAL_SPADES) {
            2
        } else {
            (tile || p.has_innov(IN_DEUS) && unused(S_DEUS)) as i16
        };
        // a Workshop in these three ways, and a neutral building, for each of the four distances
        let ways = if room { 1 | (a as u32) << 4 | (b as u32) << 8 } else { 0 } | (neutral as u32) << 12;
        let far: [i16; 16] = std::array::from_fn(|i| i as i16 % 4);
        let [m, r, dig] = [most, g.spade_rate(), 2 * (g.faction == GOBLINS) as i16];
        let less = [m, m, m, m, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0];
        let coins: [i16; 16] = std::array::from_fn(|i| if i < 12 { (2 - dig * far[i]).max(0) } else { price });
        let power = [0, 0, 0, 0, one, one, one, one, two, two, two, two, 0, 0, 0, 0];
        let pays = |more: i16, man: i16| {
            let tools = std::array::from_fn(|i| (far[i] - less[i]).max(0) * r + (i < 12) as i16 + more);
            let can = Purse::of(g).pays(g.old, [tools, coins, power, [man; 16]]);
            // the land at each distance that is within the means
            (0..7u8).filter(|&t| can >> spades_between(t, g.home) & ways != 0).fold(0, |m, t| m | st.terr[t as usize])
        };
        let mut m = free & pays(0, 0);
        if tunnel != 0 {
            m |= tunnel & pays(1, 0);
        }
        if flight != 0 && g.scholars > 0 {
            m |= flight & pays(0, 1);
        }
        // the free Workshop at home, whatever the reach
        if room && book(BA_HOME) {
            m |= st.home_spots(q);
        }
        m
    };
    // the action of the projection card holds any empty hex in reach, whatever its land is
    let holds = |later: bool| {
        let on = if later { p.passed } else { p.locks > 0 || p.used >> S_BONUS_CHRONO & 1 == 0 };
        if told() > 4 && p.bonus == RB_CHRONO && on { st.chrono_spots(q) } else { 0 }
    };
    let up = |from: usize, to: usize| st.own_kind(q, from) && p.cnt[to] < SUPPLY[to];
    let learn = (up(GUILD, SCHOOL) as u32) << 1 | (up(SCHOOL, UNIVERSITY) as u32) << 2;
    let palace = ((p.palace == 0 && up(GUILD, PALACE)) as u32) << 3;
    // the income brings books, it takes none
    let aims = st.book_actions.iter().map(|&k| k as usize).filter(|&k| rich.books_total() >= BOOK_COST[k] && st.book_target(q, k)).fold(0, |m, k| m | 1u16 << k);
    let reads = |g: &Player| {
        let can = |k: usize| g.books_total() >= BOOK_COST[k] && (k != BA_SCHOLAR || g.scholars_left() > 0 || g.faction == MECHAS);
        Bits(aims as Mask).filter(|&k| can(k)).fold(0, |m, k| m | 1u16 << k)
    };
    Rival {
        here: !p.passed,
        hexes: [hexes(&now, false) | holds(false), if last { 0 } else { hexes(&rich, true) | holds(true) }],
        learn: buys.map(|b| b & learn != 0),
        palace: buys.map(|b| b & palace != 0),
        power: [now.power_cap() + less, if last { 0 } else { rich.power_cap() + less }],
        reads: [reads(p), if last { 0 } else { reads(&rich) }],
        lock: p.locks > 0,
        school: tiles.map(|t| t & class(IN_SCHOOL) != 0),
        tiles,
        man: [p.scholars > 0, !last && rich.scholars > 0],
        comps: p.comps,
    }
}

/// `lands` and the hexes of the own projections: those can be built on in the
/// next turn whatever the reach is, see `State::targets`.
fn held(st: &State, q: usize, lands: &[Mask; 3]) -> [Mask; 3] {
    let (p, mut out) = (&st.p[q], *lands);
    for x in Bits(p.chrono) {
        let d = spades_between(st.terrain_at(x), p.home) as usize;
        if d < 3 {
            out[d] |= bit(x);
        }
    }
    out
}

/// What is the same for every action of a position.
pub struct Ahead {
    me: usize,
    round: usize,
    /// Incomes still to come.
    left: f32,
    income: Goods,
    /// That without the bonus tile.
    regular: [i16; 8],
    able: u32,
    steps: u32,
    then: u32,
    /// Points for these: `now` for those in `steps`, `next` for those in `then`.
    plain: [Plain; 2],
    now: [i16; NEXT],
    next: [i16; NEXT],
    /// The most of those in `steps`.
    best: i16,
    /// What they hang on: places, those a tunnel or a flight leads to, prices, classes of innovations, Schools.
    lands: [Mask; 3],
    jumps: [Mask; 2],
    can: u32,
    paid: u8,
    schools: u8,
    /// Points for a pass whatever the bonus tile.
    passing: i16,
    extra: u32,
    turns: f32,
    most: f32,
    city: (f32, f32),
    /// Tiles of cities still to be chosen.
    cities: u8,
    /// How often all that is there once a round can still be used, and whether that hangs on no building.
    uses: u32,
    anywhere: bool,
    /// Classes of the innovations on offer, and those with only one left.
    offer: u8,
    single: u8,
    rivals: [Rival; MAXP],
    /// How many of them could take each hex, now and then.
    takers: [Count; 2],
}

/// How many of up to seven masks each hex is in, by binary digits.
#[derive(Clone, Copy)]
struct Count([Mask; 3]);

impl Count {
    fn of(masks: impl Iterator<Item = Mask>) -> Count {
        let mut digits = [0; 3];
        for mut m in masks {
            for d in &mut digits {
                (*d, m) = (*d ^ m, *d & m);
            }
        }
        Count(digits)
    }

    fn at(&self, x: usize) -> u32 {
        (0..3).fold(0, |n, i| n | ((self.0[i] >> x & 1) as u32) << i)
    }
}

/// The steps that open (1) and close (-1), written to `doors` from the one with
/// number `first` on, and the points of those.
#[inline(always)]
fn change(before: u32, after: u32, was: &[i16; NEXT], is: &[i16; NEXT], first: usize, doors: &mut [f32]) -> [i16; 2] {
    let mut points = [0; 2];
    doors.fill(0.0);
    let mut left = before ^ after;
    while left != 0 {
        let i = left.trailing_zeros() as usize;
        left &= left - 1;
        if after >> i & 1 == 1 {
            doors[i - first] = 1.0;
            points[0] += is[i];
        } else {
            doors[i - first] = -1.0;
            points[1] += was[i];
        }
    }
    points
}

/// Points of the best step there is.
fn best(steps: u32, points: &[i16; NEXT]) -> i16 {
    (0..NEXT).filter(|&i| steps >> i & 1 == 1).fold(0, |m, i| m.max(points[i]))
}

/// The next steps after an action that has only cost goods and turned the land of a hex.
#[derive(Clone, Copy)]
pub(crate) struct Turned {
    steps: u32,
    now: [i16; NEXT],
    can: u32,
}

/// Is there land for a Workshop that can be paid for? `can` is from `flags`.
fn land_for(lands: &[Mask; 3], can: u32) -> bool {
    (0..3).any(|d| lands[d] != 0 && can >> (10 + d) & 1 == 1)
}

/// How often all actions for once a round together can still be used.
fn used(st: &State, q: usize) -> u32 {
    let [has, left] = once(st, q);
    (6 - st.round) as u32 * has.count_ones() + left.count_ones()
}

impl Ahead {
    /// Nothing if there is nothing to tell. `income` is that of `yearly`, `lands`
    /// and `can` those of `acts` for the player to move, `own` their groups.
    pub(crate) fn new(st: &State, me: usize, own: &Blocks, lands: &[Mask; 3], can: u32, income: Goods) -> Option<Ahead> {
        if !known(st) && !(st.phase == PH_SCIENCE && st.round < 6) {
            return None;
        }
        let round = st.round as usize;
        let p = &st.p[me];
        let (mut offer, mut more) = (0u8, 0u8);
        for class in st.innov_at.iter().filter(|&&class| class != NONE) {
            more |= offer & 1 << class;
            offer |= 1 << class;
        }
        let paid = affords(st, me);
        let lands = held(st, me, lands);
        // after the last pass the river tile in hand is that of the next round
        let c = (st.phase != PH_ACTION).then(|| {
            let mut c = st.clone();
            c.phase = PH_ACTION;
            c
        });
        let mut rivals = [Rival::default(); MAXP];
        let mut most = 0f32;
        for q in (0..st.n()).filter(|&q| q != me) {
            rivals[q] = rival(c.as_ref().unwrap_or(st), q);
            most = most.max(turns(st, q));
        }
        let can = if p.old[0] == NONE { can } else { free_flags(p) };
        let able = able(st, me);
        let steps = steps(st, me, able, &lands, can, paid & offer != 0);
        let plain = [plain(st, me, round), if round < 6 { plain(st, me, round + 1) } else { Plain::default() }];
        let mut now = plain[0].with(own);
        let jumps = leaps(st, me);
        if steps & 1 == 1 {
            now[0] = workshop(st, me, &plain[0], own, &lands, &jumps, can);
        }
        now[7] += climb(st, me, plain[0].level);
        if steps >> 8 & 1 == 1 {
            now[8] += prize(st, me, own, round, paid);
        }
        let extra = if p.passed { 0 } else { extra(st, me) };
        Some(Ahead {
            me,
            round,
            left: (6 - round) as f32,
            income,
            regular: regular(p, &income),
            able,
            steps,
            then: then(st, me, able, &income),
            now,
            next: plain[1].with(own),
            best: best(steps, &now),
            plain,
            lands,
            jumps,
            can,
            paid,
            schools: st.count_kind(me, SCHOOL),
            passing: passing(st, me),
            extra,
            turns: turns_with(p, extra),
            most,
            city: way(st, me, own),
            cities: st.tasks().iter().filter(|t| t.kind == T_CITY && t.who as usize == me).count() as u8,
            uses: used(st, me),
            anywhere: p.bonus != RB_BRIDGE && once(st, me)[0] & (1 << S_PAL_DOWN | 1 << S_PAL_GUILD | 1 << S_GUILDS) == 0,
            offer,
            single: offer & !more,
            takers: [Count::of(rivals.iter().filter(|r| r.here).map(|r| r.hexes[0])), Count::of(rivals.iter().map(|r| r.hexes[1]))],
            rivals,
        })
    }

    /// How many others could take what an action takes, now and after the next
    /// income, and whether there is only one of it.
    fn wanted(&self, st: &State, a: usize) -> (u32, u32, bool) {
        let count = |f: &dyn Fn(&Rival) -> bool| self.rivals.iter().filter(|r| r.here && f(r)).count() as u32;
        // in the next round all are back; the own seat and empty ones are blank
        let both = |f: &dyn Fn(&Rival, usize) -> bool| (count(&|r| f(r, 0)), self.rivals.iter().filter(|r| f(r, 1)).count() as u32);
        if a < G0 {
            let (plane, x) = (a / N, a % N);
            return match plane {
                H_TB | H_T | H_TP | H_PLACE if st.m().land >> x & 1 == 1 => {
                    (self.takers[0].at(x), self.takers[1].at(x), true)
                }
                H_SCHOOL | H_UNIV => {
                    let (now, then) = both(&|r, k| r.learn[k]);
                    (now, then, false)
                }
                H_PALACE => {
                    let (now, then) = both(&|r, k| r.palace[k]);
                    (now, then, false)
                }
                _ => (0, 0, false),
            };
        }
        if (A_SCHOLAR..A_POWER).contains(&a) {
            let (d, k) = ((a - A_SCHOLAR) / 3, (a - A_SCHOLAR) % 3);
            let (now, then) = if k < 2 { both(&|r, i| r.man[i]) } else { (0, 0) };
            return (now, then, k == 0 || k == 1 && (st.slots[d] & 0b1110).count_ones() == 2);
        }
        if (A_POWER..A_BOOK).contains(&a) {
            let k = a - A_POWER;
            let used = st.used_power >> k & 1 == 1;
            let (now, then) = both(&|r, i| r.power[i] >= POWER_COST[k] as i16 && (i == 1 || !used || r.lock));
            return (now, then, true);
        }
        if let Some(k) = BOOKS.of(a) {
            let used = st.used_book >> k & 1 == 1;
            let (now, then) = both(&|r, i| r.reads[i] >> k & 1 == 1 && (i == 1 || !used || r.lock));
            return (now, then, true);
        }
        if let Some(i) = INNOVS.of(a) {
            let class = st.innov_at[i];
            let (now, then) = if class == NONE { (0, 0) } else { both(&|r, k| r.tiles[k] >> class & 1 == 1) };
            return (now, then, true);
        }
        if PASSES.has(a) {
            let c = count(&|_| true);
            return (c, c, true);
        }
        if PALACES.has(a) {
            let (now, then) = both(&|r, k| r.palace[k]);
            return (now, then, true);
        }
        if let Some(c) = COMPS.of(a) {
            let (now, then) = both(&|r, k| (r.learn[k] || r.school[k]) && r.comps >> c & 1 == 0);
            return (now, then, st.comp_left[c] == 1);
        }
        if let Some(c) = CITIES.of(a) {
            return (0, 0, st.city_left[c] == 1);
        }
        (0, 0, false)
    }

    /// The numbers of what `wanted` says.
    fn others(&self, st: &State, a: usize, out: &mut [f32]) {
        let (now, then, last) = self.wanted(st, a);
        out[WANTED] = now as f32 / 3.0;
        out[WANTED + 1] = then as f32 / 3.0;
        out[WANTED + 2] = last as u8 as f32;
    }

    /// The numbers of the next steps there are now and after the next income, and of their points; `known` if
    /// those in `now` are as before.
    #[inline(always)]
    fn doors(&self, after: u32, later: u32, now: &[i16; NEXT], next: &[i16; NEXT], known: bool, out: &mut [f32; STEPS]) {
        let [opens, closes] = change(self.steps, after, &self.now, now, 0, &mut out[DOORS..DOORS + NEXT]);
        let [soon, never] = change(self.then, later, &self.next, next, LATER.start, &mut out[DOORS + NEXT..POINTS]);
        // the points of those that are there are the same, if it is not a new one
        let best = if known && after == self.steps { self.best } else { best(after, now) };
        for (to, x) in out[POINTS..].iter_mut().zip([opens, closes, best, soon, never]) {
            *to = x as f32 / 5.0;
        }
    }

    /// The numbers of an action that has only exchanged goods of the player to move, who goes on: `b` is
    /// the position after it, `own` and `can` are as in `tell`, `out` is all zeros.
    pub(crate) fn tell_traded(&self, b: &State, own: &Blocks, can: u32, out: &mut [f32]) {
        let (me, new) = (self.me, &b.p[self.me]);
        let out: &mut [f32; STEPS] = out.try_into().unwrap();
        let paid = affords(b, me);
        let after = steps(b, me, self.able, &self.lands, can, paid & self.offer != 0);
        let later = then(b, me, self.able, &self.income);
        let (mut now, mut known) = (self.now, true);
        // a Workshop for another price, innovations of other classes
        if after & 1 == 1 && (self.steps & 1 == 0 || (can ^ self.can) >> 10 & 7 != 0) {
            now[0] = workshop(b, me, &self.plain[0], own, &self.lands, &self.jumps, can);
            known = false;
        }
        if after >> 8 & 1 == 1 && (self.steps >> 8 & 1 == 0 || paid != self.paid) {
            now[8] = self.plain[0].of[8] + prize(b, me, own, self.round, paid);
            known = false;
        }
        self.doors(after, later, &now, &self.next, known, out);
        // turns left, and the way to a city
        let t = turns_with(new, self.extra);
        let last = WANTED + 3;
        (out[last], out[last + 1], out[last + 2]) = ((t - self.turns) / 4.0, (t - self.most) / 4.0, self.city.0 / 3.0);
    }

    /// The numbers of the action `a`, which does on another hex what one before it
    /// did, of which `out` and `like` are. `own` and `lands` are those of `new`, but
    /// for the hex that is turned.
    pub(crate) fn tell_like(&self, st: &State, a: usize, own: &Blocks, lands: &[Mask; 3], like: &Turned, out: &mut [f32]) {
        let (mut steps, mut now) = (like.steps & !1, like.now);
        if self.able & 1 == 1 && land_for(lands, like.can) {
            steps |= 1;
            now[0] = workshop(st, self.me, &self.plain[0], own, lands, &self.jumps, like.can);
        }
        let [opens, closes] = change(self.steps, steps, &self.now, &now, 0, &mut out[DOORS..DOORS + NEXT]);
        for (to, x) in out[POINTS..].iter_mut().zip([opens, closes, best(steps, &now)]) {
            *to = x as f32 / 5.0;
        }
        self.others(st, a, out);
    }

    /// The numbers of the action `a` that turned `st` into `b`, all of `out`.
    /// `y` is the `yearly` after it, `lands` and `can` those of `acts`, `own` the
    /// groups, `kept` what is as it was. Returns what `tell_like` needs, if
    /// another hex with the same land makes little difference.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tell(&self, st: &State, b: &State, a: usize, y: &Goods, own: &Blocks, lands: &[Mask; 3], can: u32, kept: Kept, out: &mut [f32]) -> Option<Turned> {
        let (me, round) = (self.me, self.round);
        // free spades: the plain answer may leave some for a hex at home
        let mut did = b.did;
        let waits = b.open_tasks(self.me);
        let open = waits >> T_COMP & 1 == 1;
        let spades = match a {
            _ if a == A_POWER + PA_SPADE1 || a == A_SPECIAL + S_BONUS_SPADE || a == A_SPECIAL + S_DEUS => 1,
            _ if a == A_POWER + PA_SPADE2 || a == A_SPECIAL + S_PAL_SPADES => 2,
            _ if BOOKS.of(a) == Some(BA_SPADES) => 3,
            _ => 0,
        };
        if spades > 0 && did[EV_SPADE as usize] + did[EV_WORKSHOP as usize] > 0 {
            did[EV_SPADE as usize] = did[EV_SPADE as usize].max(spades);
        }
        // is it still the same round? What the last one to pass leaves is looked
        // at as if another one were still there
        let still = |b: &State| !b.over() && b.round == st.round && b.phase == st.phase;
        let mut same = still(b);
        let again = !same && st.phase == PH_ACTION && st.n_passed > 0;
        let last;
        let (b, y, own, waits) = if again {
            let mut c = st.clone();
            c.p[(me + 1) % st.n()].passed = false;
            c.n_passed -= 1;
            c.apply(a);
            settle(&mut c, me, st.round, &mut Vec::new());
            same = still(&c);
            last = (yearly(&c, me), Blocks::new(&c, me), c);
            if same {
                (&last.2, &last.0, &last.1, last.2.open_tasks(me))
            } else {
                (b, y, own, waits)
            }
        } else {
            (b, y, own, waits)
        };
        let (old, new) = (&st.p[me], &b.p[me]);
        // the same tiles, tracks, cities and buildings as before, in the same round
        let calm = kept.calm && b.city_left == st.city_left;
        let quiet = calm && !kept.moved;
        let out: &mut [f32; STEPS] = out.try_into().unwrap();
        let mut at = 0;
        let mut num = |x: f32| {
            out[at] = x;
            at += 1;
        };
        // what the tiles give for it: now, in the next round, in two, at best
        // a competency that is still to be chosen brings about two levels, as in `scores`
        if open {
            did[EV_LEVEL as usize] += 2;
        }
        // besides the tiles: competencies and Palaces every time, a bonus tile while it is at work
        let n = |e: u8| did[e as usize] as i16;
        let (sent, leaves) = ((A_SCHOLAR..A_POWER).contains(&a) as i16, new.passed && !old.passed);
        let always = 3 * n(EV_BORDER) * old.has_comp(CP_BORDER) as i16
            + 2 * n(EV_WORKSHOP) * old.palace_is(12) as i16
            + 3 * n(EV_GUILD) * old.palace_is(13) as i16
            + n(EV_LEVEL) * old.palace_is(18) as i16
            + 2 * sent * old.has_comp(CP_SEND) as i16
            // C14 may be taken just before the tile of the city
            + 4 * n(EV_CITY) * (old.has_comp(CP_FOUND) || COMPS.of(a) == Some(CP_FOUND)) as i16
            + if leaves { passing(b, me) } else { 0 };
        let tile = match old.bonus {
            RB_GUILD => 3 * n(EV_GUILD),
            RB_RIVER => 2 * (new.occ & !old.occ & b.kinds[WORKSHOP] & st.m().near_river).count_ones() as i16,
            RB_SEND => 2 * sent,
            _ if leaves => pass_points(st, me) - self.passing,
            _ => 0,
        };
        // what needs the tile cannot be done again without it
        let mut later = did;
        if old.bonus == RB_SCHOOL && (leaves || PASSES.has(a)) {
            later[EV_LEVEL as usize] = 0;
        }
        let lent = matches!(SPECIALS.of(a), Some(S_BONUS_SPADE | S_BONUS_BRIDGE | S_BONUS_LEVEL | S_BONUS_CHRONO));
        let mut gives = [0i16; 7];
        for r in round..=if lent { round } else { 6 } {
            gives[r - round] = given(st, r, if r > round { &later } else { &did }) + always + tile * (r == round + old.passed as usize) as i16;
        }
        num(gives[0] as f32 / 5.0);
        num(gives[1] as f32 / 5.0);
        num(gives[2] as f32 / 5.0);
        num(gives[1..].iter().fold(0, |a, &b| a.max(b)) as f32 / 5.0);
        // the rewards for science still to come
        let mut worth = 0.0;
        if new.sci != old.sci {
            let more = if old.faction == BLESSED { 3 } else { 0 };
            for r in round..=5 {
                let t = &ROUND_TILES[st.round_tiles[r - 1] as usize];
                worth += ((new.sci[t.disc] + more) / t.per) as f32 * reward(t.reward);
                worth -= ((old.sci[t.disc] + more) / t.per) as f32 * reward(t.reward);
            }
        }
        num(worth / 5.0);
        // what it brings every round, for all rounds to come; a bonus tile
        // brings it once, to who has passed with it
        let left = if same { self.left } else { 0.0 };
        // the lowest level may count for a pass
        if quiet && kept.income && (new.sci == old.sci || !new.has_comp(CP_LOWEST)) {
            (0..6).for_each(|_| num(0.0));
        } else {
            // all of them are whole numbers
            let (rounds, now) = (left as i32, regular(new, y));
            let lent = if rounds > 0 { goods_of(tile_goods(new)) } else { [0; 8] };
            let back = if rounds > 0 && old.passed { goods_of(tile_goods(old)) } else { [0; 8] };
            let v: [i32; 8] = std::array::from_fn(|i| (now[i] - self.regular[i]) as i32 * rounds + if new.passed { lent[i] as i32 } else { 0 } - back[i] as i32);
            (0..5).for_each(|i| num(v[i] as f32 / [10.0, 4.0, 3.0, 10.0, 3.0][i]));
            num((y.5 - self.income.5 + passing(b, me) - self.passing) as f32 * left / 10.0);
        }
        // the next steps it opens and closes, and what they score
        let (mut after, mut later) = (self.steps, self.then);
        let (mut now, mut next) = (self.now, self.next);
        let mut known = true;
        // those of an action that has ended hold here too, but not if it was looked at anew
        let can = if !same || new.old[0] == NONE && !again { can } else { free_flags(new) };
        if same {
            let lands = held(b, me, lands);
            let able = if quiet { self.able } else { able(b, me) };
            let offer = self.offer & !INNOVS.of(a).map_or(0, |i| self.single & 1 << st.innov_at[i]);
            let paid = affords(b, me);
            after = steps(b, me, able, &lands, can, paid & offer != 0);
            later = then(b, me, able, y);
            let found;
            let plain = if calm && b.count_kind(me, SCHOOL) == self.schools {
                &self.plain
            } else {
                found = [plain(b, me, round), if round < 6 { plain(b, me, round + 1) } else { Plain::default() }];
                &found
            };
            known = quiet;
            if !quiet {
                (now, next) = (plain[0].with(own), plain[1].with(own));
            }
            let level = new.sci == old.sci;
            if !(quiet && level && b.slots == st.slots && new.keys == old.keys) {
                now[7] = plain[0].of[7] + climb(b, me, plain[0].level);
                known = false;
            }
            // a Workshop on the same places for the same price, an innovation from the same display with the same books
            let shop = quiet && kept.places && self.steps & 1 == 1 && lands == self.lands && (can ^ self.can) >> 10 & 7 == 0;
            if !shop && after & 1 == 1 {
                now[0] = workshop(b, me, &plain[0], own, &lands, &if kept.places { self.jumps } else { leaps(b, me) }, can);
                known = false;
            }
            let tile = quiet && level && self.steps >> 8 & 1 == 1 && paid == self.paid && b.innov_at == st.innov_at;
            if !tile && after >> 8 & 1 == 1 {
                now[8] = plain[0].of[8] + prize(b, me, own, round, paid);
                known = false;
            }
        }
        debug_assert_eq!(at, DOORS);
        self.doors(after, later, &now, &next, known, out);
        self.others(st, a, out);
        at = WANTED + 3;
        let mut num = |x: f32| {
            out[at] = x;
            at += 1;
        };
        // turns left
        let used_up = !((quiet || calm && self.anywhere) && new.used == old.used);
        let extra = if used_up && same && !new.passed { extra(b, me) } else { self.extra };
        let t = if same { turns_with(new, extra) } else { self.turns };
        num((t - self.turns) / 4.0);
        let others = || (0..st.n()).filter(|&q| q != me && !st.p[q].passed).map(|q| turns(b, q)).fold(0.0, f32::max);
        let most = if same && !kept.idle { others() } else { self.most };
        debug_assert!(!same || most == others());
        num((t - most) / 4.0);
        // the way to a city
        let moved = kept.moved || new.palace_on != old.palace_on || new.innov != old.innov;
        let (far, close) = if same && moved { way(b, me, own) } else { self.city };
        // a city that is founded is the end of the way, not a longer one to the next
        // a tile that is chosen here belongs to a city that is there already
        let asked = self.cities;
        let done = b.city != st.city && (new.city_count() > old.city_count() + asked || asked == 0 && waits >> T_CITY & 1 == 1);
        num(far / 3.0);
        num(if done { self.city.0 } else { self.city.0 - far });
        num(close + done as u8 as f32 - self.city.1);
        // what can be used once a round
        num(if same && used_up { (used(b, me) as f32 - self.uses as f32) / 6.0 } else { 0.0 });
        debug_assert_eq!(at, STEPS);
        (quiet && kept.places && !new.passed).then_some(Turned { steps: after, now, can })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acts::{consequences, encode_full, lands, settle, tell_here, ANEW, MOVES, NFULL, NMOVES, NUMS, SHOWN, TIME_AT, TOLD};
    use crate::stand::city;
    use crate::relate::{NROW, TIME_FROM, XFLAT, XPLAYER};
    use crate::rng::Rng;

    /// Random games: `each(position, its legal actions)`.
    fn games(seed: u64, n: u64, mut each: impl FnMut(&State, &[u16], &mut Rng)) {
        let mut rng = Rng::new(seed);
        let mut legal = Vec::new();
        for g in 0..n {
            let cfg = Config { players: 2 + (g % 4) as u8, draft: (g / 4 % 5) as u8, map: (g / 20 % 2) as u8, exp: (g % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            while !st.over() {
                st.legal(&mut legal);
                if st.top().kind == T_MAIN && rng.below(6) == 0 {
                    // some goods from nowhere, or random players never get far
                    let who = st.to_move();
                    let p = &mut st.p[who];
                    p.coins += 5;
                    p.tools += 3;
                    p.books[rng.below(4)] += 2;
                    p.gain_scholars(1);
                    st.legal(&mut legal);
                }
                each(&st, &legal, &mut rng);
                let busy: Vec<u16> = legal.iter().copied().filter(|&a| !is_pass(a as usize) && !is_conversion(a as usize)).collect();
                let from = if busy.is_empty() || rng.below(25) == 0 { &legal } else { &busy };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
    }

    /// Whoever was taught with version 2 is shown what it knows and nothing in
    /// the new places; in the newest version every one of these is used.
    #[test]
    fn only_the_newest_version_tells_more() {
        let (mut two, mut three) = (vec![0u16; NFULL], vec![0u16; NFULL]);
        let players = NROW - XFLAT;
        let new = |i: usize| match i {
            _ if i >= NROW => (TIME_AT..SHOWN).contains(&((i - NROW) / MOVES)).then(|| TIME + (i - NROW) / MOVES - TIME_AT),
            _ if (players..players + MAXP * XPLAYER).contains(&i) => ((i - players) % XPLAYER).checked_sub(TIME_FROM),
            _ => None,
        };
        let place: Vec<Option<usize>> = (0..NFULL).map(new).collect();
        assert_eq!(place.iter().flatten().count(), MAXP * TIME + MOVES * STEPS);
        let mut used = [0u32; TIME + STEPS];
        let mut k = 0;
        games(31, 150, |st, legal, _| {
            k += 1;
            if k % 5 != 0 {
                return;
            }
            tell_here(2);
            encode_full(st, legal, legal.iter().copied(), &mut two);
            tell_here(TOLD);
            encode_full(st, legal, legal.iter().copied(), &mut three);
            for ((a, b), p) in two.iter().zip(&three).zip(&place) {
                match p {
                    None => assert_eq!(a, b),
                    Some(p) => {
                        assert_eq!(*a, 0);
                        let x = crate::encode::unhalf(*b);
                        assert!(x.is_finite() && x.abs() < 60.0, "number {p} is {x}");
                        used[*p] += (*b != 0) as u32;
                    }
                }
            }
        });
        tell_here(-1);
        let never: Vec<usize> = (0..used.len()).filter(|&i| used[i] == 0).collect();
        assert!(never.is_empty(), "never used: {never:?}");
    }

    /// What is taken over from before an action is what comes out if all is worked out anew.
    #[test]
    fn what_is_kept_has_not_changed() {
        let (mut kept, mut anew) = (vec![0u16; NMOVES], vec![0u16; NMOVES]);
        let mut seen = 0;
        games(38, 120, |st, legal, rng| {
            tell_here([1, 2, 4, TOLD, TOLD][rng.below(5)]);
            consequences(st, legal.iter().copied(), &mut kept);
            ANEW.set(true);
            consequences(st, legal.iter().copied(), &mut anew);
            ANEW.set(false);
            tell_here(-1);
            for (i, &a) in legal.iter().enumerate().take(MOVES) {
                let of = |out: &[u16], k: usize| crate::encode::unhalf(out[k * MOVES + i]);
                let other = (0..NUMS).find(|&k| kept[k * MOVES + i] != anew[k * MOVES + i]);
                assert!(other.is_none(), "{}: number {other:?} is {:?}", crate::trace::describe(st, a as usize), other.map(|k| (of(&kept, k), of(&anew, k))));
                seen += 1;
            }
        });
        assert!(seen > 300_000, "{seen}");
    }

    /// What an action would score in another round is what it does score when
    /// that round's tile lies in this one's place.
    #[test]
    fn other_rounds_pay_what_is_said() {
        let (mut seen, mut paid) = (0, 0);
        let (mut plain, mut there) = (Vec::new(), Vec::new());
        games(32, 60, |st, legal, rng| {
            if st.phase != PH_ACTION || st.round > 5 {
                return;
            }
            let (r, me) = (st.round as usize, st.to_move());
            let other = r + 1 + rng.below(6 - r);
            let mut then = st.clone();
            then.round_tiles[r - 1] = st.round_tiles[other - 1];
            then.legal(&mut there);
            for &a in legal {
                if !there.contains(&a) {
                    // paid for with goods that the points of this tile bring
                    assert_eq!(st.p[me].faction, FUTURISTS);
                    continue;
                }
                let go = |st: &State, plain: &mut Vec<u16>| {
                    let mut b = st.clone();
                    b.did = [0; EVENTS];
                    b.apply(a as usize);
                    settle(&mut b, me, st.round, plain);
                    b
                };
                let (b, c) = (go(st, &mut plain), go(&then, &mut plain));
                if b.did != c.did || b.round != st.round || b.phase != st.phase {
                    continue;
                }
                let gives = |r: usize| {
                    let t = &ROUND_TILES[st.round_tiles[r - 1] as usize];
                    t.vp * b.did[t.event as usize] as i16
                };
                // levels go where the tile wants them, and competency C12 pays for the lowest one at the pass
                let vp = |s: &State| {
                    let p = &s.p[me];
                    p.vp - if p.passed && p.has_comp(CP_LOWEST) { *p.sci.iter().min().unwrap() as i16 } else { 0 }
                };
                assert_eq!(vp(&c) - vp(&b), gives(other) - gives(r), "{} in {r} and {other}", crate::trace::describe(st, a as usize));
                let f = FINAL_TILES[st.final_tile as usize];
                assert_eq!(given(st, other, &b.did), gives(other) + if other == 6 { f.1 * b.did[f.0 as usize] as i16 } else { 0 });
                seen += 1;
                paid += (gives(other) != 0) as u32;
            }
        });
        assert!(seen > 30_000 && paid > 1_000, "{seen} {paid}");
    }

    /// The next steps, and what others are said to be able to take, are what the
    /// rules allow a player whose turn it is.
    #[test]
    fn what_can_be_taken_is_legal() {
        let mut met = [0u32; NEXT];
        let (mut hexes, mut still, mut kept) = (0, 0, 0);
        games(33, 150, |st, legal, _| {
            if st.top().kind != T_MAIN {
                return;
            }
            let me = st.to_move();
            let p = &st.p[me];
            let is = |f: &dyn Fn(usize) -> bool| legal.iter().any(|&a| f(a as usize));
            let plane = |k: usize| is(&|a| a < G0 && a / N == k);
            let paid = st.innov_at.iter().any(|&c| c != NONE && affords(st, me) >> c & 1 == 1);
            let v = steps(st, me, able(st, me), &lands(st, me), free_flags(p), paid);
            let want = [
                plane(H_TB),
                plane(H_GUILD),
                plane(H_SCHOOL),
                plane(H_PALACE),
                plane(H_UNIV),
                is(&|a| a == A_SAIL),
                is(&|a| a == A_TERRA),
                is(&|a| (A_SCHOLAR..A_POWER).contains(&a)),
                is(&|a| INNOVS.has(a)),
            ];
            for i in 0..NEXT {
                let said = v >> i & 1 == 1;
                // three spades at once are not looked at, tunnels and flights cost extra
                let near_enough = i == 0 && (!said || p.faction == MOLES || p.palace_is(9));
                assert!(said == want[i] || near_enough, "step {i} of {me}: {said}");
                met[i] += said as u32;
            }
            // with no income at all, later is now
            if st.round < 6 {
                let t = &ROUND_TILES[st.round_tiles[st.round as usize - 1] as usize];
                let (c, w, s, m, b) = tile_goods(p);
                if p.faction != PSYCHICS && (p.sci[t.disc] + 3 < t.per || matches!(t.reward, RW_BOOK | RW_SPADE)) {
                    let few = LATER.fold(0, |a, i| a | 1u32 << i);
                    assert_eq!(then(st, me, able(st, me), &(c, w, s, m, b, 0)), v & few);
                    still += 1;
                }
            }
            if p.faction == PSYCHICS && p.used >> S_PSYCH & 1 == 0 {
                // their own power comes first, and is not in what is legal yet
                return;
            }
            // other tests set the version for the whole program while this one runs
            tell_here(4);
            let r = rival(st, me);
            // points of the spades can bring the Futurists goods for the Workshop
            let extra = p.faction == LIZARDS || p.faction == FUTURISTS;
            for a in legal.iter().map(|&a| a as usize) {
                if a < G0 && a / N == H_TB && !extra {
                    assert!(r.hexes[0] >> (a % N) & 1 == 1);
                }
            }
            // with free spades, a tunnel or a flight it takes another action first
            let dig = is(&|a| a == A_POWER + PA_SPADE1 || a == A_POWER + PA_SPADE2 || a == A_SPECIAL + S_BONUS_SPADE || a == A_SPECIAL + S_DEUS || a == A_SPECIAL + S_PAL_SPADES)
                || is(&|a| matches!(BOOKS.of(a), Some(BA_SPADES | BA_HOME)) || a == A_TUNNEL || a == A_FLIGHT)
                || is(&|a| INNOVS.of(a).is_some_and(|i| (IN_WORKSHOP..=IN_MONUMENT).contains(&i)));
            for x in Bits(r.hexes[0]) {
                assert!(dig || legal.contains(&((H_TB * N + x) as u16)));
                hexes += !dig as u32;
            }
            assert_eq!(r.learn[0], want[2] || want[4]);
            assert_eq!(r.palace[0], want[3] && p.palace == 0);
            assert_eq!(r.man[0], want[7]);
            for k in (0..6).filter(|&k| st.used_power >> k & 1 == 0) {
                assert_eq!(r.power[0] >= POWER_COST[k] as i16, legal.contains(&((A_POWER + k) as u16)));
            }
            for k in st.book_actions.iter().map(|&k| k as usize).filter(|&k| st.used_book >> k & 1 == 0) {
                assert_eq!(r.reads[0] >> k & 1 == 1, legal.contains(&(BOOKS.act(k) as u16)));
            }
            for i in (0..XINNOV).filter(|&i| st.innov_at[i] != NONE) {
                assert_eq!(r.tiles[0] >> st.innov_at[i] & 1 == 1, legal.contains(&(INNOVS.act(i) as u16)));
            }
            // from version 5 on also what the action of the projection card can hold
            let [plain, more] = [4, TOLD].map(|v| {
                tell_here(v);
                rival(st, me).hexes[0]
            });
            tell_here(-1);
            if p.locks == 0 {
                let put = legal.contains(&(SPECIALS.act(S_BONUS_CHRONO) as u16));
                assert_eq!(more, plain | if put { st.chrono_spots(me) } else { 0 });
                kept += (more & !plain).count_ones();
            }
            // more goods never close a door, but a bonus tile goes back
            assert!(st.round < 6 || r.hexes[1] == 0);
            assert!(st.round > 5 || p.bonus == RB_SPADE || r.hexes[0] & !r.hexes[1] == 0);
        });
        assert!(met.iter().all(|&x| x > 200) && hexes > 5_000 && still > 500 && kept > 100, "{met:?} {hexes} {still} {kept}");
    }

    /// What the next steps are said to score is what they do score.
    #[test]
    fn next_steps_pay_what_is_said() {
        let mut met = [0u32; NEXT];
        let mut worth = [0u32; NEXT];
        games(35, 200, |st, legal, _| {
            if st.top().kind != T_MAIN || st.p[st.to_move()].faction == FUTURISTS {
                return;
            }
            let me = st.to_move();
            let (p, round) = (&st.p[me], st.round as usize);
            // who can still use something once a round has a turn left
            let once = legal.iter().any(|&a| SPECIALS.of(a as usize).is_some_and(|s| s != S_PSYCH && s != S_MOLE_BRIDGE));
            assert!(!once || p.locks > 0 || turns(st, me) >= 1.0, "{p:?}");
            let (land, can) = (lands(st, me), free_flags(p));
            let own = Blocks::new(st, me);
            let plain = plain(st, me, round);
            let mut said = plain.with(&own);
            said[WORKSHOP] = workshop(st, me, &plain, &own, &land, &leaps(st, me), can);
            let at_pass = |st: &State| crate::relate::pass_points(st, me) - st.p[me].has_comp(CP_LOWEST) as i16 * *st.p[me].sci.iter().min().unwrap() as i16;
            let mut most = [None::<i16>; NEXT];
            let mut more = [false; NEXT];
            for &a in legal {
                let a = a as usize;
                let i = match a {
                    _ if a < G0 => match a / N {
                        H_TB => WORKSHOP,
                        H_GUILD => GUILD,
                        H_PALACE => 3,
                        _ => continue,
                    },
                    _ if a == A_SAIL => 5,
                    _ if a == A_TERRA => 6,
                    _ => continue,
                };
                let mut b = st.clone();
                b.apply(a);
                if b.city != st.city || b.p[me].sci != p.sci {
                    // points of its own, or a choice that is still open
                    more[i] = true;
                    continue;
                }
                let gain = b.p[me].vp - p.vp + if a < G0 { at_pass(&b) - at_pass(st) } else { 0 };
                most[i] = Some(most[i].map_or(gain, |m| m.max(gain)));
            }
            for i in 0..NEXT {
                let Some(gain) = most[i] else { continue };
                // so do a tunnel and a flight; three spades at once are not looked at
                let extra = i == WORKSHOP && (p.faction == MOLES || p.palace_is(9) || can >> 13 & 1 == 1)
                    // and Palaces that give a city tile, sailing and the like
                    || i == 3 && matches!(p.palace, 0 | 5 | 8 | 10 | 11 | 14 | 15 | 16 | 20);
                assert!(gain == said[i] || extra || more[i] && gain < said[i], "step {i}: {gain}, said {} in round {round} by {p:?}", said[i]);
                met[i] += 1;
                worth[i] += (gain > 0) as u32;
            }
        });
        for i in [WORKSHOP, GUILD, 3, 5, 6] {
            assert!(met[i] > 300 && worth[i] > 50, "{met:?} {worth:?}");
        }
    }

    /// A bonus tile goes back at the next pass: its goods come once.
    #[test]
    fn bonus_tiles_pay_once() {
        let mut out = vec![0u16; NMOVES];
        let (mut met, mut plain) = (0, Vec::new());
        games(36, 60, |st, legal, _| {
            if st.top().kind != T_MAIN || st.round > 5 {
                return;
            }
            tell_here(TOLD);
            consequences(st, legal.iter().copied(), &mut out);
            tell_here(-1);
            for (i, &a) in legal.iter().enumerate().take(MOVES) {
                let Some(k) = PASSES.of(a as usize) else { continue };
                let (mut b, me) = (st.clone(), st.to_move());
                b.apply(a as usize);
                settle(&mut b, me, st.round, &mut plain);
                if b.round != st.round || b.p[me].sci != st.p[me].sci || b.p[me].comps != st.p[me].comps {
                    continue; // levels can bring power every round
                }
                let t = BONUS_INCOME[k];
                let want = [t.0 as f32 / 10.0, t.1 as f32 / 4.0, t.2 as f32 / 3.0, t.3 as f32 / 10.0, t.4 as f32 / 3.0];
                for (j, want) in want.into_iter().enumerate() {
                    let told = crate::encode::unhalf(out[(TIME_AT + 5 + j) * MOVES + i]);
                    assert!((told - want).abs() < 1e-3, "goods {j} of tile {k} in round {}: {told}, not {want}", st.round);
                }
                met += 1;
            }
        });
        assert!(met > 2_000, "{met}");
    }

    /// Founding a city is the end of the way to it, and one step before it the
    /// way is told as one step.
    #[test]
    fn a_city_is_the_end_of_the_way() {
        let mut out = vec![0u16; NMOVES];
        let (mut founded, mut joined) = (0, 0);
        games(37, 120, |st, legal, _| {
            if st.top().kind != T_MAIN {
                return;
            }
            let me = st.to_move();
            tell_here(TOLD);
            consequences(st, legal.iter().copied(), &mut out);
            tell_here(-1);
            for (i, &a) in legal.iter().enumerate().take(MOVES).filter(|x| (*x.1 as usize) < G0) {
                let mut b = st.clone();
                b.apply(a as usize);
                if b.city == st.city || !b.groups(me).iter().any(|&g| g & b.city != 0 && g & st.city == 0) {
                    continue;
                }
                let told = |k: usize| crate::encode::unhalf(out[(TIME_AT + k) * MOVES + i]);
                let far = city(st, me).0;
                assert!((told(36) - far).abs() < 1e-2, "{} of {far}: {}", told(36), crate::trace::describe(st, a as usize));
                founded += 1;
                // upgrades found cities with two powers at once, a Workshop never
                if (a as usize) / N == H_TB && st.groups(me).iter().filter(|&&g| expand(g) >> (a as usize % N) & 1 == 1).count() > 1 {
                    assert_eq!(far, 1.0, "{}", crate::trace::describe(st, a as usize));
                    joined += 1;
                }
            }
        });
        assert!(founded > 300 && joined > 20, "{founded} {joined}");
    }

    /// Passing gives up every step of this round, and an income pays for later ones.
    #[test]
    fn passing_closes_the_round() {
        let mut out = vec![0u16; NMOVES];
        let (mut closed, mut soon, mut ends) = (0, 0, 0);
        games(34, 60, |st, legal, _| {
            if st.top().kind != T_MAIN || st.round > 5 {
                return;
            }
            tell_here(TOLD);
            consequences(st, legal.iter().copied(), &mut out);
            tell_here(-1);
            for (i, &a) in legal.iter().enumerate().take(MOVES).filter(|x| is_pass(*x.1 as usize)) {
                let mut b = st.clone();
                b.apply(a as usize);
                // the last one to pass ends the round, which changes nothing here
                ends += (b.over() || b.round != st.round) as u32;
                let told = |k: usize| crate::encode::unhalf(out[(TIME_AT + k) * MOVES + i]);
                (0..NEXT).for_each(|k| assert!(told(11 + k) <= 0.0));
                assert_eq!(told(27), 0.0, "nothing is left to score this round");
                closed += (0..NEXT).any(|k| told(11 + k) < 0.0) as u32;
                soon += (0..5).any(|k| told(20 + k) > 0.0) as u32;
            }
        });
        assert!(closed > 500 && soon > 20 && ends > 100, "{closed} {soon} {ends}");
    }

    /// C14 may be taken before the tile of the city it founds: its 4 points count for that city.
    #[test]
    fn c14_before_the_city_tile_counts_for_that_city() {
        let (mut out, mut plain, mut asked) = (vec![0u16; NMOVES], Vec::new(), 0);
        games(777, 400, |st, legal, _| {
            let a = COMPS.act(CP_FOUND);
            let Some(i) = legal.iter().position(|&x| x as usize == a).filter(|_| st.top().kind == T_CITY && st.round < 6) else { return };
            asked += 1;
            let me = st.to_move();
            tell_here(TOLD);
            consequences(st, legal.iter().copied(), &mut out);
            tell_here(-1);
            let mut b = st.clone();
            b.did = [0; EVENTS];
            b.apply(a);
            settle(&mut b, me, st.round, &mut plain);
            // the tile of the round, Palace 18 for levels, and C14 itself
            let paid = given(st, st.round as usize, &b.did) + b.did[EV_LEVEL as usize] as i16 * st.p[me].palace_is(18) as i16 + 4 * b.did[EV_CITY as usize] as i16;
            let told = crate::encode::unhalf(out[TIME_AT * MOVES + i]) * 5.0;
            assert!((told - paid as f32).abs() < 0.1, "round {}: told {told}, paid {paid}", st.round);
            assert_eq!(crate::after::class(st, a as u16), Some(crate::after::class_of("competency C14")));
        });
        assert!(asked > 5, "asked only {asked} times");
    }
}
