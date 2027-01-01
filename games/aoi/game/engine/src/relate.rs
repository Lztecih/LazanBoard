//! What the rules say for certain about a position, worked out for the network.
//!
//! The network is shown the position itself by `encode`. What follows from it
//! by counting, comparing or looking along several hexes it would have to
//! learn from games, separately for every seat and every hex. These inputs come
//! after those of `encode`, which stay as they are:
//!   * hex planes: the legal actions, how far a building would extend the own
//!     area, which upgrades, bridges and buildings found a city, how cheaply
//!     the others can take a hex;
//!   * per player: points for science and area if the game ended now, what a
//!     few more levels or hexes would change, what the others can take away,
//!     what can be paid for;
//!   * the legal actions off the map.

use crate::acts::{leaps, power_flags, tiles_ahead, told};
use crate::ahead::{time_parts, TIME};
use crate::data::*;
use crate::encode::*;
use crate::hex::*;
use crate::more::{more_parts, BASE_PLAYER, BIG_FLAG, SHARED, YPLANE, YPLAYER};
use crate::state::*;

/// Hex planes written here; those of `more.rs` follow.
const HERE: usize = PLANES + 9;
/// Hex planes and flat numbers after those of `encode`. In the blocks of the
/// players and at the end of the legal actions there is what the expansion
/// brought; the numbers of `ahead.rs` end those of each player.
pub const XPLANE: usize = HERE + YPLANE;
pub const XPLAYER: usize = TIME_FROM + TIME;
pub const TIME_FROM: usize = BASE_PLAYER + YPLAYER;
pub const XFLAT: usize = MAXP * XPLAYER + NGLOBAL + PLANES;
/// Where the flat numbers of this module begin: after those of `encode` and the
/// shared ones of `more.rs`.
pub const FIRST: usize = NFLAT + SHARED;
/// A whole row: the inputs of `encode`, then these.
pub const NROW: usize = (NPLANE + XPLANE) * CELLS + FIRST + XFLAT;

/// Points for the place of `x` among `others`, as in `shares`.
#[inline]
pub fn place(x: u8, others: &[u8], points: &[i16; 3]) -> i16 {
    if x == 0 {
        return 0;
    }
    let (mut above, mut same) = (0, 1);
    for &y in others {
        above += (y > x) as usize;
        same += (y == x) as usize;
    }
    let mut sum = 0;
    for i in above..(above + same).min(3) {
        sum += points[i];
    }
    sum / same as i16
}

pub const SCIENCE: [i16; 3] = [8, 4, 2];
pub const AREA: [i16; 3] = [18, 12, 6];

/// Level of a player after up to `k` more steps in a discipline: keys, and the
/// top level that only one player reaches, are taken into account.
#[inline]
pub fn after_steps(st: &State, q: usize, d: usize, k: u8) -> u8 {
    let p = &st.p[q];
    let mut l = p.sci[d];
    for _ in 0..k {
        if l == 12 || (l == 7 && p.keys == 0) || (l == 11 && st.top12[d] != NONE) {
            break;
        }
        l += 1;
    }
    l
}

/// Points for passing now, without those of the tiles that bring levels.
pub fn pass_points(st: &State, q: usize) -> i16 {
    let p = &st.p[q];
    if p.passed {
        return 0;
    }
    let mut v = 0;
    if p.palace_is(7) {
        v += 3 * st.count_kind(q, SCHOOL) as i16;
    }
    if p.has_innov(IN_TRADE) {
        v += 2 * st.count_kind(q, GUILD) as i16;
    }
    if p.has_comp(CP_CITY) {
        v += 2 * p.city_count() as i16;
    }
    if p.has_comp(CP_LOWEST) {
        v += *p.sci.iter().min().unwrap() as i16;
    }
    if p.palace_is(19) {
        v += 3 * p.city_count() as i16;
    }
    v + match p.bonus {
        RB_BIG => 4 * (st.count_kind(q, UNIVERSITY) + st.count_kind(q, PALACE)) as i16,
        RB_BRIDGES => 3 * p.bridges as i16,
        RB_WORKSHOPS => st.count_kind(q, WORKSHOP) as i16,
        _ => 0,
    }
}

/// What the projections still on the map cost at the end.
#[inline]
pub fn left_behind(st: &State, q: usize) -> i16 {
    -5 * st.p[q].chrono.count_ones() as i16
}

/// Hexes where one more Workshop would found a city for player `q`.
fn founding(st: &State, q: usize, groups: &[Group], empty: Mask) -> Mask {
    let value = if st.p[q].palace_is(8) { 6 } else { 7 };
    // not beside a city, and beside groups that are strong enough together
    let (mut closed, mut near, mut power) = (0, 0, 0);
    for g in groups {
        if g.city {
            closed |= g.by;
        } else {
            near |= g.by;
            power += g.power;
        }
    }
    let empty = empty & near & !closed;
    let mut out = 0;
    if st.p[q].has_innov(IN_PONTE) {
        // bridges count, also those that have ended at an empty hex so far
        for x in Bits(empty) {
            let (mut old, mut count, mut need) = (0, 0, 4);
            for g in groups.iter().filter(|g| g.by >> x & 1 == 1) {
                (old, count, need) = (old | g.at, count + g.count, need.min(g.need));
            }
            if count + 1 >= need && st.power_sum(old) + 1 + st.bridge_power(q, old | bit(x)) >= value {
                out |= bit(x);
            }
        }
        return out;
    }
    if power + 1 < value {
        return 0;
    }
    let enough = |count: u8, power: u8, need: u8| count + 1 >= need && power + 1 >= value;
    // each group on its own, then together with one or two of those after it that meet there
    let mut first = groups.iter().filter(|g| !g.city).take(18);
    while let Some(a) = first.next() {
        if enough(a.count, a.power, a.need) {
            out |= a.by;
            continue;
        }
        let mut second = first.clone();
        while let Some(b) = second.next() {
            let two = a.by & b.by;
            let (count, power, need) = (a.count + b.count, a.power + b.power, a.need.min(b.need));
            if two == 0 {
                continue;
            }
            if enough(count, power, need) {
                out |= two;
                continue;
            }
            for c in second.clone() {
                if enough(count + c.count, power + c.power, need.min(c.need)) {
                    out |= two & c.by;
                }
            }
        }
    }
    out & empty
}

/// The highest level a player can still climb to in a discipline, as in `after_steps`.
#[inline]
fn climbs_to(st: &State, p: &Player, d: usize) -> u32 {
    if p.sci[d] <= 7 && p.keys == 0 {
        7
    } else if st.top12[d] == NONE {
        12
    } else {
        p.sci[d].max(11) as u32
    }
}

/// Points by how many are above, and how many share the place, as in `place`.
const fn places(points: [i16; 3]) -> [[i16; 16]; 16] {
    let mut t = [[0; 16]; 16];
    let mut above = 0;
    while above < 3 {
        let mut same = 1;
        while same < 16 {
            let (mut sum, mut i) = (0, above);
            while i < 3 && i < above + same {
                sum += points[i];
                i += 1;
            }
            t[above][same] = sum / same as i16;
            same += 1;
        }
        above += 1;
    }
    t
}
static SCIENCE_AT: [[i16; 16]; 16] = places(SCIENCE);
static AREA_AT: [[i16; 16]; 16] = places(AREA);

/// What a move of another player can do to a level: it ends there, passes it or starts there.
const ENDS: usize = 1;
const PASSES: usize = 2;
const LEAVES: usize = 4;

/// Points for science a player can lose by one move of another, by how many are above, how many
/// share the place, and what the others can do.
static LOST: [[[i16; 8]; 8]; 16] = {
    let mut t = [[[0; 8]; 8]; 16];
    let at = places(SCIENCE);
    let mut i = 0;
    while i < 15 * 7 * 8 {
        let (above, same, moves) = (i / 56, i / 8 % 7, i % 8);
        let mut worst = at[above][same];
        if moves & ENDS != 0 && at[above][same + 1] < worst {
            worst = at[above][same + 1];
        }
        if moves & PASSES != 0 && at[above + 1][same] < worst {
            worst = at[above + 1][same];
        }
        if moves & LEAVES != 0 && same > 1 && at[above + 1][same - 1] < worst {
            worst = at[above + 1][same - 1];
        }
        t[above][same][moves] = at[above][same] - worst;
        i += 1;
    }
    t
};

/// Sizes of areas, a byte for each and 0 for nobody. All are below 100: there is less land.
#[derive(Clone, Copy)]
struct Sizes(u64);

impl Sizes {
    const EACH: u64 = 0x0101_0101_0101_0101;

    /// How many are at least `x`.
    #[inline(always)]
    fn from(self, x: u8) -> usize {
        // the highest bit of a byte stays if nothing has to be borrowed from it
        let high = 0x80 * Self::EACH;
        let yes = ((self.0 | high) - x as u64 * Self::EACH) & high;
        ((yes >> 7).wrapping_mul(Self::EACH) >> 56) as usize
    }
    /// Points for an area of `x` among these, as in `place`.
    #[inline(always)]
    fn points(self, x: u8) -> i16 {
        let (from, above) = (self.from(x), self.from(x + 1));
        if x == 0 { 0 } else { AREA_AT[above & 7][1 + from - above & 15] }
    }
}

/// What a player has for a cost, conversions included.
struct Purse {
    tools: i16,
    coins: i16,
    power: i16,
    /// Scholars and tools that can be converted.
    scholars: i16,
    spare: i16,
}

impl Purse {
    /// `keep` scholars, which the player has, are asked for besides.
    #[inline(always)]
    fn of(p: &Player, keep: i16) -> Purse {
        let old = p.old.map(|x| x as i16);
        Purse {
            tools: p.tools,
            coins: p.coins,
            power: p.power_cap().min(old[0]),
            scholars: (p.scholars as i16 - keep).min(old[1]),
            spare: old[2],
        }
    }
    /// `Player::can_pay` without trying: as many tools as possible come from scholars, the
    /// others cost 3 power each; the coins take what power is left, and spare tools.
    #[inline(always)]
    fn pays(&self, tools: i16, coins: i16) -> bool {
        let missing = (tools - self.tools).max(0) - self.scholars;
        let spare = (self.tools - tools).max(0).min(self.spare);
        (coins - self.coins).max(0) + 3 * missing.max(0) <= self.power + spare
    }
}

/// Numbers about science that start the block of a player.
const SCIENCE_NUMS: usize = 28;

/// For every discipline the points now, what 1, 2, 3 and 5 levels more bring, and what is lost
/// when another player makes 1 or 3. Returns the points of each player for all four together.
fn science_parts(st: &State, b: &Board, out: &mut [u16]) -> [i16; MAXP] {
    let n = st.n();
    let players: [&Player; MAXP] = b.slot.map(|q| &st.p[q.min(MAXP - 1)]);
    // who has passed in the last round makes no move any more
    let done = players.map(|p| p.passed && st.round >= 6);
    let mut sum = [0; MAXP];
    for d in 0..4 {
        let all = &b.levels[d];
        // points for one more who comes to a level
        let comes: [i16; 16] = std::array::from_fn(|l| {
            let (above, same) = all.at(l as u8);
            SCIENCE_AT[above][(same + 1) & 15]
        });
        // levels where a move of 1 or 3 can end, those 3 can pass, and how many can leave each
        let (mut end, mut pass, mut leave) = ([0u32; 2], 0u32, 0u64);
        let mut top = [0; MAXP];
        for j in 0..n {
            let l = players[j].sci[d] as u32;
            top[j] = climbs_to(st, players[j], d);
            if top[j] > l && !done[j] {
                let far = 1 << (l + 3).min(top[j]);
                end[0] |= 2 << l;
                end[1] |= far;
                pass |= far - (2 << l);
                leave += 1 << (4 * l);
            }
        }
        for k in 0..n {
            let l = players[k].sci[d] as u32;
            let (above, same) = all.at(l as u8);
            let now = SCIENCE_AT[above][same];
            sum[k] += now;
            let mut f = Out { v: &mut out[k * XPLAYER + 7 * d..][..7], at: 0 };
            f.num(now as f32 / 8.0);
            for s in [1, 2, 3, 5] {
                let to = (l + s).min(top[k]);
                f.num((if to > l { comes[to as usize & 15] - now } else { 0 }) as f32 / 4.0);
            }
            // what the others can do here; the own move does not count
            let own = (top[k] > l && !done[k]) as u64;
            let leaves = if (leave >> (4 * l) & 15) > own { LEAVES } else { 0 };
            for (end, pass) in [(end[0], 0), (end[1], pass)] {
                let how = leaves | (pass >> l & 1) as usize * PASSES | (end >> l & 1) as usize * ENDS;
                f.num(LOST[above][same & 7][how] as f32 / 4.0);
            }
        }
    }
    sum
}

struct Out<'a> {
    v: &'a mut [u16],
    at: usize,
}

impl Out<'_> {
    #[inline(always)]
    fn num(&mut self, x: f32) {
        self.v[self.at] = half(x);
        self.at += 1;
    }
    #[inline(always)]
    fn flag(&mut self, b: bool) {
        self.v[self.at] = b as u16 * 0x3C00;
        self.at += 1;
    }
}

/// A whole row: planes of `encode`, planes of `relate`, flat numbers of both.
pub fn encode_all(st: &State, legal: &[u16], row: &mut [u16]) {
    assert_eq!(row.len(), NROW);
    let (planes, flat) = row.split_at_mut((NPLANE + XPLANE) * CELLS);
    let (a, b) = planes.split_at_mut(NPLANE * CELLS);
    let (b, new) = b.split_at_mut(HERE * CELLS);
    let (c, rest) = flat.split_at_mut(NFLAT);
    let (shared, d) = rest.split_at_mut(SHARED);
    Board::with(st, |board| {
        encode_parts(st, board, a, c);
        relate_parts(st, board, legal, b, d);
        let players = &mut d[..MAXP * XPLAYER];
        more_parts(st, board, new, shared, players);
        if told() > 2 {
            time_parts(st, &board.slot, |k, i, x| players[k * XPLAYER + TIME_FROM + i] = x);
        }
    });
}

fn relate_parts(st: &State, b: &Board, legal: &[u16], planes: &mut [u16], flat: &mut [u16]) {
    planes.fill(0);
    flat.fill(0);
    let n = st.n();
    let Board { slot, groups, reach, size, further, .. } = b;
    let me = slot[0];
    let empty = b.free[0];
    const ONE: u16 = 0x3C00;

    // ---- legal actions ----
    let mut count = [0u16; PLANES];
    let (per_player, rest) = flat.split_at_mut(MAXP * XPLAYER);
    let (globals, counts) = rest.split_at_mut(NGLOBAL);
    for &a in legal {
        let a = a as usize;
        if a < G0 {
            planes[(a / N) * CELLS + CELL[a % N] as usize] = ONE;
            count[a / N] += 1;
        } else {
            globals[a - G0] = if a < NACT_BASE { ONE } else { BIG_FLAG };
        }
    }
    for (x, &c) in counts.iter_mut().zip(&count) {
        *x = half(c as f32 * 0.1);
    }

    let mut mask = |p: usize, m: Mask, v: u16| {
        let row = &mut planes[(PLANES + p) * CELLS..(PLANES + p + 1) * CELLS];
        each(m, |x| row[AT[x] as usize] = v);
    };

    // ---- the own area ----
    let own = st.p[me].occ;
    // how much a building on a hex adds, joining what it touches
    let count = |x: &Part| (x.at & own).count_ones() as u8;
    let near = b.parts.iter().fold(0, |a, x| a | x.near) & empty;
    let mut sum = [1u8; HEXES];
    for x in b.parts.iter() {
        each(x.near & empty, |h| sum[h] += count(x));
    }
    each(near, |h| {
        let more = sum[h].saturating_sub(size[0]);
        if more > 0 {
            mask(0, bit(h), half(more as f32 * 0.25));
        }
    });
    // the hexes of the largest part
    if let Some(x) = b.parts.iter().max_by_key(|x| count(x)) {
        mask(1, x.at & own, ONE);
    }

    // ---- cities by upgrade, bridge or building ----
    let value = if st.p[me].palace_is(8) { 6 } else { 7 };
    let mut upgrade = 0;
    for g in groups[0].iter().filter(|g| !g.city && g.power + 1 >= value) {
        let real = g.at & !st.neutral;
        // Workshop to Guild and Guild to Palace add one, School to University
        // adds one and asks for one building less
        if g.count >= g.need {
            upgrade |= real & (st.kinds[WORKSHOP] | st.kinds[GUILD]);
        }
        if g.count >= g.need.min(3) {
            upgrade |= real & st.kinds[SCHOOL];
        }
    }
    mask(2, upgrade, ONE);
    let ponte = st.p[me].has_innov(IN_PONTE);
    for (d, &m) in b.spots.iter().enumerate() {
        // both ends own, in two open groups that are a city together
        let both = m & own & bridge_from(own, d);
        let mut good = 0;
        each(both, |x| {
            let y = bridge_target(x, d).unwrap();
            let find = |h: usize| groups[0].iter().find(|g| g.at >> h & 1 == 1).unwrap();
            let (a, b) = (find(x), find(y));
            if a.at != b.at && !a.city && !b.city && a.count + b.count >= a.need.min(b.need) {
                let g = a.at | b.at;
                let bridges = if ponte { st.bridge_power(me, g) + 1 } else { 0 };
                if st.power_sum(g) + bridges >= value {
                    good |= bit(x);
                }
            }
        });
        if ponte {
            // one that ends at a group counts for it
            for g in groups[0].iter().filter(|g| !g.city && g.count >= g.need && g.power + 1 >= value) {
                good |= m & (g.at | bridge_from(g.at, d));
            }
        }
        mask(3 + d, good, ONE);
    }
    let mut theirs = 0;
    // what the others have in reach, and where one of them needs no spade, one, two
    let mut rivals = 0;
    let mut by = [0; 3];
    for k in 1..n {
        let q = slot[k];
        if st.p[q].home >= 7 {
            continue;
        }
        theirs |= founding(st, q, &groups[k], b.free[k]) & reach[k];
        rivals |= reach[k];
        for d in 0..3 {
            by[d] |= reach[k] & b.land[k][d];
        }
    }
    mask(6, theirs, ONE);
    // the fewest spades count
    for d in 0..3 {
        mask(7, by[d] & rivals, half((4 - d) as f32 * 0.25));
        rivals &= !by[d];
    }
    mask(7, rivals, half(0.25));
    // own buildings that neighbours make cheaper to turn into Guilds
    mask(8, own & b.near_others, ONE);

    // ---- players ----
    let v1 = told() > 0;
    let round = st.round as usize;
    let science = science_parts(st, b, per_player);
    // the third area of a game for two is only known in the last round
    let third = if round >= 6 { st.area_tile.min(100) } else { 13 };
    let mut sizes = if n == 2 { (third as u64) << (8 * MAXP) } else { 0 };
    for k in 0..n {
        sizes |= (size[k] as u64) << (8 * k);
    }
    let others = |k: usize| Sizes(sizes & !(0xff << (8 * k)));
    let mut area = [0i16; MAXP];
    // far below the others for who is not there
    let mut total = [i16::MIN; MAXP];
    let mut sum = 0;
    for k in 0..n {
        let p = &st.p[slot[k]];
        area[k] = others(k).points(size[k]);
        total[k] = p.vp
            + science[k]
            + area[k]
            + st.leftover_coins(slot[k]) / 5
            + left_behind(st, slot[k])
            + if st.phase == PH_ACTION { pass_points(st, slot[k]) } else { 0 };
        sum += total[k];
    }
    let mean = sum as f32 / n as f32;
    for (k, part) in per_player.chunks_exact_mut(XPLAYER).enumerate().take(n) {
        let q = slot[k];
        let p = &st.p[q];
        let mut f = Out { v: part, at: SCIENCE_NUMS };
        // rewards for science at the end of this round and the next
        for r in [round.max(1), round.max(1) + 1] {
            if r <= 5 {
                let t = &ROUND_TILES[st.round_tiles[r - 1] as usize];
                let l = p.sci[t.disc] + if v1 && p.faction == BLESSED { 3 } else { 0 };
                f.num((l / t.per) as f32 / 4.0);
                f.num((t.per - l % t.per) as f32 / 4.0);
            } else {
                f.at += 2;
            }
        }
        // area: points now, with more hexes, with one more step of sailing,
        // when another player adds two
        let others = others(k);
        f.num(area[k] as f32 / 18.0);
        for s in [1, 2, 4] {
            f.num((others.points(size[k] + s) - area[k]) as f32 / 6.0);
        }
        f.num((further[k] - size[k]) as f32 / 4.0);
        let mut worst = area[k];
        for j in (0..n).filter(|&j| j != k) {
            worst = worst.min(Sizes(others.0 + (2 << (8 * j))).points(size[k]));
        }
        f.num((area[k] - worst) as f32 / 6.0);
        // points if everybody passed now
        let (mut best, mut ahead) = (i16::MIN, 0);
        for j in 0..MAXP {
            if j != k {
                best = best.max(total[j]);
                ahead += (total[j] > total[k]) as i32;
            }
        }
        f.num(total[k] as f32 / 100.0);
        f.num((total[k] as f32 - mean) / 30.0);
        f.num((total[k] - best) as f32 / 30.0);
        f.num(ahead as f32 / 2.0);
        // what can be paid for, conversions included
        let [three, four, six] = power_flags(p);
        let (all, but_one) = (Purse::of(p, 0), Purse::of(p, 1));
        let flags = [
            all.pays(2, GUILD_COINS_NEAR),
            all.pays(2, 6),
            all.pays(3, 5),
            all.pays(4, 6),
            all.pays(5, 8),
            p.scholars > 0 && but_one.pays(0, 4),
            p.scholars > 0 && but_one.pays(1, if p.home == PLAINS { 1 } else { 5 }),
            three,
            four,
            six,
        ];
        for b in flags {
            f.flag(b);
        }
        let mut sites = 0;
        let [tunnel, flight] = if p.home < 7 { leaps(st, q) } else { [0; 2] };
        for d in 0..4u8 {
            let gain = if p.faction == GOBLINS { 2 * d as i16 } else { 0 };
            let (tools, coins) = (d as i16 * p.spade_rate() + 1, (2 - gain).max(0));
            let pays = all.pays(tools, coins);
            f.flag(pays);
            sites += if pays { b.room[k][d as usize] as u32 } else { 0 };
            // a tunnel or a flight leads to other hexes than those within reach, see `leaps`
            if tunnel | flight != 0 {
                let mut there = 0;
                if all.pays(tools + 1, coins) {
                    there |= tunnel;
                }
                if p.scholars > 0 && but_one.pays(tools, coins) {
                    there |= flight;
                }
                sites += (there & b.land[k][d as usize]).count_ones();
            }
        }
        f.num(sites as f32 / 8.0);
        if v1 {
            tiles_ahead(st, q).into_iter().for_each(|x| f.num(x));
        }
        assert!(f.at <= BASE_PLAYER);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Play a game at random, passing seldom, and look at every position.
    fn walk(seed: u64, mut see: impl FnMut(&State, &[u16])) {
        let mut rng = Rng::new(seed);
        let cfg = Config { players: 2 + (seed % 4) as u8, draft: (seed / 4 % 5) as u8, map: (seed / 20 % 2) as u8, exp: 0 };
        let mut st = State::new(cfg, &mut rng);
        let mut legal = Vec::new();
        while !st.over() {
            st.legal(&mut legal);
            see(&st, &legal);
            let pass = |a: u16| is_pass(a as usize) || is_conversion(a as usize);
            let rich = legal.iter().copied().filter(|&a| !pass(a)).collect::<Vec<_>>();
            let from = if rich.is_empty() || rng.unit() < 0.04 { &legal } else { &rich };
            let a = from[rng.below(from.len())];
            st.apply(a as usize);
        }
    }

    #[test]
    fn places_are_shared_like_in_the_rules() {
        let mut rng = Rng::new(1);
        for _ in 0..3000 {
            let n = 2 + rng.below(4);
            let v: Vec<u8> = (0..n).map(|_| rng.below(5) as u8).collect();
            let all = shares(&v, &SCIENCE);
            for k in 0..n {
                let others: Vec<u8> = (0..n).filter(|&j| j != k).map(|j| v[j]).collect();
                assert_eq!(place(v[k], &others, &SCIENCE), all[k]);
            }
        }
    }

    #[test]
    fn areas_agree_with_the_rules() {
        let (mut seen, mut more) = (0, 0);
        for seed in 0..60 {
            walk(seed, |st, _| {
                if st.phase != PH_ACTION {
                    return;
                }
                let mut row = vec![0u16; NROW];
                Board::with(st, |b| {
                    for k in 0..st.n() {
                        let q = b.slot[k];
                        assert_eq!(b.size[k], st.area(q));
                        let mut far = st.clone();
                        far.p[q].sail = (far.p[q].sail + 1).min(3);
                        assert_eq!(b.further[k], far.area(q));
                    }
                });
                // what a building adds, tried out
                let q = st.to_move();
                encode_all(st, &[], &mut row);
                let empty = st.m().land & !st.closed(q);
                for x in Bits(empty) {
                    let mut next = st.clone();
                    next.p[q].occ |= bit(x);
                    next.p[q].chrono &= !bit(x);
                    let gain = next.area(q) - st.area(q);
                    let said = unhalf(row[(NPLANE + PLANES) * CELLS + CELL[x] as usize]) * 4.0;
                    assert_eq!(said, gain as f32, "{}", name(x));
                    seen += 1;
                    more += (gain > 1) as u32;
                }
            });
        }
        assert!(seen > 100_000 && more > 1000, "{seen} {more}");
    }

    /// What levels bring and what others can take away, tried out one by one.
    #[test]
    fn science_agrees_with_the_rules() {
        let (mut seen, mut lost) = (0, 0);
        for seed in 0..100 {
            walk(seed, |st, _| {
                let n = st.n();
                let mut out = vec![0u16; MAXP * XPLAYER];
                let (slot, sums) = Board::with(st, |b| (b.slot, science_parts(st, b, &mut out)));
                for k in 0..n {
                    let mut sum = 0;
                    for d in 0..4 {
                        let who: Vec<usize> = (0..n).filter(|&j| j != k).map(|j| slot[j]).collect();
                        let mut others: Vec<u8> = who.iter().map(|&j| st.p[j].sci[d]).collect();
                        if n == 2 {
                            others.push(st.ghost[d]);
                        }
                        let l = st.p[slot[k]].sci[d];
                        let now = place(l, &others, &SCIENCE);
                        let mut want = vec![now as f32 / 8.0];
                        for s in [1, 2, 3, 5] {
                            let more = place(after_steps(st, slot[k], d, s), &others, &SCIENCE);
                            want.push((more - now) as f32 / 4.0);
                        }
                        for s in [1, 3] {
                            let mut worst = now;
                            for (i, &j) in who.iter().enumerate().filter(|x| st.round < 6 || !st.p[*x.1].passed) {
                                let mut moved = others.clone();
                                moved[i] = after_steps(st, j, d, s);
                                worst = worst.min(place(l, &moved, &SCIENCE));
                            }
                            want.push((now - worst) as f32 / 4.0);
                            lost += (now > worst) as u32;
                        }
                        let said: Vec<f32> = out[k * XPLAYER + 7 * d..][..7].iter().map(|&x| unhalf(x)).collect();
                        assert_eq!(said, want, "seat {} discipline {d}", slot[k]);
                        sum += now;
                        seen += 1;
                    }
                    assert_eq!(sums[k], sum);
                }
            });
        }
        assert!(seen > 100_000 && lost > 10_000, "{seen} {lost}");
    }

    #[test]
    fn sizes_and_purses_agree_with_the_rules() {
        let mut rng = Rng::new(2);
        for i in 0..50_000 {
            let most = [4, 12, 78][i % 3];
            let v: Vec<u8> = (0..1 + rng.below(6)).map(|_| rng.below(most) as u8).collect();
            let others = Sizes(v[1..].iter().fold(0, |all, &x| all << 8 | x as u64));
            assert_eq!(others.points(v[0]), place(v[0], &v[1..], &AREA), "{v:?}");
        }
        let (mut can, mut cannot) = (0, 0);
        for seed in 0..60 {
            walk(seed, |st, _| {
                for p in &st.p[..st.n()] {
                    for keep in 0..=p.scholars.min(1) as i16 {
                        let purse = Purse::of(p, keep);
                        for (tools, coins) in (0..8).flat_map(|t| (0..14).map(move |c| (t, c))) {
                            let pays = p.can_pay(tools, coins, 0, keep);
                            assert_eq!(purse.pays(tools, coins), pays, "{tools} {coins} {keep}");
                            (can, cannot) = (can + pays as u32, cannot + !pays as u32);
                        }
                    }
                }
            });
        }
        assert!(can > 100_000 && cannot > 100_000, "{can} {cannot}");
    }

    #[test]
    fn founding_agrees_with_the_rules() {
        let (mut seen, mut founds, mut bridges, mut ups) = (0, 0, 0, 0);
        for seed in 0..200 {
            walk(seed, |st, _| {
                if st.phase != PH_ACTION {
                    return;
                }
                Board::with(st, |b| {
                    for k in 0..st.n() {
                        let q = b.slot[k];
                        let by = founding(st, q, &b.groups[k], b.free[k]);
                        for x in Bits(b.free[k]) {
                            let mut next = st.clone();
                            next.p[q].occ |= bit(x);
                            next.kinds[WORKSHOP] |= bit(x);
                            let g = next.group(q, bit(x));
                            let city = g & next.city == 0 && next.is_city(q, g);
                            assert_eq!(by >> x & 1 == 1, city, "{} of {q}", name(x));
                            seen += 1;
                            founds += city as u32;
                        }
                    }
                });
                let q = st.to_move();
                let mut row = vec![0u16; NROW];
                encode_all(st, &[], &mut row);
                let at = |p: usize, x: usize| row[(NPLANE + PLANES + p) * CELLS + CELL[x] as usize] != 0;
                for x in Bits(st.p[q].occ & !st.neutral) {
                    let Some(k) = st.kind_at(x) else { continue };
                    let to: &[usize] = match k {
                        WORKSHOP => &[GUILD],
                        GUILD => &[PALACE],
                        SCHOOL => &[UNIVERSITY],
                        _ => &[],
                    };
                    let g = st.group(q, bit(x));
                    let mut city = false;
                    for &t in to {
                        let mut next = st.clone();
                        next.kinds[k] &= !bit(x);
                        next.kinds[t] |= bit(x);
                        city |= g & st.city == 0 && next.is_city(q, g);
                    }
                    assert_eq!(at(2, x), city, "{} {}", name(x), KIND_NAMES[k]);
                    ups += city as u32;
                }
                for d in 0..BRIDGE_DIRS {
                    for x in Bits(st.p[q].occ) {
                        bridges += at(3 + d, x) as u32;
                    }
                }
            });
        }
        assert!(seen > 100_000 && founds > 500 && bridges > 20 && ups > 200, "{seen} {founds} {bridges} {ups}");
    }

    /// Points if everybody passed now, against a game that ends that way.
    #[test]
    fn totals_agree_with_the_end_of_the_game() {
        let mut seen = 0;
        for seed in 0..200 {
            let mut last: Option<(State, Vec<u16>)> = None;
            let mut rng = Rng::new(seed);
            let cfg = Config { players: 2 + (seed % 4) as u8, draft: (seed / 4 % 5) as u8, map: 0, exp: (seed / 3 % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            let mut legal = Vec::new();
            while !st.over() {
                st.legal(&mut legal);
                // from a random moment of the last round on everybody passes
                let pass = legal.iter().copied().find(|&a| a as usize == A_LAST);
                if st.round == 6 && st.top().kind == T_MAIN && st.tasks().len() == 1 && last.is_none() && rng.unit() < 0.05 {
                    last = Some((st.clone(), legal.clone()));
                }
                let a = match (&last, pass) {
                    (Some(_), Some(a)) => a,
                    _ => legal[rng.below(legal.len())],
                };
                st.apply(a as usize);
            }
            let Some((was, legal)) = last else { continue };
            // tiles that bring levels at the end are left out on purpose, and
            // what the Futurists get for reaching 30 and 40 points
            if (0..st.n()).any(|q| was.p[q].bonus == RB_SCHOOL || was.p[q].faction == FUTURISTS) {
                continue;
            }
            let mut row = vec![0u16; NROW];
            encode_all(&was, &legal, &mut row);
            let slot = slots(&was);
            for k in 0..st.n() {
                let at = (NPLANE + XPLANE) * CELLS + FIRST + k * XPLAYER + 28 + 4 + 6;
                let said = unhalf(row[at]) * 100.0;
                assert!((said - st.p[slot[k]].vp as f32).abs() < 0.2, "seed {seed} seat {k}: {said} {}", st.p[slot[k]].vp);
                seen += 1;
            }
        }
        assert!(seen > 100, "{seen}");
    }
}
