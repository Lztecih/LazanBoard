//! What a network has to be told about the pieces of "Future & Past".
//!
//! `encode.rs`, `relate.rs` and `acts.rs` are laid out by the base game, and
//! networks know their places; a tile they do not count writes nothing there.
//! Everything new has places of its own, written here. They are 0 in a game
//! without the expansion, so a network that knows the base game plays it as it
//! did.
//!
//! The numbers are `BIG` times as large as their like in the other modules: the
//! optimiser moves all weights by about the same amount, and these have to
//! catch up with others that have learnt from eighty million positions.

use crate::data::*;
use crate::encode::{half, half_of, Board, Group, CELL, CELLS};
use crate::hex::*;
use crate::state::*;

/// Hex planes, after those of `relate`.
pub const YPLANE: usize = MAXP + 1;
/// Flat numbers, between those of `encode` and those of `relate`.
pub const SHARED: usize = 184;
/// Numbers per player, after the `BASE_PLAYER` of `relate`.
pub const YPLAYER: usize = 48;
pub const BASE_PLAYER: usize = 60;
pub const BIG: f32 = 4.0;
/// `half(BIG)`, a flag that is set.
pub(crate) const BIG_FLAG: u16 = half_of(BIG);

const F: usize = XFACTIONS - NFACTIONS;
const P: usize = XPALACES - NPALACES;
const B: usize = XBONUS - NBONUS;
const C: usize = XCOMP - NCOMP;
const I: usize = XINNOV - NINNOV;
const A: usize = XBOOKACT - NBOOKACT;
/// Kinds of decisions there is room for.
const T: usize = 32 - TASK_KINDS;

struct Out<'a> {
    v: &'a mut [u16],
    at: usize,
}

impl Out<'_> {
    fn num(&mut self, x: f32) {
        self.v[self.at] = half(BIG * x);
        self.at += 1;
    }
    fn flag(&mut self, b: bool) {
        self.v[self.at] = b as u16 * BIG_FLAG;
        self.at += 1;
    }
    /// One-hot of the new kinds, those from `old` on; nothing for any other.
    fn one(&mut self, k: usize, old: usize, n: usize) {
        if (old..old + n).contains(&k) {
            self.v[self.at + k - old] = BIG_FLAG;
        }
        self.at += n;
    }
    /// Flags of the new kinds in a set.
    fn bits(&mut self, m: u32, old: usize, n: usize) {
        (0..n).for_each(|k| self.flag(m >> (old + k) & 1 == 1));
    }
}

/// `State::metropolis` for a player whose groups are known.
fn metropolis(groups: &[Group]) -> i16 {
    match groups.iter().map(|g| g.at.count_ones()).max() {
        Some(6) => 12,
        Some(7) => 18,
        Some(8..) => 24,
        _ => 0,
    }
}

/// Fill the new places of a row: `planes`, `shared`, and the end of every block
/// of `players`, which `relate` has written before.
pub(crate) fn more_parts(st: &State, b: &Board, planes: &mut [u16], shared: &mut [u16], players: &mut [u16]) {
    assert!(planes.len() == YPLANE * CELLS && shared.len() == SHARED);
    planes.fill(0);
    shared.fill(0);
    if st.cfg.exp == 0 {
        return;
    }
    let n = st.n();
    let slot = &b.slot;
    let me = slot[0];

    // ---- projections, and where one could go now ----
    for (k, plane) in planes.chunks_exact_mut(CELLS).enumerate() {
        let m = match k {
            MAXP => st.chrono_spots(me),
            _ if k < n => st.p[slot[k]].chrono,
            _ => 0,
        };
        each(m, |x| plane[CELL[x] as usize] = BIG_FLAG);
    }

    // ---- players ----
    let size = players.len() / MAXP;
    for (k, part) in players.chunks_exact_mut(size).enumerate().take(n) {
        let q = slot[k];
        let p = &st.p[q];
        let mut f = Out { v: &mut part[BASE_PLAYER..], at: 0 };
        f.one(p.faction as usize, NFACTIONS, F);
        f.one(p.palace as usize, NPALACES + 1, P);
        f.one(p.bonus as usize, NBONUS, B);
        f.bits(p.comps, NCOMP, C);
        f.bits(p.libella as u32, 0, NLIBELLA);
        f.bits(p.innov, NINNOV, I);
        f.num(p.cities[CT_LOCK] as f32);
        let ready = |s: usize| p.used >> s & 1 == 0;
        f.flag(p.bonus == RB_CHRONO && ready(S_BONUS_CHRONO));
        f.flag(p.has_comp(CP_GUILDS) && ready(S_GUILDS));
        f.num(p.locks as f32 / 2.0);
        f.flag(p.locks > 0);
        f.num(p.chrono.count_ones() as f32 / 2.0);
        f.flag(p.chrono != 0);
        for tile in p.future {
            f.one(tile as usize, 0, 3);
        }
        for side in p.profit {
            f.one(side as usize, 0, 2);
        }
        for (side, at) in p.profit.into_iter().zip(PROFIT_AT) {
            f.num(if side == NONE { 0.0 } else { (at - p.vp).max(0) as f32 / 10.0 });
        }
        let offered = |i: usize| st.innov_at[i] != NONE;
        f.num(if offered(IN_METROPOLIS) { metropolis(&b.groups[k]) as f32 / 24.0 } else { 0.0 });
        f.num(if offered(IN_CONSTITUTION) { st.power_sum(p.occ) as f32 / 24.0 } else { 0.0 });
        assert_eq!(f.at, YPLAYER);
    }

    // ---- what lies on the table ----
    let t = st.top();
    let mut f = Out { v: shared, at: 0 };
    f.flag(true);
    for i in NINNOV..XINNOV {
        let class = st.innov_at[i];
        f.one(class as usize, 0, INNOV_CLASSES);
        f.flag(class != NONE && st.phase == PH_ACTION && st.can_pay_innovation(me, class));
    }
    for c in NCOMP..XCOMP {
        let place = st.comp_at[c] as usize;
        if place == NONE as usize {
            f.at += 9;
            continue;
        }
        f.one(place / 3, 0, 4);
        f.one(place % 3, 0, 3);
        f.num(st.comp_left[c] as f32 / 4.0);
        f.flag(st.comp_left[c] > 0 && !st.p[me].has_comp(c));
    }
    f.bits(st.palaces, NPALACES + 1, P);
    f.bits(st.bonus as u32, NBONUS, B);
    for b in NBONUS..XBONUS {
        f.num(st.bonus_coins[b] as f32 / 2.0);
    }
    f.num(st.city_left[CT_LOCK] as f32 / 3.0);
    let book = st.book_actions.iter().fold(0u32, |m, &k| m | 1 << k);
    f.bits(book & !(st.used_book as u32), NBOOKACT, A);
    f.bits(book, NBOOKACT, A);
    f.bits(st.factions, NFACTIONS, F);
    for c in 0..7 {
        let there = st.phase == PH_DRAFT && st.colors >> c & 1 == 1;
        let set = |x: u8| if there { x as usize } else { 0 };
        f.one(set(st.set_faction[c]), NFACTIONS, F);
        f.one(set(st.set_bonus[c]), NBONUS, B);
    }
    // the pending decision, and those waiting below it
    f.one(t.kind as usize, TASK_KINDS, T);
    let mine = || st.tasks().iter().rev().filter(|x| x.who as usize == me);
    let below = st.tasks().iter().rev().skip(1).filter(|x| x.who as usize == me).fold(0u32, |m, x| m | 1 << x.kind);
    f.bits(below, TASK_KINDS, T);
    // what is being paid for
    for (kind, old, n) in [(T_INNOV, NINNOV, I), (T_BOOKEFF, NBOOKACT, A), (T_PASS2, NBONUS, B)] {
        f.one(mine().find(|x| x.kind == kind).map_or(0, |x| x.a as usize), old, n);
    }
    f.num(st.projections_left() as f32 / PROJECTIONS as f32);
    f.num(st.locks_left() as f32 / LOCKS as f32);
    f.flag(st.can_unlock(me));
    assert!(f.at <= SHARED);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acts::{encode_full, KINDS_AT, LOCKS_AT, MOVES, NFULL};
    use crate::relate::{NROW, XPLAYER};
    use crate::rng::Rng;

    /// In random games every new place is used, but for the spare ones; without
    /// the expansion none is.
    #[test]
    fn new_places_are_new() {
        let mut rng = Rng::new(77);
        let first = (crate::encode::NPLANE + crate::relate::XPLANE) * CELLS;
        let shared = first + crate::encode::NFLAT;
        let players = shared + SHARED;
        let legal_at = players + MAXP * XPLAYER;
        // name of every new place
        let mut name = vec![String::new(); NFULL];
        (0..YPLANE).for_each(|p| (0..CELLS).for_each(|x| name[first - (YPLANE - p) * CELLS + x] = format!("plane {p}")));
        (0..SHARED).for_each(|s| name[shared + s] = format!("s{s}"));
        for k in 0..MAXP {
            (0..YPLAYER).for_each(|y| name[players + k * XPLAYER + BASE_PLAYER + y] = format!("y{y}"));
        }
        (NACT_BASE - PLANES * N..crate::encode::NGLOBAL).for_each(|g| name[legal_at + g] = format!("g{g}"));
        (LOCKS_AT..KINDS_AT).for_each(|k| (0..MOVES).for_each(|i| name[NROW + k * MOVES + i] = format!("a{k}")));
        let mut used = std::collections::BTreeSet::new();
        let mut row = vec![0u16; NFULL];
        let mut legal = Vec::new();
        for g in 0..900u64 {
            let exp = (g % 5 > 0) as u8 * (1 + (g % 2) as u8);
            let cfg = Config { players: 2 + (g % 4) as u8, draft: (g / 4 % 5) as u8, map: (g % 4 == 0) as u8, exp };
            let mut st = State::new(cfg, &mut rng);
            while !st.over() {
                st.legal(&mut legal);
                let who = st.to_move();
                if st.top().kind == T_MAIN && exp > 0 && rng.below(5) == 0 {
                    // some goods from nowhere, or random players never get far
                    let p = &mut st.p[who];
                    p.coins += 4;
                    p.tools += 2;
                    p.books[rng.below(4)] += 1;
                    p.gain_scholars(1);
                    st.legal(&mut legal);
                }
                if rng.below(4) == 0 {
                    encode_full(&st, &legal, legal.iter().copied(), &mut row);
                    for (x, what) in row.iter().zip(&name).filter(|x| *x.0 != 0 && !x.1.is_empty()) {
                        assert!(exp > 0, "{what} is {x} in a base game");
                        used.insert(what.clone());
                    }
                }
                let busy: Vec<u16> =
                    legal.iter().copied().filter(|&a| !is_pass(a as usize) && !is_conversion(a as usize)).collect();
                let from = if busy.is_empty() || rng.below(20) == 0 { &legal } else { &busy };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
        let all: std::collections::BTreeSet<String> = name.into_iter().filter(|x| !x.is_empty()).collect();
        let missing: Vec<&String> = all.difference(&used).collect();
        // four kinds of decisions and six numbers are free, and nothing is asked
        // before the choice of a Libella tile. The last number is not to be given
        // away: the trainer sets it (UNSEARCHED in aoi/lib.py)
        let spare = |s: &str| s[1..].parse::<usize>().is_ok_and(|i| {
            s.starts_with('s') && ((155..159).contains(&i) || i == 160 || (162..166).contains(&i) || i >= 178)
        });
        let missing: Vec<&&String> = missing.iter().filter(|s| !spare(s)).collect();
        assert!(missing.is_empty(), "never used: {missing:?} of {}", all.len());
    }
}
