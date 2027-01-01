//! The expansion "Future & Past": Lock Breakers, Chrono Projections, and what
//! its factions and tiles do beyond the rules they share with the others.
//! Nothing in here happens in a game without it.
//!
//! A Lock Breaker opens a space that has been used in this round. Nobody
//! would open one and leave it, so there is no decision of its own: the space
//! is simply on offer again, and taking it costs the Lock Breaker.
//!
//! A projection keeps a hex for its owner, who can build, bridge and sail from
//! there. It is no building: no power, no group, no city.

use super::*;

impl Player {
    /// Hexes from which the player reaches others: buildings and projections.
    #[inline]
    pub fn roots(&self) -> Mask {
        self.occ | self.chrono
    }

    /// River hexes the player can cross for good, without the bonus tile.
    #[inline]
    pub fn range(&self) -> u8 {
        self.sail + self.has_comp(CP_REACH) as u8
    }

    /// Levels of choice in the income.
    pub fn income_levels(&self) -> u8 {
        self.has_comp(CP_TOOL_LEVEL) as u8 + (self.bonus == RB_WORKSHOPS) as u8
    }
}

/// Points for a group of so many buildings.
pub(crate) fn metropolis(buildings: u32) -> i16 {
    match buildings {
        0..=5 => 0,
        6 => 12,
        7 => 18,
        _ => 24,
    }
}

impl State {
    // ---- Lock Breakers ----
    /// Lock Breakers nobody has.
    pub fn locks_left(&self) -> u8 {
        LOCKS - self.p[..self.n()].iter().map(|p| p.locks).sum::<u8>()
    }

    pub(super) fn gain_lock(&mut self, who: usize) {
        self.p[who].locks += (self.locks_left() > 0) as u8;
    }

    /// May the player open a used space? Once at the start of a turn, so not
    /// for the second action of the Psychics.
    #[inline]
    pub fn can_unlock(&self, who: usize) -> bool {
        self.p[who].locks > 0 && {
            let t = self.top();
            t.kind != T_MAIN || t.who as usize != who || t.a == 0 && t.b == 0
        }
    }

    /// The player takes a space; `used`: it has to be opened first.
    #[inline]
    pub(super) fn unlock(&mut self, who: usize, used: bool) {
        self.p[who].locks -= used as u8;
    }

    // ---- Chrono Projections ----
    /// Hexes with a projection of any player.
    #[inline]
    pub fn projections(&self) -> Mask {
        if self.cfg.exp == 0 {
            return 0;
        }
        self.p[..self.n()].iter().fold(0, |m, p| m | p.chrono)
    }

    /// Hexes with a building or a projection.
    #[inline]
    pub fn developed(&self) -> Mask {
        self.occupied() | self.projections()
    }

    /// Hexes where `who` cannot build: those with a building, or with a
    /// projection of somebody else or from this very turn.
    #[inline]
    pub fn closed(&self, who: usize) -> Mask {
        self.occupied() | self.projections() & !(self.p[who].chrono & !self.fresh)
    }

    /// Projections nobody has on the map.
    pub fn projections_left(&self) -> u8 {
        PROJECTIONS as u8 - self.projections().count_ones() as u8
    }

    /// Where the player could put a projection now: in reach, with nothing on
    /// it, while there is one left and a scholar in the supply to stand on it.
    pub fn chrono_spots(&self, who: usize) -> Mask {
        if self.p[who].scholars_left() == 0 {
            return 0;
        }
        self.chrono_places(who)
    }

    /// The same if a scholar is there for sure.
    pub(super) fn chrono_places(&self, who: usize) -> Mask {
        if self.projections_left() == 0 {
            return 0;
        }
        // tile a helps while the player holds it and has not passed; T_CHRONO
        // knows if it was there when the points for passing came
        let (p, t) = (&self.p[who], self.top());
        let a = self.phase == PH_ACTION
            && if p.passed { t.kind == T_CHRONO && t.b == 1 && t.who as usize == who } else { p.bonus == RB_RIVER };
        let near = self.beside(who, p.roots()) | self.by_sail(p.roots(), p.range() + a as u8);
        near & self.m().land & !self.developed()
    }

    pub(super) fn project(&mut self, who: usize, x: usize) {
        self.p[who].chrono |= bit(x);
        self.fresh |= bit(x);
    }

    /// A building goes up on `x`: an own projection there is over, and its
    /// scholar comes to the hand.
    #[inline]
    pub(super) fn leave_projection(&mut self, who: usize, x: usize) {
        if self.p[who].chrono >> x & 1 == 1 {
            self.p[who].chrono &= !bit(x);
            self.p[who].gain_scholars(1);
        }
    }

    // ---- bridges and cities ----
    /// Places for a bridge as the task of kind `a` allows them.
    pub(super) fn bridges_for(&self, who: usize, a: u8) -> [Mask; BRIDGE_DIRS] {
        match a {
            2 => self.bridge_places(who, false),
            _ => self.bridge_spots(who, a == 1),
        }
    }

    /// Own bridges that end at one of these hexes.
    fn bridges_at(&self, who: usize, g: Mask) -> u8 {
        (0..self.n_bridge as usize)
            .filter(|&i| self.bridge_owner[i] as usize == who)
            .filter(|&i| (g >> self.bridge[i].0 | g >> self.bridge[i].1) & 1 == 1)
            .count() as u8
    }

    /// What bridges add to the power of a group when a city is founded.
    #[inline]
    pub fn bridge_power(&self, who: usize, g: Mask) -> u8 {
        if self.p[who].has_innov(IN_PONTE) {
            self.bridges_at(who, g)
        } else {
            0
        }
    }

    /// The city around `x` (a building, or the river hex it lies around)
    /// exists; its tile is asked for.
    pub(super) fn found_city(&mut self, who: usize, x: usize) {
        let (b, c) = if self.p[who].has_innov(IN_PONTE) { (self.city_bridges(who, x), x as u8) } else { (0, NONE) };
        self.push(Task { kind: T_CITY, who: who as u8, a: 0, b, c, d: 0 });
    }

    /// Bridges in the new city around `x`. They are counted when it is founded:
    /// its tile can bring a Workshop that joins it to more.
    pub(super) fn city_bridges(&self, who: usize, x: usize) -> u8 {
        let from = if bit(x) & self.m().river != 0 { expand(bit(x)) } else { bit(x) };
        self.bridge_power(who, self.group(who, from))
    }

    /// What a new city brings besides its tile. The questions come after
    /// those of the tile.
    pub(super) fn city_founded(&mut self, who: usize, bridges: u8) {
        if self.p[who].has_comp(CP_FOUND) {
            self.p[who].vp += 4;
            self.task(T_GAINBOOK, who, 1, 0);
        }
        self.p[who].coins += 2 * bridges as i16;
        // each level in a discipline of choice, as on Board Game Arena
        for _ in 0..bridges {
            self.task(T_ADVANCE, who, 2, 0);
        }
        if self.p[who].faction == URBANEERS {
            self.p[who].gain_power(3);
            self.task(T_FREEGUILD, who, 0, 1);
        }
    }

    /// Points for the largest group of buildings.
    pub fn metropolis(&self, who: usize) -> i16 {
        metropolis(self.groups(who).iter().map(|g| g.count_ones()).max().unwrap_or(0))
    }

    /// Hexes for the free Workshop of the book action.
    pub fn home_spots(&self, who: usize) -> Mask {
        self.terr[self.p[who].home as usize] & !self.developed()
    }

    // ---- factions ----
    /// Seat of the Futurists, if somebody plays them.
    pub(super) fn futurists(&self) -> Option<usize> {
        (0..self.n()).find(|&q| self.p[q].faction == FUTURISTS)
    }

    /// Their part of the start resources.
    pub(super) fn future_setup(&mut self, q: usize) {
        match self.p[q].faction {
            ARISTOCRATS => self.p[q].gain_power(4),
            LIBELLAS => self.p[q].libella = (1 << NLIBELLA) - 1,
            MECHAS => self.gain_lock(q),
            FUTURISTS => {
                self.task(T_ORDER15, q, 4, 0);
                self.task(T_ORDER15, q, 3, 0);
                self.task(T_FUTURE, q, 4, 0);
                self.task(T_FUTURE, q, 2, 0);
            }
            _ => {}
        }
    }

    /// The Aristocrats build a Palace or a University, a neutral one included.
    /// The spades are asked for last, after a city and the tile of the building.
    pub(super) fn stately(&mut self, who: usize, kind: usize) {
        if self.p[who].faction == ARISTOCRATS && matches!(kind, PALACE | UNIVERSITY) {
            self.p[who].tools += 1;
            self.stately_spades(who);
        }
    }

    pub(super) fn stately_spades(&mut self, who: usize) {
        self.task(T_SPADES, who, if self.n() == 2 { 2 } else { 3 }, SP_BUILD);
    }

    pub(super) fn take_libella(&mut self, who: usize, i: usize) {
        self.p[who].libella &= !(1 << i);
        match i {
            0 => {
                self.p[who].tools += 1;
                self.gain_lock(who);
            }
            1 => {
                self.p[who].tools += 1;
                self.p[who].coins += 3;
            }
            2 => {
                // the projection of the regular tile may need the last one
                if self.top().kind == T_CHRONO && self.p[who].scholars_left() == 1 && self.chrono_spots(who) != 0 {
                    self.task(T_ORDER15, who, 6, 0);
                } else {
                    self.p[who].gain_scholars(1);
                }
            }
            _ => {
                self.p[who].gain_power(4);
                let below = self.top();
                self.task(T_BRIDGE, who, 0, 1);
                if matches!(below.kind, T_SPADES | T_NEUTRAL | T_CHRONO) {
                    self.task(T_ORDER15, who, 5, 0);
                }
            }
        }
    }

    /// What a place in the `placement_queue` asks for.
    pub(super) fn setup_task(&mut self, who: usize, kind: u8) {
        match kind {
            2 => self.task(T_CHRONO, who, 0, 0),
            3 => self.task(T_COMP, who, 0, 0),
            _ => self.task(T_PLACE, who, kind, 0),
        }
    }

    /// The questions to the Futurists that come after `t`, one of them.
    pub(super) fn future_questions(&mut self, t: Task) {
        let at = match (t.kind, t.a) {
            (T_FUTURE, 2) => 0,
            (T_FUTURE, _) => 1,
            (T_ORDER15, 3) => 2,
            _ => return,
        };
        for (kind, a) in [(T_ORDER15, 4), (T_ORDER15, 3), (T_FUTURE, 4)].into_iter().take(3 - at) {
            self.task(kind, t.who as usize, a, 0);
        }
    }

    /// The Futurists lay down an income tile; the last one goes to round 6.
    pub(super) fn plan_future(&mut self, who: usize, round: u8, kind: u8) {
        let f = &mut self.p[who].future;
        f[round as usize / 2 - 1] = kind;
        if round == 4 {
            f[2] = 3 - f[0] - f[1];
        }
    }

    /// Their income tile of this round, if there is one.
    fn future_now(&self, q: usize) -> u8 {
        if self.p[q].faction != FUTURISTS || self.round % 2 == 1 {
            return NONE;
        }
        self.p[q].future[self.round as usize / 2 - 1]
    }

    /// The books it brings.
    pub(super) fn future_books(&self, q: usize) -> u8 {
        2 * (self.future_now(q) == 1) as u8
    }

    /// The Futurists get what else their income tile of this round brings. It
    /// stays where it is until all incomes are settled.
    pub(super) fn future_income(&mut self, q: usize) {
        match self.future_now(q) {
            0 => self.p[q].tools += 2,
            2 => self.gain_lock(q),
            _ => {}
        }
    }

    /// The action phase begins: income tiles of this round are gone, and what
    /// was placed before is no longer new.
    pub(super) fn future_over(&mut self) {
        self.fresh = 0;
        if self.round % 2 == 0 {
            for p in &mut self.p {
                p.future[self.round as usize / 2 - 1] = NONE;
            }
        }
    }

    /// How much of a Workshop's price the points of `d` spades bring, after a
    /// jump for `jump` points: (tools, coins).
    pub(super) fn spade_goods(&self, p: &Player, jump: i16, d: u8) -> (i16, i16) {
        if p.profit == [NONE; 2] {
            return (0, 0);
        }
        let points = self.spade_points(d);
        if points == 0 {
            return (0, 0);
        }
        let (before, after) = (goods_for(p, jump), goods_for(p, jump + points));
        ((after[1] && !before[1]) as i16, 2 * (after[0] && !before[0]) as i16)
    }

    /// Points for `d` spades in this round.
    pub(super) fn spade_points(&self, d: u8) -> i16 {
        let t = &ROUND_TILES[self.round_tiles[(self.round as usize).max(1) - 1] as usize];
        if self.phase == PH_ACTION && t.event == EV_SPADE { t.vp * d as i16 } else { 0 }
    }

    /// The goods for 30 and 40 points are there for the rest of the same step.
    pub(super) fn profit_goods(&mut self, who: usize) {
        let p = &mut self.p[who];
        for k in 0..2 {
            if p.profit[k] == 0 && p.vp >= PROFIT_AT[k] {
                p.profit[k] = NONE;
                p.coins += [4, 0][k];
                p.tools += [0, 3][k];
            }
        }
    }

    /// Have the Futurists come to 30 or 40 points for the first time? The
    /// final scoring does not count.
    pub(super) fn profits(&mut self) {
        // the questions wait for the last spade and the Workshop of a T&B
        let t = self.top();
        let begun = t.kind == T_SPADES && (t.b & (SP_LATE | SP_MORE) != 0 || t.c != NONE);
        if self.phase < PH_INCOME || begun {
            return;
        }
        for q in 0..self.n() {
            if self.p[q].profit == [NONE; 2] {
                continue;
            }
            for k in [1, 0] {
                let side = self.p[q].profit[k];
                if side == NONE || self.p[q].vp < PROFIT_AT[k] {
                    continue;
                }
                self.p[q].profit[k] = NONE;
                match (k, side) {
                    (0, 0) => self.p[q].coins += 4,
                    (0, _) => self.task(T_CHRONO, q, 0, (self.p[q].bonus == RB_RIVER) as u8),
                    (_, 0) => self.p[q].tools += 3,
                    // each level in a discipline of choice, as on Board Game Arena
                    _ => self.task(T_ADVANCE, q, 4, 0),
                }
            }
        }
    }

    // ---- debugging ----
    pub(super) fn check_future(&self) -> Result<(), String> {
        let p = &self.p[..self.n()];
        let locks: u8 = p.iter().map(|p| p.locks).sum();
        let used = p.iter().any(|p| p.chrono != 0 || p.libella != 0) || locks > 0 || self.white != NONE;
        if self.cfg.exp == 0 && used {
            return Err("pieces of the expansion in a base game".into());
        }
        if locks > LOCKS {
            return Err("too many Lock Breakers".into());
        }
        let mut all = self.occupied() | !self.m().land;
        let mut count = 0;
        for (q, p) in p.iter().enumerate() {
            if p.chrono & all != 0 {
                return Err(format!("projection of player {q} on a taken hex"));
            }
            all |= p.chrono;
            count += p.chrono.count_ones();
        }
        if count > PROJECTIONS {
            return Err("too many projections".into());
        }
        if self.fresh & !self.projections() != 0 {
            return Err("a new projection is not there".into());
        }
        Ok(())
    }
}

/// Would `points` more bring the coins for 30, the tools for 40 points?
fn goods_for(p: &Player, points: i16) -> [bool; 2] {
    [0, 1].map(|k| p.profit[k] == 0 && points > 0 && p.vp + points >= PROFIT_AT[k])
}

/// The Futurists in the middle of an action, with the goods that `points`
/// more bring them there, if any. New goods cannot be exchanged in it.
pub(super) fn after_points(p: &Player, points: i16) -> Option<Player> {
    let [coins, tools] = goods_for(p, points);
    (coins || tools).then(|| {
        let mut p = *p;
        if p.old[0] == NONE {
            p.begin_action();
        }
        p.coins += 4 * coins as i16;
        p.tools += 3 * tools as i16;
        p
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{ask, describe};
    use std::collections::{BTreeMap, BTreeSet};

    /// Random games with every rule in reach, checked after each step.
    #[test]
    fn random_games_use_every_piece() {
        let mut rng = Rng::new(2028);
        let mut used: BTreeMap<String, u32> = BTreeMap::new();
        let mut ids = BTreeSet::new();
        for i in 0..6000 {
            let cfg = Config {
                players: 2 + (i % 4) as u8,
                draft: (i / 4 % NDRAFT) as u8,
                map: (i % 4 == 0 || i % 8 == 1) as u8,
                exp: 1 + (i % 3 == 0) as u8,
            };
            let mut st = State::new(cfg, &mut rng);
            let mut legal = Vec::new();
            let mut steps = 0;
            while !st.over() {
                st.check().unwrap_or_else(|e| panic!("{e}: game {i} step {steps} {:?}", st.top()));
                st.legal(&mut legal);
                assert!(!legal.is_empty(), "nothing to do for {:?}", st.top());
                let names: BTreeSet<String> = legal.iter().map(|&a| describe(&st, a as usize)).collect();
                assert_eq!(names.len(), legal.len(), "{:?} {names:?}", st.top());
                // some goods from nowhere, or random players never get far
                let who = st.to_move();
                if st.top().kind == T_MAIN && rng.below(4) == 0 {
                    let p = &mut st.p[who];
                    p.coins += 4;
                    p.tools += 2;
                    p.books[rng.below(4)] += 1;
                    p.gain_scholars(1);
                    st.legal(&mut legal);
                }
                let few: Vec<u16> = legal
                    .iter()
                    .copied()
                    .filter(|&a| !is_pass(a as usize) && !is_conversion(a as usize) || rng.below(12) == 0)
                    .collect();
                let pool = if few.is_empty() { &legal } else { &few };
                let fresh: Vec<u16> = pool.iter().copied().filter(|&a| a as usize >= NACT_BASE).collect();
                let a = if !fresh.is_empty() && rng.below(2) == 0 { fresh[rng.below(fresh.len())] } else { pool[rng.below(pool.len())] };
                let (t, a) = (st.top(), a as usize);
                ids.insert(a);
                let mut note = |what: &str| *used.entry(what.into()).or_default() += 1;
                if t.kind >= TASK_KINDS as u8 || ask(t).starts_with("free") || ask(t).starts_with("profit") {
                    note(&format!("{} {}", ask(t), if a == A_SKIP { "declined" } else { "" }));
                }
                let before = st.clone();
                st.apply(a);
                let (p, q) = (&before.p[who], &st.p[who]);
                if q.locks < p.locks {
                    note(if a < A_BOOK { "unlock power" } else if BOOKS.has(a) { "unlock book" } else { "unlock special" });
                    assert_eq!(p.locks - q.locks, 1);
                }
                if p.chrono & !q.chrono != 0 {
                    note("projection becomes a building");
                    assert_eq!(q.occ & p.chrono & !q.chrono, p.chrono & !q.chrono);
                }
                if q.bridges == 4 {
                    note("fourth bridge");
                }
                for k in 0..2 {
                    if p.profit[k] != NONE && q.profit[k] == NONE {
                        note(&format!("profit at {} side {}", PROFIT_AT[k], p.profit[k]));
                    }
                }
                steps += 1;
                assert!(steps < 4000, "endless game");
            }
            st.check().unwrap();
        }
        for (k, v) in &used {
            eprintln!("{v:8} {k}");
        }
        let missing: Vec<usize> = (NACT_BASE..NACT).filter(|a| !ids.contains(a)).collect();
        assert!(missing.is_empty(), "never used: {missing:?}");
        assert!(ids.contains(&SPECIALS.act(S_BONUS_CHRONO)));
        assert_eq!(used.len(), 18, "{used:?}");
    }

    #[test]
    fn ids_stay_where_they_were() {
        for (block, old, n) in [
            (INNOVS, A_INNOV, NINNOV),
            (BOOKS, A_BOOK, NBOOKACT),
            (SPECIALS, A_SPECIAL, 16),
            (PASSES, A_PASS, NBONUS),
            (CITIES, A_CITY, NCITY),
            (COMPS, A_COMP, NCOMP),
            (PALACES, A_PALACE, NPALACES),
            (FACTIONS, A_FACTION, NFACTIONS),
            (BONUSES, A_BONUS, NBONUS),
        ] {
            for i in 0..n {
                assert_eq!(block.act(i), old + i);
            }
        }
        let blocks = [
            (INNOVS, XINNOV),
            (BOOKS, XBOOKACT),
            (SPECIALS, NSPECIAL),
            (PASSES, XBONUS),
            (COMPS, XCOMP),
            (PALACES, XPALACES),
            (FACTIONS, XFACTIONS),
            (BONUSES, XBONUS),
            (CITIES, XCITY),
        ];
        let mut seen = vec![0; NACT];
        for (block, n) in blocks {
            for i in 0..n {
                assert_eq!(block.of(block.act(i)), Some(i));
                seen[block.act(i)] += 1;
            }
            assert_eq!((0..NACT + 100).filter(|&a| block.has(a)).count(), n);
        }
        (A_LIBELLA..A_LIBELLA + NLIBELLA).chain(A_FUTURE..A_FUTURE + 3).for_each(|a| seen[a] += 1);
        assert!(seen[NACT_BASE..].iter().all(|&k| k == 1) && seen.iter().all(|&k| k <= 1));
    }
}
