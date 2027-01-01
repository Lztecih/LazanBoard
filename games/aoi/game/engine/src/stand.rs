//! What a position is worth beyond what the network says, learnt from how games
//! really ended.
//!
//! The results of equal players scatter by thirteen points, so a network learns
//! from them only what is large. What it gets wrong by half a point it gets
//! wrong for good: in 130,000 games between two and four times as many samples
//! apart the same errors stood unchanged. A regression over all of these games
//! at once sees them at twenty times their uncertainty. They are about time:
//! pieces left for the round tiles still to come, groups about to become a
//! city, turns left when the others have none, what a tile gives every round.
//!
//! So every seat gets some numbers, a table says for each round what one of them
//! is worth in points, and a search adds that to what the network says about the
//! positions it reaches (`Node::extra`). Only what a seat has more than the
//! others counts. In a finished game nothing is added.

use crate::acts::yearly;
use crate::ahead::{richer, sure};
use crate::data::*;
use crate::hex::*;
use crate::late::fill;
use crate::mcts::{decode, Outcome, Params, NV, PER_POINT};
use crate::net::Gpu;
use crate::record::{read_file, TRIED, VALUED};
use crate::relate::{place, SCIENCE};
use crate::state::*;
use crate::think::evaluate;
use crate::trace::bonus_id;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const USES: [&str; 10] = [
    "2 tools of palace 1", "2 spades of palace 2", "school of palace 3", "guild of palace 4", "2 levels of palace 6",
    "3 coins and book of palace 13", "spade of I1", "scholar of I3", "4 power of C7", "guilds of C17",
];
const PLAIN: [&str; 52] = [
    "spade action left", "bridge action left", "level action left",
    "tile now", "tile next", "tile in two", "tile in three", "tiles last",
    "turns", "turns more than others", "passed", "to move",
    "science next", "science in two", "science later", "science rewards",
    "scholars left", "no scholar left", "guilds left", "schools left", "workshops left",
    "steps to city", "groups near city",
    "own cheap hexes", "shared cheap hexes", "no cheap hex",
    "coins", "tools", "scholars", "power up", "power half up", "books", "keys", "sailing", "terraforming",
    "income coins", "income tools", "income scholars", "income power", "income books",
    "palace next", "university next", "school next", "sailing next", "terraforming next",
    "place in order", "cities", "tile payable", "tile one book short",
    "levels", "science points", "buildings",
];
pub(crate) const HAVE: usize = USES.len() + PLAIN.len();
const BONUS: usize = HAVE + XPALACES;
const INNOV: usize = BONUS + XBONUS;
const COMP: usize = INNOV + XINNOV;
/// How many numbers a seat has.
pub const F: usize = COMP + XCOMP;
/// Rounds, and their mean before them.
const R: usize = 7;

pub fn names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut v: Vec<String> = USES.iter().chain(&PLAIN).map(|x| x.to_string()).collect();
        v.extend((1..=XPALACES).map(|k| format!("palace {k}")));
        v.extend((0..XBONUS).map(|k| format!("bonus {}", bonus_id(k))));
        v.extend((1..=XINNOV).map(|k| format!("innovation I{k}")));
        v.extend((1..=XCOMP).map(|k| format!("competency C{k}")));
        assert_eq!(v.len(), F);
        v
    })
}

/// Is there something that this action for once a round works on?
fn works(st: &State, q: usize, s: usize) -> bool {
    let guild = st.p[q].cnt[GUILD] < SUPPLY[GUILD];
    match s {
        S_PAL_DOWN => guild && st.own_kind(q, SCHOOL),
        S_PAL_GUILD => guild && st.own_kind(q, WORKSHOP),
        S_GUILDS => st.count_kind(q, GUILD) > 0,
        S_BONUS_BRIDGE => st.bridge_spots(q, false).iter().any(|&m| m != 0),
        _ => true,
    }
}

/// About how many more turns a player can fill in this round.
pub(crate) fn turns(st: &State, q: usize) -> f32 {
    turns_with(&st.p[q], if st.p[q].passed { 0 } else { extra(st, q) })
}

/// The same if the `extra` ones are known.
pub(crate) fn turns_with(p: &Player, extra: u32) -> f32 {
    if p.passed {
        return 0.0;
    }
    let build = (p.tools as f32 / 2.0).min(p.coins as f32 / 3.5);
    p.scholars as f32 + (p.books_total() as u32 * 2 / 5) as f32 + build + (p.power_cap() as f32 / 4.0).min(3.0).floor() + extra as f32
}

/// The actions for once a round that are still there, those of the bonus tile and of the faction included.
pub(crate) fn extra(st: &State, q: usize) -> u32 {
    let p = &st.p[q];
    let left = |s: usize| p.used >> s & 1 == 0;
    let lent = [(RB_SPADE, S_BONUS_SPADE), (RB_BRIDGE, S_BONUS_BRIDGE), (RB_LEVEL, S_BONUS_LEVEL), (RB_CHRONO, S_BONUS_CHRONO)];
    let lent = lent.iter().any(|&(b, s)| p.bonus == b && left(s) && works(st, q, s)) as u32 + (p.faction == PHILOSOPHERS && left(S_PHILO)) as u32;
    once(st, q)[1].count_ones() + lent
}

/// The actions for once a round of `USES` that a player has, a bit for each,
/// and those of them that can still be used in this round.
pub(crate) fn once(st: &State, q: usize) -> [u32; 2] {
    let p = &st.p[q];
    let mut has = (p.has_innov(IN_DEUS) as u32) << S_DEUS | (p.has_innov(IN_PROF) as u32) << S_PROF;
    has |= (p.has_comp(CP_POWER) as u32) << S_COMP_POWER | (p.has_comp(CP_GUILDS) as u32) << S_GUILDS;
    has |= match p.palace {
        _ if !p.palace_on => 0,
        1 => 1 << S_PAL_TOOLS,
        2 => 1 << S_PAL_SPADES,
        3 => 1 << S_PAL_DOWN,
        4 => 1 << S_PAL_GUILD,
        6 => 1 << S_PAL_LEVELS,
        13 => 1 << S_PAL_BOOK,
        _ => 0,
    };
    let mut left = if p.passed { 0 } else { has & !p.used };
    for s in [S_PAL_DOWN, S_PAL_GUILD, S_GUILDS] {
        if left >> s & 1 == 1 && !works(st, q, s) {
            left ^= 1 << s;
        }
    }
    [has, left]
}

/// What buildings count for on the way to a city, added up.
#[derive(Clone, Copy, Default)]
pub(crate) struct Worth {
    /// Buildings, with their annexes.
    pub count: i32,
    /// Power, with that of the bridges.
    pub power: i32,
    /// Own Workshops.
    pub shops: i32,
    /// Is there a Guild or a School, own ones only, a University, a Monument? A bit for each kind.
    has: u32,
}

impl Worth {
    #[inline(always)]
    pub fn has(&self, k: usize) -> bool {
        self.has >> k & 1 == 1
    }

    /// Buildings that make a city of these.
    #[inline(always)]
    pub fn need(&self) -> i32 {
        if self.has(MONUMENT) { 2 } else { 4 - self.has(UNIVERSITY) as i32 }
    }

    #[inline(always)]
    pub fn and(self, o: &Worth) -> Worth {
        Worth { count: self.count + o.count, power: self.power + o.power, shops: self.shops + o.shops, has: self.has | o.has }
    }
}

/// What a player has for the way to a city, besides the hexes.
#[derive(Clone, Copy, Default, PartialEq)]
struct Kit {
    /// Power that makes a city.
    value: i32,
    annex: i32,
    /// Buildings that can go up without an upgrade before.
    left: i32,
    /// Guilds in the supply, and whether there is a School, a University, a Palace.
    guilds: i32,
    school: bool,
    university: bool,
    palace: bool,
}

/// A way to a city: the actions it takes, the buildings that are missing, and
/// the power, but for what upgrades bring.
struct Try {
    n: i32,
    more: i32,
    power: i32,
}

impl Kit {
    fn of(p: &Player) -> Kit {
        let spare = |k: usize| (SUPPLY[k] - p.cnt[k]) as i32;
        Kit {
            value: city_value(p),
            annex: p.annex as i32,
            left: p.annex as i32 + spare(WORKSHOP),
            guilds: spare(GUILD),
            school: spare(SCHOOL) > 0,
            university: spare(UNIVERSITY) > 0,
            palace: spare(PALACE) > 0,
        }
    }

    /// The ways from buildings worth `w` once `k` new ones stand: with those there are, and with a University.
    #[inline(always)]
    fn tries(&self, w: &Worth, k: i32) -> [Try; 2] {
        let need = w.need();
        let (more, power) = (need - w.count - k, self.value - w.power - k);
        // powers that upgrades bring; a new Workshop can become a Guild as well
        let guilds = w.shops.min(self.guilds);
        let ups = guilds + (self.palace && (w.has(GUILD) || guilds > 0)) as i32 + (self.university && w.has(SCHOOL)) as i32;
        let go = |first: i32, more: i32, power: i32, ups: i32| Try {
            // without a Workshop left one on the map has to become a Guild first
            n: (k + first + (more + (more - self.left).max(0)).max(power).max(0)).max(1),
            more,
            power: power - ups,
        };
        // with a University three are enough: made from a School, a Guild or a Workshop
        let from = if w.has(SCHOOL) { 1 } else if w.has(GUILD) && self.school { 2 } else if guilds > 0 && self.school { 3 } else { 0 };
        let high = if self.university && need == 4 && from > 0 {
            go(from, more - 1, power - (from + 1) / 2, ups - (from != 2) as i32)
        } else {
            Try { n: i32::MAX, more: 0, power: 0 }
        };
        [go(0, more, power, ups), high]
    }

    /// The fewest actions, if there are hexes for them.
    #[inline(always)]
    fn least(&self, w: &Worth, k: i32) -> i32 {
        let [a, b] = self.tries(w, k);
        a.n.min(b.n)
    }
}

/// A group of buildings: its hexes, those beside it, and what it is worth.
#[derive(Clone, Copy, Default)]
pub(crate) struct Block {
    pub hexes: Mask,
    pub by: Mask,
    pub worth: Worth,
    pub size: i32,
    /// The fewest actions that make a city of it, and as many free hexes as are enough for them.
    least: i32,
    asks: i32,
    /// Would one more Workshop make a city of it, a Guild, a Palace, a University? A bit for each.
    ups: u32,
}

impl Block {
    /// The one of these hexes, without its worth.
    fn new(st: &State, q: usize, hexes: Mask) -> Block {
        Block { hexes, by: st.beside(q, hexes), size: hexes.count_ones() as i32, ..Block::default() }
    }

    /// What hangs on nothing but the worth and what the player has.
    #[inline(always)]
    fn judge(&mut self, kit: &Kit) {
        let w = &self.worth;
        let [a, b] = kit.tries(w, 0);
        let t = if b.n < a.n { b } else { a };
        (self.least, self.asks) = (t.n, t.more.max(t.power));
        // each of them brings one power more
        self.ups = if w.power + 1 < kit.value {
            0
        } else {
            let full = w.count >= w.need();
            (w.count + 1 >= w.need()) as u32
                | ((full && w.shops > 0) as u32) << 1
                | ((full && w.has(GUILD)) as u32) << 2
                | ((w.count >= w.need().min(3) && w.has(SCHOOL)) as u32) << 3
        };
    }
}

/// What an action has done to the buildings of a player: put one on `new`, laid a
/// bridge between the two `ends`, or neither; changed the kind of `other` ones,
/// and made a `city` of some.
pub(crate) struct Step {
    pub new: Mask,
    pub ends: Mask,
    pub other: Mask,
    pub city: Mask,
}

/// The groups of a player and how they stand on the way to a city.
pub(crate) struct Blocks {
    /// First those that are no city, then those of which only a part is said to
    /// be one, then the cities. By the rules there are none of the second kind,
    /// but a table that is read in may have them.
    b: [Block; 32],
    all: usize,
    sum: Sum,
}

/// What all groups are together.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sum {
    /// How many are no city, those that are one in part included or not.
    open: usize,
    part: usize,
    kit: Kit,
    /// Buildings in the open ones, and in the largest group of all.
    pub size: i32,
    pub largest: i32,
    /// The highest power of an open one, and what all that are no cities are worth together.
    top: i32,
    total: Worth,
    /// Hexes beside an open one, beside two of them, and beside what is a city in part.
    pub once: Mask,
    pub twice: Mask,
    pub mixed: Mask,
    /// Hexes beside an own city: a building there joins that one.
    pub shut: Mask,
    /// Hexes where one more Workshop makes a city of an open one by itself.
    pub ripe: Mask,
    /// The `ups` of all open ones.
    pub ups: u32,
}

impl std::ops::Deref for Blocks {
    type Target = Sum;
    fn deref(&self) -> &Sum {
        &self.sum
    }
}

impl Blocks {
    pub fn none() -> Blocks {
        Blocks { b: [Block::default(); 32], all: 0, sum: Sum::default() }
    }

    pub fn new(st: &State, q: usize) -> Blocks {
        let mut out = Blocks::none();
        out.find(st, q);
        out
    }

    #[inline(always)]
    fn push(&mut self, b: &Block) {
        self.b[self.all] = *b;
        self.all += 1;
    }

    /// Those of a position.
    pub fn find(&mut self, st: &State, q: usize) {
        let kit = Kit::of(&st.p[q]);
        let groups = st.groups(q);
        let block = |g: Mask| {
            let mut b = Block::new(st, q, g);
            b.worth = worth(st, q, g);
            b.judge(&kit);
            b
        };
        let (city, mut parts) = (st.p[q].occ & st.city, false);
        self.all = 0;
        for &g in groups.iter() {
            if g & city == 0 {
                self.push(&block(g));
            } else {
                parts |= g & !city != 0;
            }
        }
        let open = self.all;
        if parts {
            groups.iter().filter(|&&g| g & city != 0 && g & !city != 0).for_each(|&g| self.push(&block(g)));
        }
        let part = self.all;
        groups.iter().filter(|&&g| g & !city == 0).for_each(|&g| self.push(&Block::new(st, q, g)));
        self.sum_up(open, part, kit);
        if parts {
            self.sum.shut = st.beside(q, city);
        }
    }

    /// Those of a position that is a `step` away from the one of `old`. Says no if
    /// it takes more than this to tell them.
    pub fn find_after(&mut self, old: &Blocks, st: &State, q: usize, step: &Step) -> bool {
        if old.part > old.open {
            return false;
        }
        let kit = Kit::of(&st.p[q]);
        // the others are judged as before, if the player still has what counts for them: no more than so
        // many Workshops, or Guilds are missing
        let (left, guilds) = (kit.left.min(old.kit.left), kit.guilds.min(old.kit.guilds));
        let fits = (left >= 4 || kit.left == old.kit.left) && Kit { guilds: old.kit.guilds, left: old.kit.left, ..kit } == old.kit;
        let most = if !fits { -1 } else if kit.guilds == old.kit.guilds { i32::MAX } else { guilds };
        let follow = |b: &mut Block| {
            let new = b.hexes & step.other != 0;
            if new {
                b.worth = worth(st, q, b.hexes);
            }
            if new || b.worth.shops > most {
                b.judge(&kit);
            }
        };
        if step.new | step.ends | step.city == 0 {
            // an upgrade: the groups are the same, but one is worth something else
            self.all = old.all;
            self.b[..old.all].copy_from_slice(&old.b[..old.all]);
            self.b[..old.open].iter_mut().for_each(follow);
            self.sum = Sum { kit, ..old.sum };
            self.weigh();
            return true;
        }
        // the new building or bridge makes one group of all that it touches
        let joins = |b: &Block| b.by & step.new | b.hexes & step.ends != 0;
        let one = old.all().iter().filter(|b| joins(b)).fold(step.new, |m, b| m | b.hexes);
        // groups are a city as a whole or not at all
        let city = one & st.city != 0;
        if city && one & !st.city != 0 {
            return false;
        }
        self.all = 0;
        if one != 0 && !city {
            let mut b = Block::new(st, q, one);
            b.worth = worth(st, q, one);
            b.judge(&kit);
            self.push(&b);
        }
        for b in old.open().iter().filter(|b| !joins(b) && b.hexes & step.city == 0) {
            self.push(b);
            follow(&mut self.b[self.all - 1]);
        }
        let open = self.all;
        if city {
            self.push(&Block::new(st, q, one));
        }
        if step.city & !one != 0 {
            for b in old.open().iter().filter(|b| !joins(b) && b.hexes & step.city != 0) {
                if b.hexes & !st.city != 0 {
                    return false;
                }
                self.push(b);
            }
        }
        old.b[old.part..old.all].iter().filter(|b| !joins(b)).for_each(|b| self.push(b));
        self.sum_up(open, open, kit);
        true
    }

    /// Work out what they are together: `open` ones, those before `part` a city in part, then the cities.
    fn sum_up(&mut self, open: usize, part: usize, kit: Kit) {
        let (mut size, mut largest) = (0, 0);
        let (mut once, mut twice, mut mixed, mut shut) = (0, 0, 0, 0);
        for b in &self.b[..open] {
            size += b.size;
            largest = largest.max(b.size);
            twice |= once & b.by;
            once |= b.by;
        }
        for b in &self.b[open..part] {
            largest = largest.max(b.size);
            mixed |= b.by;
        }
        for b in &self.b[part..self.all] {
            largest = largest.max(b.size);
            shut |= b.by;
        }
        let s = &mut self.sum;
        (s.open, s.part, s.kit, s.size, s.largest) = (open, part, kit, size, largest);
        (s.once, s.twice, s.mixed, s.shut) = (once, twice, mixed, shut);
        self.weigh();
    }

    /// The part of it that hangs on what they are worth.
    fn weigh(&mut self) {
        let (mut top, mut total, mut ripe, mut ups) = (0, Worth::default(), 0, 0);
        for b in &self.b[..self.sum.open] {
            top = top.max(b.worth.power);
            total = total.and(&b.worth);
            ripe |= if b.ups & 1 == 1 { b.by } else { 0 };
            ups |= b.ups;
        }
        for b in &self.b[self.sum.open..self.sum.part] {
            total = total.and(&b.worth);
        }
        let s = &mut self.sum;
        (s.top, s.total, s.ripe, s.ups) = (top, total, ripe, ups);
    }

    /// Does one more Workshop make a city of buildings worth so much?
    pub fn is_ripe(&self, w: &Worth) -> bool {
        w.count + 1 >= w.need() && w.power + 1 >= self.kit.value
    }

    /// How many groups there are.
    pub fn groups(&self) -> usize {
        self.all
    }

    /// Size of the largest group of buildings within reach of each other.
    pub fn area(&self, st: &State, q: usize) -> u8 {
        if st.only_sails(q) {
            return st.sailed_area(st.p[q].range(), self.all, |i| (self.b[i].hexes, self.b[i].by));
        }
        let mut groups = [0; 32];
        self.b[..self.all].iter().zip(&mut groups).for_each(|(b, g)| *g = b.hexes);
        st.area_of(q, &groups[..self.all])
    }

    /// Are these, found for `st`, those of `b` as well? The same buildings and bridges are, which
    /// only ever become more, as long as they count for the same.
    pub fn hold(&self, st: &State, b: &State, q: usize) -> bool {
        let of = |s: &State| (s.p[q].occ, s.city, s.neutral, s.annex, s.n_bridge, s.p[q].innov, s.p[q].palace_on);
        of(st) == of(b) && st.kinds == b.kinds
    }

    /// All of them, first those that are no city yet.
    pub fn all(&self) -> &[Block] {
        &self.b[..self.all]
    }

    /// Those that are no city yet.
    pub fn open(&self) -> &[Block] {
        &self.b[..self.open]
    }

    /// Those that buildings on these hexes would join, as one.
    pub fn at(&self, hexes: Mask) -> Block {
        let join = |a: Block, b: &Block| Block { hexes: a.hexes | b.hexes, by: a.by | b.by, worth: a.worth.and(&b.worth), ..a };
        self.b[..self.part].iter().filter(|b| b.by & hexes != 0).fold(Block::default(), join)
    }

    /// The highest power among those that are no city yet.
    pub fn power(&self) -> u8 {
        self.top as u8
    }
}

fn worth(st: &State, q: usize, g: Mask) -> Worth {
    let own = g & !st.neutral;
    let has = [(GUILD, own), (SCHOOL, own), (UNIVERSITY, g), (MONUMENT, g)];
    Worth {
        count: (g.count_ones() + (g & st.annex).count_ones()) as i32,
        power: (st.power_sum(g) + st.bridge_power(q, g)) as i32,
        shops: (own & st.kinds[WORKSHOP]).count_ones() as i32,
        has: has.iter().fold(0, |m, &(k, g)| m | ((g & st.kinds[k] != 0) as u32) << k),
    }
}

/// Power that makes a city.
pub(crate) fn city_value(p: &Player) -> i32 {
    if p.palace_is(8) { 6 } else { 7 }
}

/// Actions to the next city (6: far, or no way at all), and how many groups are
/// within two.
pub fn city(st: &State, q: usize) -> (f32, f32) {
    way(st, q, &Blocks::new(st, q))
}

/// The hexes for the way to a city.
struct Way<'a> {
    st: &'a State,
    q: usize,
    kit: Kit,
    /// Where a building makes a group larger: beside an own city it only joins that one.
    free: Mask,
}

impl Way<'_> {
    /// Actions that make a city of the buildings in `b`, once those on the hexes
    /// `new` stand; `most` if it takes as many or more.
    fn steps(&self, b: &Block, new: Mask, most: i32) -> i32 {
        let guilds = self.kit.guilds - b.worth.shops.min(self.kit.guilds);
        let mut n = most;
        for t in self.kit.tries(&b.worth, new.count_ones() as i32) {
            if t.n < n && self.room(b.by, new, |hexes| t.more.max(t.power - hexes.min(guilds)) <= hexes + self.kit.annex) {
                n = t.n;
            }
        }
        n
    }

    /// Are the free hexes within three steps enough? Mostly those of the first are.
    fn room(&self, by: Mask, new: Mask, enough: impl Fn(i32) -> bool) -> bool {
        let free = self.free & !new;
        let mut hexes = by & free;
        for _ in 0..2 {
            if enough(hexes.count_ones() as i32) {
                return true;
            }
            hexes |= self.st.beside(self.q, hexes) & free;
        }
        enough(hexes.count_ones() as i32)
    }
}

/// `city`, if the groups are known.
pub(crate) fn way(st: &State, q: usize, own: &Blocks) -> (f32, f32) {
    let way = Way { st, q, kit: Kit::of(&st.p[q]), free: st.m().land & !st.closed(q) & !own.shut };
    let known = way.kit == own.kit;
    let (mut best, mut close) = (6, 0);
    for b in own.open() {
        let enough = || b.asks <= (b.by & way.free).count_ones() as i32 + way.kit.annex;
        // ways as long as the best are not looked at
        let n = if known && (b.least >= best.max(3) || enough()) { b.least } else { way.steps(b, 0, best.max(3)) };
        best = best.min(n);
        close += (n <= 2) as i32;
    }
    // a building between two of them joins them, and brings itself and one power
    if best > 1 {
        for x in Bits(own.twice & way.free) {
            best = way.steps(&own.at(bit(x)), 0, best);
        }
    }
    // so do two in a row, if the second touches a group the first does not
    if best > 2 && own.part > 1 && way.kit.least(&own.total, 2) < best {
        let sites = own.once & way.free;
        for b in &own.b[..own.part] {
            let second = b.by & sites;
            for x in Bits(st.beside(q, second) & sites & !b.by) {
                let near = st.beside_one(q, x);
                for y in Bits(near & second & !(bit(x + 1) - 1)) {
                    let new = bit(x) | bit(y);
                    let mut all = own.at(new);
                    all.by |= near | st.beside_one(q, y);
                    best = way.steps(&all, new, best);
                }
            }
        }
    }
    // groups that get there only together count as one
    (best as f32, close.max((best <= 2) as i32) as f32)
}

pub(crate) fn reward(r: u8) -> f32 {
    match r {
        RW_SCHOLAR => 3.0,
        RW_BOOK => 2.0,
        RW_SPADE => 2.5,
        RW_TOOL => 1.7,
        RW_COIN => 0.6,
        _ => 1.0,
    }
}

/// How often each of `USES` can still be used until the end of the game.
#[inline]
pub(crate) fn uses(st: &State, q: usize) -> [f32; USES.len()] {
    let [has, left] = once(st, q);
    [S_PAL_TOOLS, S_PAL_SPADES, S_PAL_DOWN, S_PAL_GUILD, S_PAL_LEVELS, S_PAL_BOOK, S_DEUS, S_PROF, S_COMP_POWER, S_GUILDS]
        .map(|s| if has >> s & 1 == 1 { (6 - st.round) as f32 + (left >> s & 1) as f32 } else { 0.0 })
}

/// Tell the numbers of every seat: `say(seat, number, how much)`.
#[inline]
pub(crate) fn each(st: &State, mut say: impl FnMut(usize, usize, f32)) {
    let (n, round) = (st.n(), st.round as usize);
    let (mut near, mut time) = ([0; MAXP], [0f32; MAXP]);
    for q in 0..n {
        let home = st.p[q].home;
        if home < 7 {
            let land = (0..7u8).filter(|&t| spades_between(t, home) <= 1).fold(0, |m, t| m | st.terr[t as usize]);
            near[q] = st.targets(q, MODE_NORMAL) & land;
        }
        time[q] = turns(st, q);
    }
    let mover = if st.over() { MAXP } else { st.to_move() };
    for q in 0..n {
        let p = &st.p[q];
        let mut at = 0;
        let mut num = |x: f32| {
            if x != 0.0 {
                say(q, at, x);
            }
            at += 1;
        };
        // how often a thing for once a round can still be used
        let left = |s: usize| p.used >> s & 1 == 0 && !p.passed;
        uses(st, q).into_iter().for_each(&mut num);
        for (tile, s) in [(RB_SPADE, S_BONUS_SPADE), (RB_BRIDGE, S_BONUS_BRIDGE), (RB_LEVEL, S_BONUS_LEVEL)] {
            num((p.bonus == tile && left(s) && works(st, q, s)) as u8 as f32);
        }
        // points the pieces still allow under the round tiles
        let others = (0..n).filter(|&k| k != q).fold(0, |m, k| m | near[k]);
        let cheap = near[q].count_ones() as f32;
        let (steps, close) = city(st, q);
        let piece = |k: usize| (SUPPLY[k] as f32 - p.cnt[k] as f32).max(0.0);
        // spades and levels there are without tools and scholars
        let once = |has: bool, s: usize| (has && left(s)) as u8 as f32;
        let power = |k: usize| (st.used_power >> k & 1 == 0 && p.can_pay(0, 0, POWER_COST[k] as i16 - (p.faction == ILLUSIONISTS) as i16, 0)) as u8 as f32;
        let book = |k: usize| (st.book_actions.contains(&(k as u8)) && st.used_book >> k & 1 == 0 && p.books_total() >= BOOK_COST[k]) as u8 as f32;
        let spades = once(p.bonus == RB_SPADE, S_BONUS_SPADE) + once(p.has_innov(IN_DEUS), S_DEUS) + 2.0 * once(p.palace_is(2), S_PAL_SPADES);
        let spades = spades + power(PA_SPADE1).max(2.0 * power(PA_SPADE2)) + 3.0 * book(BA_SPADES);
        let levels = once(p.bonus == RB_LEVEL, S_BONUS_LEVEL) + 2.0 * once(p.palace_is(6), S_PAL_LEVELS) + 2.0 * book(BA_LEVELS);
        let room = |event: u8| {
            let x = match event {
                EV_WORKSHOP => piece(WORKSHOP).min(cheap),
                EV_BORDER => piece(WORKSHOP).min((near[q] & st.m().border).count_ones() as f32),
                EV_SPADE => (p.tools as f32 / p.spade_rate() as f32).floor() + spades,
                EV_GUILD => piece(GUILD).min(p.cnt[WORKSHOP] as f32),
                EV_SCHOOL => piece(SCHOOL).min(p.cnt[GUILD] as f32),
                EV_BIG => piece(PALACE) + piece(UNIVERSITY),
                EV_LEVEL => 2.0 * p.scholars as f32 + levels,
                EV_TRACK => 5.0 - p.sail.min(3) as f32 - p.tf.min(2) as f32,
                EV_INNOVATION => 3.0 - p.n_innov.min(3) as f32,
                EV_CITY => close,
                _ => 0.0,
            };
            x.min(3.0)
        };
        for k in 0..5 {
            let r = if k == 4 { 6 } else { round + k };
            // who has passed gets no more points in this round
            if r > 6 || k > 0 && k < 4 && r == 6 || r == round && p.passed {
                num(0.0);
                continue;
            }
            let t = &ROUND_TILES[st.round_tiles[r - 1] as usize];
            let mut x = room(t.event) * t.vp as f32;
            if r == 6 {
                let f = FINAL_TILES[st.final_tile as usize];
                x += room(f.0) * f.1 as f32;
            }
            num(x / 5.0);
        }
        // time
        let most = (0..n).filter(|&k| k != q).map(|k| time[k]).fold(0.0, f32::max);
        num(time[q] / 4.0);
        num((time[q] - most) / 4.0);
        num(p.passed as u8 as f32);
        num((q == mover) as u8 as f32);
        // rewards for science
        let more = if p.faction == BLESSED { 3 } else { 0 };
        let (mut soon, mut late, mut worth) = ([0f32; 2], 0.0, 0.0);
        for r in round..=5 {
            let t = &ROUND_TILES[st.round_tiles[r - 1] as usize];
            let x = ((p.sci[t.disc] + more) / t.per) as f32;
            match r - round {
                0 => {}
                k @ 1..=2 => soon[k - 1] = x,
                _ => late += x,
            }
            worth += x * reward(t.reward);
        }
        num(soon[0] / 2.0);
        num(soon[1] / 2.0);
        num(late / 2.0);
        num(worth / 5.0);
        // what runs out
        let scholars = p.scholars_left() as f32;
        num(scholars / 4.0);
        num((scholars < 1.0) as u8 as f32);
        num(piece(GUILD) / 2.0);
        num(piece(SCHOOL) / 2.0);
        num(piece(WORKSHOP) / 4.0);
        num(steps / 3.0);
        num(close);
        num((near[q] & !others).count_ones() as f32 / 3.0);
        num((near[q] & others).count_ones() as f32 / 3.0);
        num((near[q] == 0) as u8 as f32);
        // goods
        num(p.coins as f32 / 5.0);
        num(p.tools as f32 / 3.0);
        num(p.scholars as f32 / 2.0);
        num(p.bowl[2] as f32 / 4.0);
        num(p.bowl[1] as f32 / 4.0);
        num(p.books_total() as f32 / 3.0);
        num(p.keys as f32);
        num(p.sail as f32);
        num(p.tf as f32);
        // without the bonus tile that goes back at the pass
        let (coins, mut tools, men, power, mut books, _) = if round < 6 { sure(p, &st.income_of(q)) } else { (0, 0, 0, 0, 0, 0) };
        if p.faction == FUTURISTS && round < 6 && round % 2 == 1 {
            match p.future[round / 2] {
                0 => tools += 2,
                1 => books += 2,
                _ => {}
            }
        }
        num(coins as f32 / 5.0);
        num(tools as f32 / 3.0);
        num(men as f32);
        num(power as f32 / 4.0);
        num(books as f32);
        // what can be paid after the next income
        if round < 6 {
            let then = richer(st, q, &sure(p, &yearly(st, q)));
            let man = then.scholars > 0;
            num((p.cnt[PALACE] == 0 && p.cnt[GUILD] > 0 && then.can_pay(4, 6, 0, 0)) as u8 as f32);
            num((p.cnt[UNIVERSITY] == 0 && p.cnt[SCHOOL] > 0 && then.can_pay(5, 8, 0, 0)) as u8 as f32);
            num((p.cnt[SCHOOL] < SUPPLY[SCHOOL] && p.cnt[GUILD] > 0 && then.can_pay(3, 5, 0, 0)) as u8 as f32);
            num((p.sail < 3 && man && then.can_pay(0, 4, 0, 1)) as u8 as f32);
            num((p.tf < 2 && man && then.can_pay(1, st.terra_coins(q), 0, 1)) as u8 as f32);
        } else {
            (0..5).for_each(|_| num(0.0));
        }
        num((0..n).position(|k| st.order[k] as usize == q).unwrap_or(0) as f32 / 4.0);
        num(p.city_count() as f32);
        let (mut short, mut paid) = (9, false);
        if p.n_innov < 3 {
            // the price is that of a class of tiles
            let mut asked = 0u8;
            for i in (0..XINNOV).filter(|&i| st.innov_at[i] != NONE) {
                let class = st.innov_at[i];
                if asked >> class & 1 == 0 {
                    asked |= 1 << class;
                    let books = st.books_missing(q, class);
                    short = short.min(books);
                    paid |= books == 0 && st.can_pay_innovation(q, class);
                }
            }
        }
        num(paid as u8 as f32);
        num((short == 1) as u8 as f32);
        num(p.sci.iter().sum::<u8>() as f32 / 5.0);
        let mut points = 0;
        for d in 0..4 {
            let mut v = [0u8; MAXP];
            let mut m = 0;
            for k in (0..n).filter(|&k| k != q) {
                v[m] = st.p[k].sci[d];
                m += 1;
            }
            if n == 2 {
                v[m] = st.ghost[d];
                m += 1;
            }
            points += place(p.sci[d], &v[..m], &SCIENCE);
        }
        num(points as f32 / 5.0);
        num(p.occ.count_ones() as f32 / 3.0);
        debug_assert_eq!(at, HAVE);
        // what it has
        if p.palace_on && p.palace > 0 {
            say(q, HAVE + p.palace as usize - 1, 1.0);
        }
        if (p.bonus as usize) < XBONUS {
            say(q, BONUS + p.bonus as usize, 1.0);
        }
        let bits = |mut m: u32, from: usize, say: &mut dyn FnMut(usize, usize, f32)| {
            while m != 0 {
                say(q, from + m.trailing_zeros() as usize, 1.0);
                m &= m - 1;
            }
        };
        bits(p.innov, INNOV, &mut say);
        bits(p.comps, COMP, &mut say);
    }
}

/// Is anything known about positions like this one?
#[inline]
pub(crate) fn known(st: &State) -> bool {
    st.phase == PH_ACTION && (1..=6).contains(&st.round) && !st.over()
}

/// Points for each number in each round.
#[derive(Clone, Debug, PartialEq)]
pub struct Stand {
    w: Vec<[f32; F]>,
    empty: bool,
}

impl Default for Stand {
    fn default() -> Stand {
        Stand { w: vec![[0.0; F]; R], empty: true }
    }
}

/// More than this is a mistake in the measurement.
const MOST: f32 = 6.0;

impl Stand {
    pub fn is_empty(&self) -> bool {
        self.empty
    }

    /// By how many points the margin of every seat is better than it looks.
    pub fn of(&self, st: &State) -> [f32; MAXP] {
        let mut s = [0f32; MAXP];
        if self.empty || !known(st) {
            return s;
        }
        let w = &self.w[st.round as usize];
        each(st, |q, k, x| s[q] += w[k] * x);
        margins(&mut s, st.n());
        s
    }

    /// Take only this share of it for true.
    pub fn believe(&mut self, share: f32) {
        self.w.iter_mut().flatten().for_each(|x| *x *= share);
        self.empty = share == 0.0;
    }

    /// A line of a table: points, round and number.
    pub fn read(&mut self, points: f32, what: &str) {
        let Some((round, name)) = what.trim().split_once(' ') else { return };
        let Some(r) = round.strip_prefix('r').and_then(|r| r.parse::<usize>().ok()).filter(|r| (1..R).contains(r)) else { return };
        // a number this version does not know any more is no harm
        if let Some(k) = names().iter().position(|n| n == name) {
            self.w[r][k] = points.clamp(-MOST, MOST);
            self.empty = false;
        }
    }

    pub fn write(&self, o: &mut String) {
        for r in 1..R {
            for (x, name) in self.w[r].iter().zip(names()) {
                if x.abs() >= 5e-4 {
                    let _ = writeln!(o, "{x:+.3} stand r{r} {name}");
                }
            }
        }
    }
}

/// From points to by how much they are more than the mean of the others.
#[inline]
fn margins(s: &mut [f32; MAXP], n: usize) {
    let sum: f32 = s[..n].iter().sum();
    let share = 1.0 / (n - 1) as f32;
    for x in &mut s[..n] {
        *x -= (sum - *x) * share;
    }
}

/// The sums for a regression in one round.
#[derive(Clone)]
struct Sums {
    xx: Vec<f64>,
    xy: Vec<f64>,
    yy: f64,
    count: f64,
}

impl Sums {
    fn new() -> Sums {
        Sums { xx: vec![0.0; F * F], xy: vec![0.0; F], yy: 0.0, count: 0.0 }
    }

    fn add(&mut self, x: &[f32; F], y: f32) {
        let some: Vec<usize> = (0..F).filter(|&i| x[i] != 0.0).collect();
        for &i in &some {
            self.xy[i] += (x[i] * y) as f64;
            for &j in &some {
                self.xx[i * F + j] += (x[i] * x[j]) as f64;
            }
        }
        self.yy += (y * y) as f64;
        self.count += 1.0;
    }

    fn join(&mut self, o: &Sums) {
        self.yy += o.yy;
        self.count += o.count;
        self.xx.iter_mut().zip(&o.xx).for_each(|(a, b)| *a += b);
        self.xy.iter_mut().zip(&o.xy).for_each(|(a, b)| *a += b);
    }

    /// x'y and x'x of what these points say.
    fn against(&self, w: &[f32; F]) -> (f64, f64) {
        let xy = (0..F).map(|i| w[i] as f64 * self.xy[i]).sum();
        let xx = (0..F).map(|i| w[i] as f64 * (0..F).map(|j| self.xx[i * F + j] * w[j] as f64).sum::<f64>()).sum();
        (xy, xx)
    }
}

/// Every seat of a position is one row, and some positions of a game share its
/// luck: so many rows are worth one.
const ALIKE: f64 = 6.0;
/// What one spread of a number is expected to be worth, in points: in all
/// rounds alike, and how much more or less in one of them.
const SPREAD: [f64; 2] = [0.35, 0.18];

/// The points that fit best: a part for all rounds and one for each.
fn solve(sums: &[Sums], spread: [f64; 2]) -> Stand {
    let whole = sums.iter().fold(Sums::new(), |mut a, b| {
        a.join(b);
        a
    });
    let noise = whole.yy / whole.count.max(1.0) * ALIKE;
    let size = R * F;
    let mut a = vec![0f64; size * size];
    let mut b = vec![0f64; size];
    let var: Vec<f64> = (0..F).map(|i| (whole.xx[i * F + i] / whole.count.max(1.0)).max(1e-6)).collect();
    for r in 0..R {
        let from = if r == 0 { &whole } else { &sums[r] };
        for i in 0..F {
            b[r * F + i] = from.xy[i];
            for j in 0..F {
                let x = from.xx[i * F + j];
                a[(r * F + i) * size + r * F + j] = x;
                if r > 0 {
                    a[i * size + r * F + j] = x;
                    a[(r * F + i) * size + j] = x;
                }
            }
            // half a point at most for what hardly ever changes
            let s = (spread[(r > 0) as usize] / var[i].sqrt()).min(8.0 * spread[(r > 0) as usize]);
            a[(r * F + i) * size + r * F + i] += noise / (s * s);
        }
    }
    let x = cholesky(&mut a, &b);
    let mut out = Stand { w: vec![[0.0; F]; R], empty: false };
    for r in 1..R {
        for i in 0..F {
            out.w[r][i] = ((x[i] + x[r * F + i]) as f32).clamp(-MOST, MOST);
        }
    }
    out
}

fn cholesky(a: &mut [f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        for j in 0..=i {
            let (head, tail) = a.split_at_mut(i * n);
            let s: f64 = if i == j {
                tail[..j].iter().map(|x| x * x).sum()
            } else {
                tail[..j].iter().zip(&head[j * n..j * n + j]).map(|(x, y)| x * y).sum()
            };
            let x = tail[j] - s;
            tail[j] = if i == j { x.max(1e-9).sqrt() } else { x / head[j * n + j] };
        }
    }
    let mut x = b.to_vec();
    for i in 0..n {
        let s: f64 = (0..i).map(|k| a[i * n + k] * x[k]).sum();
        x[i] = (x[i] - s) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| a[k * n + i] * x[k]).sum();
        x[i] = (x[i] - s) / a[i * n + i];
    }
    x
}

/// What the forecast for a position is held against.
#[derive(Clone, Copy, Debug)]
pub enum Against {
    /// How its game ended.
    End,
    /// What the training makes the network learn instead: lambda, and how much
    /// the end counts for winning and place and for the points (`replay.rs`).
    Taught(f32, [f32; 2]),
}

/// A position of a stored game, and what every seat got in the end.
struct Spot {
    st: State,
    legal: Vec<u16>,
    end: [f32; MAXP],
}

/// Which games to look at: all, or those without or with the expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Games {
    All,
    Base,
    Extra,
}

/// One in `every` positions of the games of a file.
fn spots(path: &str, every: usize, seed: usize, against: Against, games: Games) -> Vec<Spot> {
    let util = Params::default().util;
    let mut out = vec![];
    let mut count = seed;
    for g in read_file(path).unwrap_or_default() {
        if games != Games::All && (games == Games::Extra) != (g.setup.cfg.exp > 0) || !g.sound() {
            continue;
        }
        let mut st = State::from_setup(&g.setup);
        let n = st.n();
        let mut end: Outcome = [0.0; NV];
        for (q, (w, p, s)) in crate::encode::results(&g.vp).into_iter().enumerate() {
            (end[q], end[5 + q], end[10 + q]) = (w, p, s);
        }
        // what comes of something tried out says nothing about the positions before
        let mut ends = vec![(usize::MAX, util.of(&end, n))];
        if let Against::Taught(lambda, mix) = against {
            let (mut soon, mut last) = (end, end);
            for r in g.recs.iter().rev() {
                if r.flags & TRIED != 0 {
                    (soon, last) = (r.value, r.value);
                }
                let mixed: Outcome = std::array::from_fn(|k| {
                    let m = mix[k / 10];
                    m * last[k] + (1.0 - m) * soon[k]
                });
                ends.push((r.step as usize + 1, util.of(&mixed, n)));
                if r.flags & VALUED != 0 {
                    for k in 0..NV {
                        soon[k] = lambda * soon[k] + (1.0 - lambda) * r.value[k];
                    }
                }
            }
        } else {
            ends.extend(g.recs.iter().rev().filter(|r| r.flags & TRIED != 0).map(|r| (r.step as usize, util.of(&r.value, n))));
        }
        let mut recs = g.recs.iter().peekable();
        for (i, &a) in g.actions.iter().enumerate() {
            while ends.last().unwrap().0 <= i {
                ends.pop();
            }
            while recs.peek().is_some_and(|r| (r.step as usize) < i) {
                recs.next();
            }
            if known(&st) && recs.peek().is_some_and(|r| r.step as usize == i && r.flags & VALUED != 0) {
                count += 1;
                if count % every == 0 {
                    let mut legal = vec![];
                    st.legal(&mut legal);
                    out.push(Spot { st: st.clone(), legal, end: ends.last().unwrap().1 });
                }
            }
            st.apply(a as usize);
        }
    }
    out
}

/// The sums over positions of games held back and of the others, by round.
fn measure(net: &Gpu, files: &[String], every: usize, threads: usize, wait: &(dyn Fn() + Sync), against: Against, games: Games) -> [Vec<Sums>; 2] {
    let next = AtomicUsize::new(0);
    let total = Mutex::new([vec![Sums::new(); R], vec![Sums::new(); R]]);
    let gpu = Mutex::new(net);
    let util = Params::default().util;
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut sums = [vec![Sums::new(); R], vec![Sums::new(); R]];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(f) = files.get(i) else { break };
                    let spots = spots(f, every, i * 31, against, games);
                    let mut looks = vec![[0f32; MAXP]; spots.len()];
                    {
                        let g = gpu.lock().unwrap();
                        wait();
                        evaluate(&g, spots.len(), &|i, x| fill(&spots[i].st, &spots[i].legal, x), &mut |i, out| {
                            let st = &spots[i].st;
                            looks[i] = util.of(&decode(st, out), st.n());
                        });
                    }
                    let part = &mut sums[(i % 5 != 0) as usize];
                    for (s, look) in spots.iter().zip(&looks) {
                        let n = s.st.n();
                        let mut x = [[0f32; F]; MAXP];
                        each(&s.st, |q, k, v| x[q][k] += v);
                        for k in 0..F {
                            let mut v = std::array::from_fn(|q| x[q][k]);
                            margins(&mut v, n);
                            (0..n).for_each(|q| x[q][k] = v[q]);
                        }
                        for q in 0..n {
                            part[s.st.round as usize].add(&x[q], (s.end[q] - look[q]) / PER_POINT);
                        }
                    }
                }
                let mut t = total.lock().unwrap();
                for (a, b) in t.iter_mut().zip(&sums) {
                    a.iter_mut().zip(b).for_each(|(a, b)| a.join(b));
                }
            });
        }
    });
    total.into_inner().unwrap()
}

/// How much of what `table` says is true of the positions `net` sees: by which
/// share, by round and in all.
pub fn check(net: &Gpu, table: &Stand, files: &[String], every: usize, threads: usize, against: Against, games: Games) -> String {
    let [a, b] = measure(net, files, every, threads, &|| (), against, games);
    let mut o = String::new();
    let (mut xy, mut xx, mut yy, mut count) = (0.0, 0.0, 0.0, 0.0);
    for r in 1..R {
        let (mut x, mut y) = (0.0, 0.0);
        for s in [&a[r], &b[r]] {
            let (p, q) = s.against(&table.w[r]);
            (x, y, yy, count) = (x + p, y + q, yy + s.yy, count + s.count);
        }
        let _ = write!(o, " r{r} {:.2}", x / y);
        (xy, xx) = (xy + x, xx + y);
    }
    let miss = yy / count;
    format!(
        "{count} seats, usual miss {:.2} points; true of what is said: {:.3}±{:.3}, {:.3} % of the miss, {:.2} points are said;{o}\n",
        miss.sqrt(),
        xy / xx,
        (miss * ALIKE / xx).sqrt(),
        100.0 * (2.0 * xy - xx) / yy,
        (xx / count).sqrt()
    )
}

/// What stored games say about positions `net` sees; a report has how much of
/// it holds in games kept back.
pub fn learn(net: &Gpu, files: &[String], every: usize, threads: usize, wait: &(dyn Fn() + Sync)) -> (Stand, String) {
    let [held, rest] = measure(net, files, every, threads, wait, Against::End, Games::All);
    let mut report = String::new();
    let score = |w: &Stand| {
        let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
        for r in 1..R {
            let (a, b) = held[r].against(&w.w[r]);
            (xy, xx, yy) = (xy + a, xx + b, yy + held[r].yy);
        }
        let count: f64 = held.iter().map(|h| h.count).sum();
        // slope, its error, share explained, size
        (xy / xx, (yy / count * ALIKE / xx).sqrt(), (2.0 * xy - xx) / yy, (xx / count).sqrt())
    };
    let some = solve(&rest, SPREAD);
    let (slope, unsure, share, size) = score(&some);
    let count: f64 = held.iter().chain(&rest).map(|h| h.count).sum();
    let _ = writeln!(
        report,
        "{} files, {count} seats of positions; in games held back {:.2} % of the miss is explained, a point said is {slope:.2}±{unsure:.2}, usually {size:.2} points are said",
        files.len(),
        100.0 * share
    );
    for spread in [[0.1, 0.05], [0.2, 0.1], [0.35, 0.05], [0.35, 0.35], [0.7, 0.35], [1.5, 0.7]] {
        let (slope, _, share, size) = score(&solve(&rest, spread));
        let _ = writeln!(report, "  with spreads {spread:?}: {:.3} %, slope {slope:.2}, size {size:.2}", 100.0 * share);
    }
    for r in 1..R {
        let (xy, xx) = held[r].against(&some.w[r]);
        let _ = writeln!(report, "  round {r}: {:.2} %, a point said is {:.2}", 100.0 * (2.0 * xy - xx) / held[r].yy, xy / xx);
    }
    let all: Vec<Sums> = held.iter().zip(&rest).map(|(a, b)| {
        let mut a = a.clone();
        a.join(b);
        a
    }).collect();
    let new = solve(&all, SPREAD);
    // those that move most
    let mut order: Vec<(f32, usize)> = (0..F)
        .map(|k| {
            let size: f32 = (1..R).map(|r| (all[r].xx[k * F + k] / all[r].count.max(1.0)).sqrt() as f32 * new.w[r][k].abs()).sum();
            (size / 6.0, k)
        })
        .collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(size, k) in order.iter().take(40) {
        let _ = writeln!(report, "{size:.2} {:34} {}", names()[k], (1..R).map(|r| format!("{:+6.2}", new.w[r][k])).collect::<String>());
    }
    (new, report)
}
