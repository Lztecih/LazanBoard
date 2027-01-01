//! What actions turn out to be worth beyond what was expected right after them.
//!
//! After every action of a stored game there is a new estimate of how the game
//! will end. If with a certain faction, or late in the game, or with a certain
//! tile on the table, the games in which an action was taken end better than
//! estimated right after it, then the network sees too little in what that
//! action leaves, and a search that asks it cannot know. The combos the
//! experiment of `amend.rs` is too coarse for show up here: every action of
//! every game counts, not only the few that noise decided.
//!
//! For every class of actions a ridge regression says by how many points, as a
//! sum over what is true of the position. What is true of all actions alike in
//! such a position is taken out first: it helps nobody to choose.

use crate::data::*;
use crate::goal;
use crate::hex::N;
use crate::record::{read_file, QUICK, TRIED, VALUED};
use crate::rng::Rng;
use crate::state::{self, *};
use crate::trace::*;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

// classes of actions
const PLAIN: [&str; 14] = [
    "build", "terraform", "guild", "school", "palace", "university", "annex", "river city", "sail", "terra", "tunnel", "flight", "convert", "other",
];
const POWER: usize = PLAIN.len();
const BOOKS: usize = POWER + 6;
const INNOV: usize = BOOKS + XBOOKACT;
const SCHOLAR: usize = INNOV + XINNOV;
const SPECIAL: usize = SCHOLAR + 12;
const PASS: usize = SPECIAL + SPECIAL_IDS.len();
const COMP: usize = PASS + XBONUS;
const CITY: usize = COMP + XCOMP;
const TILE: usize = CITY + XCITY;
pub const CLASSES: usize = TILE + XPALACES;

// what can be true of a position
const T_ROUND: usize = 1 + XFACTIONS + 7 + XPALACES + XBONUS;
const T_NOW: usize = T_ROUND + 5;
const T_NEXT: usize = T_NOW + NROUND;
const T_FINAL: usize = T_NEXT + NROUND;
const T_BOOKS: usize = T_FINAL + NFINAL;
const T_PLAYERS: usize = T_BOOKS + XBOOKACT;
const T_COMPS: usize = T_PLAYERS + 4;
const T_INNOVS: usize = T_COMPS + XCOMP;
const T_TABLE: usize = T_INNOVS + XINNOV;
const T_SOON: usize = T_TABLE + XINNOV;
/// Each faction early and midway: the same income is worth much more then.
const SOON: [&str; 2] = ["early", "midway"];
pub const TRAITS: usize = T_SOON + SOON.len() * XFACTIONS;
const _: () = assert!(TRAITS < 256);

/// Is this class an innovation tile, and which?
pub fn tile_of(class: usize) -> Option<usize> {
    class.checked_sub(INNOV).filter(|&i| i < XINNOV)
}

/// What somebody wants to try out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wish {
    pub class: usize,
    /// Imagined points for it.
    pub points: f32,
    /// Save up for it: what would take the goods it needs counts as much less,
    /// see `goal.rs`. Otherwise the wish only counts where it can be paid.
    pub save: bool,
    /// The last round in which it holds.
    pub until: u8,
    /// To save up for it, but to buy only when it suits, or before passing.
    pub calm: bool,
    /// That it is better has been found out: it counts in all a search says,
    /// like `Params::amend`. Otherwise it only decides what is played.
    pub known: bool,
}

/// What a wish says about an action: 1 for it, -1 against it.
pub fn wanted(st: &State, act: u16, wish: &Wish) -> f32 {
    if st.round > wish.until {
        return 0.0;
    }
    if wish.save {
        return goal::fits(st, act, wish.class, wish.calm);
    }
    (class(st, act) == Some(wish.class)) as u8 as f32
}

/// Classes of the same sort.
pub const FAMILIES: [&str; 10] = ["plain", "power", "books", "innovation", "scholar", "special", "pass", "competency", "city", "palace tile"];

pub fn family(class: usize) -> usize {
    [POWER, BOOKS, INNOV, SCHOLAR, SPECIAL, PASS, COMP, CITY, TILE].iter().filter(|&&x| class >= x).count()
}

/// A class of actions worth a try, mostly those a network may be wrong about
/// for good because it never sees what they lead to.
pub fn rare(st: &State, rng: &mut Rng) -> usize {
    // how often each family is tried, of 100
    const OFTEN: [usize; FAMILIES.len()] = [10, 4, 4, 42, 4, 6, 8, 13, 5, 4];
    // twice as many strong people as networks have a Palace
    const PLAINS: [&str; 10] = ["guild", "school", "palace", "palace", "university", "annex", "river city", "sail", "terra", "tunnel"];
    let mut k = rng.below(100);
    let f = OFTEN.iter().position(|&n| if k < n { true } else { k -= n; false }).unwrap();
    if f == 0 {
        let name = PLAINS[rng.below(PLAINS.len())];
        return PLAIN.iter().position(|x| *x == name).unwrap();
    }
    let there = |c: usize| family(c) == f && (f != 3 || st.innov_at[c - INNOV] != NONE);
    let all: Vec<usize> = (0..CLASSES).filter(|&c| there(c)).collect();
    all[rng.below(all.len())]
}

fn class_names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut v: Vec<String> = PLAIN.iter().map(|x| x.to_string()).collect();
        v.extend((1..=6).map(|k| format!("power P{k}")));
        v.extend(BOOK_IDS.iter().map(|k| format!("book B{k}")));
        v.extend((1..=XINNOV).map(|k| format!("innovation I{k}")));
        v.extend((0..12).map(|k| format!("scholar {} {}", DISC_IDS[k / 3], 3 - k % 3)));
        v.extend(SPECIAL_IDS.iter().map(|k| k.to_string()));
        v.extend((0..XBONUS).map(|k| format!("pass for {}", bonus_id(k))));
        v.extend((1..=XCOMP).map(|k| format!("competency C{k}")));
        v.extend(CITY_IDS.iter().map(|k| format!("city CT{k}")));
        v.extend((1..=XPALACES).map(|k| format!("palace tile {k}")));
        assert_eq!(v.len(), CLASSES);
        v
    })
}

pub fn name_of(class: usize) -> &'static str {
    &class_names()[class]
}

/// The class with that name.
pub fn class_of(name: &str) -> usize {
    class_names().iter().position(|x| x == name).expect("no such class of actions")
}

fn trait_names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut v = vec!["any".to_string()];
        v.extend(FACTION_IDS.iter().map(|x| x.to_string()));
        v.extend(TERRAIN_IDS.iter().map(|x| x.to_string()));
        v.extend((1..=XPALACES).map(|k| format!("own palace {k}")));
        v.extend((0..XBONUS).map(|k| format!("own bonus {}", bonus_id(k))));
        v.extend((1..=5).map(|k| format!("round {k}")));
        v.extend((1..=NROUND).map(|k| format!("RS{k} now")));
        v.extend((1..=NROUND).map(|k| format!("RS{k} next")));
        v.extend(FINAL_IDS.iter().map(|k| format!("FS{k}")));
        v.extend(BOOK_IDS.iter().map(|k| format!("B{k} on the table")));
        v.extend((2..=5).map(|k| format!("{k} players")));
        v.extend((1..=XCOMP).map(|k| format!("own C{k}")));
        v.extend((1..=XINNOV).map(|k| format!("own I{k}")));
        v.extend((1..=XINNOV).map(|k| format!("I{k} on the table")));
        v.extend(SOON.iter().flat_map(|s| FACTION_IDS.iter().map(move |x| format!("{x} {s}"))));
        assert_eq!(v.len(), TRAITS);
        v
    })
}

/// What is true for the player to move.
pub fn traits(st: &State, out: &mut Vec<u8>) {
    out.clear();
    let p = &st.p[st.to_move()];
    let mut add = |x: usize| out.push(x as u8);
    add(0);
    if (p.faction as usize) < XFACTIONS {
        add(1 + p.faction as usize);
    }
    if p.home < 7 {
        add(1 + XFACTIONS + p.home as usize);
    }
    if (1..=XPALACES).contains(&(p.palace as usize)) {
        add(XFACTIONS + 7 + p.palace as usize);
    }
    if (p.bonus as usize) < XBONUS {
        add(1 + XFACTIONS + 7 + XPALACES + p.bonus as usize);
    }
    let r = st.round as usize;
    if (1..=5).contains(&r) {
        add(T_ROUND + r - 1);
        for (at, k) in [(T_NOW, r - 1), (T_NEXT, r)] {
            if (st.round_tiles[k] as usize) < NROUND {
                add(at + st.round_tiles[k] as usize);
            }
        }
    }
    add(T_FINAL + st.final_tile as usize);
    st.book_actions.iter().for_each(|&b| add(T_BOOKS + b as usize));
    add(T_PLAYERS + st.n() - 2);
    (0..XCOMP).filter(|&k| p.has_comp(k)).for_each(|k| add(T_COMPS + k));
    (0..XINNOV).filter(|&k| p.has_innov(k)).for_each(|k| add(T_INNOVS + k));
    (0..XINNOV).filter(|&k| st.innov_at[k] != NONE).for_each(|k| add(T_TABLE + k));
    if (p.faction as usize) < XFACTIONS && (1..=3).contains(&r) {
        add(T_SOON + (r / 3) * XFACTIONS + p.faction as usize);
    }
}

/// The class of an action, if it is of a kind that is looked at here.
pub fn class(st: &State, act: u16) -> Option<usize> {
    let a = act as usize;
    let plain = |x: &str| PLAIN.iter().position(|k| *k == x).unwrap();
    Some(match st.top().kind {
        T_MAIN => match a {
            _ if a < G0 => match a / N {
                H_TB => plain("build"),
                H_T | H_TP => plain("terraform"),
                H_GUILD => plain("guild"),
                H_SCHOOL => plain("school"),
                H_PALACE => plain("palace"),
                H_UNIV => plain("university"),
                H_ANNEX => plain("annex"),
                H_PLACE => plain("river city"),
                _ => plain("other"),
            },
            A_SAIL => plain("sail"),
            A_TERRA => plain("terra"),
            _ if (A_SCHOLAR..A_POWER).contains(&a) => SCHOLAR + a - A_SCHOLAR,
            _ if (A_POWER..A_BOOK).contains(&a) => POWER + a - A_POWER,
            _ if is_conversion(a) => plain("convert"),
            A_TUNNEL => plain("tunnel"),
            A_FLIGHT => plain("flight"),
            _ => {
                let of = |b: Block, at: usize| b.of(a).map(|i| at + i);
                of(INNOVS, INNOV)
                    .or(of(state::BOOKS, BOOKS))
                    .or(of(SPECIALS, SPECIAL).filter(|&k| k < PASS))
                    .or(of(PASSES, PASS))
                    .unwrap_or(plain("other"))
            }
        },
        T_COMP => COMP + COMPS.of(a)?,
        // C14 may come before the tile
        T_CITY => CITIES.of(a).map(|i| CITY + i).or(COMPS.of(a).map(|c| COMP + c))?,
        T_PALACE => TILE + PALACES.of(a)?,
        _ => return None,
    })
}

/// Points of every class and trait.
#[derive(Clone, Debug, PartialEq)]
pub struct After {
    points: Vec<f32>,
}

impl Default for After {
    fn default() -> After {
        After { points: vec![0.0; CLASSES * TRAITS] }
    }
}

impl After {
    /// By how many points an action of this class is better than a search says:
    /// at all, and because of what is true of the position.
    pub fn of(&self, class: usize, traits: &[u8]) -> [f32; 2] {
        let row = &self.points[class * TRAITS..(class + 1) * TRAITS];
        [row[0], traits.iter().filter(|&&t| t > 0).map(|&t| row[t as usize]).sum()]
    }

    /// Believe only so much of it, by family. What was found out by trying needs
    /// no such discount: `tried` is the share of that in every point.
    pub fn believe(&mut self, shares: &[[f32; 2]; FAMILIES.len()], tried: &[f32]) {
        for (k, x) in self.points.iter_mut().enumerate() {
            let share = shares[family(k / TRAITS)][(k % TRAITS > 0) as usize];
            *x *= share + tried[k] * (1.0 - share);
        }
    }

    /// One line of a file.
    pub fn read(&mut self, x: f32, name: &str) {
        // what this version does not know any more is no harm
        if let Some((c, t)) = name.split_once(" if ") {
            let find = |v: &[String], s: &str| v.iter().position(|n| n == s.trim());
            if let (Some(c), Some(t)) = (find(class_names(), c), find(trait_names(), t)) {
                self.points[c * TRAITS + t] = x;
            }
        }
    }

    fn name(k: usize) -> String {
        format!("{} if {}", class_names()[k / TRAITS], trait_names()[k % TRAITS])
    }

    pub fn write(&self, o: &mut String) {
        for (k, x) in self.points.iter().enumerate().filter(|x| x.1.abs() >= 0.005) {
            let _ = writeln!(o, "{x:+.2} after {}", After::name(k));
        }
    }

    pub fn strongest(&self, most: usize) -> Vec<(f32, String)> {
        let mut v: Vec<(f32, String)> = self.points.iter().enumerate().map(|(k, &x)| (x, After::name(k))).collect();
        v.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        v.truncate(most);
        v
    }
}

/// Sums for the regressions of all classes.
#[derive(Clone)]
struct Sums {
    xx: Vec<f64>,
    xy: Vec<f64>,
    yy: f64,
    n: f64,
    /// How often a class was tried out against what the search said.
    tried: Vec<f64>,
}

const T2: usize = TRAITS * TRAITS;

impl Sums {
    fn new() -> Sums {
        Sums { xx: vec![0.0; CLASSES * T2], xy: vec![0.0; CLASSES * TRAITS], yy: 0.0, n: 0.0, tried: vec![0.0; CLASSES * TRAITS] }
    }

    fn add(&mut self, class: usize, x: &[u8], y: f64, tried: bool) {
        x.iter().filter(|_| tried).for_each(|&i| self.tried[class * TRAITS + i as usize] += 1.0);
        let xx = &mut self.xx[class * T2..(class + 1) * T2];
        for &i in x {
            let row = &mut xx[i as usize * TRAITS..(i as usize + 1) * TRAITS];
            x.iter().for_each(|&j| row[j as usize] += 1.0);
            self.xy[class * TRAITS + i as usize] += y;
        }
        self.yy += y * y;
        self.n += 1.0;
    }

    fn join(&mut self, o: &Sums) {
        self.xx.iter_mut().zip(&o.xx).for_each(|(a, b)| *a += b);
        self.xy.iter_mut().zip(&o.xy).for_each(|(a, b)| *a += b);
        self.tried.iter_mut().zip(&o.tried).for_each(|(a, b)| *a += b);
        self.yy += o.yy;
        self.n += o.n;
    }

    /// Of all classes together.
    fn whole(&self) -> (Vec<f64>, Vec<f64>) {
        let (mut xx, mut xy) = (vec![0.0; T2], vec![0.0; TRAITS]);
        for c in 0..CLASSES {
            xx.iter_mut().zip(&self.xx[c * T2..]).for_each(|(a, b)| *a += b);
            xy.iter_mut().zip(&self.xy[c * TRAITS..]).for_each(|(a, b)| *a += b);
        }
        (xx, xy)
    }

    /// Points common to all actions, and those of each class beyond them.
    ///
    /// `spread`: how large the points of a trait are taken to be. Those of a
    /// faction may be much larger: it can make something of a tile that is no
    /// good to others.
    fn solve(&self, spread: f64, faction: &[f64; FAMILIES.len()], soon: &[f64; FAMILIES.len()]) -> (Vec<f64>, Vec<f64>) {
        let noise = self.yy / self.n.max(1.0);
        let (xx, xy) = self.whole();
        let common = ridge(&xx, &xy, noise, |_| 1.0);
        let mut points = vec![0.0; CLASSES * TRAITS];
        for c in 0..CLASSES {
            let xx = &self.xx[c * T2..(c + 1) * T2];
            if xx[0] < 50.0 {
                continue;
            }
            let size = |i: usize| match i {
                0 => 2.0 * spread,
                _ if i <= XFACTIONS => faction[family(c)],
                _ if i >= T_SOON => soon[family(c)],
                _ => spread,
            };
            let xy = self.beyond(c, &common);
            points[c * TRAITS..(c + 1) * TRAITS].copy_from_slice(&ridge(xx, &xy, noise, size));
        }
        (common, points)
    }

    /// Sums of a class with what is common taken out.
    fn beyond(&self, c: usize, common: &[f64]) -> Vec<f64> {
        let xx = &self.xx[c * T2..(c + 1) * T2];
        (0..TRAITS).map(|i| self.xy[c * TRAITS + i] - (0..TRAITS).map(|j| xx[i * TRAITS + j] * common[j]).sum::<f64>()).collect()
    }

    /// The slope of what happened on what these points say, its error, and the
    /// size of what they say.
    fn check(&self, common: &[f64], points: &[f64]) -> (f64, f64, f64) {
        let (mut xx, mut xy) = (0.0, 0.0);
        for c in 0..CLASSES {
            let p = &points[c * TRAITS..(c + 1) * TRAITS];
            let m = &self.xx[c * T2..(c + 1) * T2];
            let y = self.beyond(c, common);
            for i in 0..TRAITS {
                xy += p[i] * y[i];
                xx += p[i] * (0..TRAITS).map(|j| m[i * TRAITS + j] * p[j]).sum::<f64>();
            }
        }
        (xy / xx, (self.yy / self.n / xx).sqrt(), (xx / self.n).sqrt())
    }
}

/// Ridge regression by Cholesky.
fn ridge(xx: &[f64], xy: &[f64], noise: f64, spread: impl Fn(usize) -> f64) -> Vec<f64> {
    let n = xy.len();
    let mut l = xx.to_vec();
    for i in 0..n {
        l[i * n + i] += noise / spread(i).powi(2);
    }
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            let x = l[i * n + j] - s;
            l[i * n + j] = if i == j { x.max(1e-9).sqrt() } else { x / l[j * n + j] };
        }
    }
    let mut x = xy.to_vec();
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i * n + k] * x[k]).sum();
        x[i] = (x[i] - s) / l[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| l[k * n + i] * x[k]).sum();
        x[i] = (x[i] - s) / l[i * n + i];
    }
    x
}

/// Add up the actions of the games in a file.
fn walk(path: &str, sums: &mut Sums) {
    let mut x = vec![];
    // seat, class and traits of actions no estimate was seen after, and
    // whether they were tried out
    let mut open: Vec<(usize, usize, Vec<u8>, bool)> = vec![];
    for game in read_file(path).unwrap_or_default() {
        let mut st = State::from_setup(&game.setup);
        let n = st.n();
        // those with an odd taste, weak or hurried ones play as nobody expects
        // them to; only the others are noted down with quick searches
        let mut movers = vec![];
        let mut s = st.clone();
        for &a in &game.actions {
            movers.push(s.to_move() as u8);
            s.apply(a as usize);
        }
        let mut quick = [0; MAXP];
        game.recs.iter().filter(|r| r.flags & QUICK != 0).for_each(|r| quick[movers[r.step as usize] as usize] += 1);
        let usual: Vec<usize> = (0..n).filter(|&q| quick[q] > 0).collect();
        if usual.len() < 2 {
            continue;
        }
        // what comes of something tried out says nothing about the actions before
        let cuts: Vec<_> = game.recs.iter().filter(|r| r.flags & TRIED != 0).collect();
        let mut recs = game.recs.iter().peekable();
        open.clear();
        for (i, &a) in game.actions.iter().enumerate() {
            while recs.peek().is_some_and(|r| (r.step as usize) < i) {
                recs.next();
            }
            let rec = recs.peek().copied().filter(|r| r.step as usize == i && r.flags & VALUED != 0);
            if let Some(r) = rec {
                if r.flags & TRIED != 0 {
                    open.clear();
                }
                let end = cuts.iter().find(|x| x.step as usize > i);
                let miss: Vec<f64> = (0..n).map(|q| (end.map_or(game.vp[q] as f32, |x| x.value[10 + q]) - r.value[10 + q]) as f64).collect();
                let all: f64 = usual.iter().map(|&q| miss[q]).sum();
                for (q, c, x, tried) in open.drain(..) {
                    sums.add(c, &x, miss[q] - (all - miss[q]) / (usual.len() - 1) as f64, tried);
                }
            }
            if st.round > 5 {
                break;
            }
            let me = st.to_move();
            if let Some(r) = rec.filter(|_| st.round > 0 && usual.contains(&me)) {
                if let Some(c) = class(&st, a) {
                    traits(&st, &mut x);
                    open.push((me, c, x.clone(), r.flags & TRIED != 0));
                }
            }
            st.apply(a as usize);
        }
    }
}

/// What stored games say about actions.
pub struct Learnt {
    pub all: After,
    /// From half of the files each: `halves[i % 2]` does not know file i.
    pub halves: [After; 2],
    /// Share of tries in what every point was learnt from, see `After::believe`.
    pub tried: Vec<f32>,
    pub report: String,
}

/// Learn from the games of these files.
pub fn learn(files: &[String], threads: usize) -> Learnt {
    // these explained most in games that were held back
    const SPREAD: f64 = 0.15;
    const FACTION: &[f64; FAMILIES.len()] = &[0.3, 0.6, 0.3, 3.0, 0.5, 1.2, 0.3, 0.6, 0.6, 1.2];
    const SOON_BY: &[f64; FAMILIES.len()] = &[0.6, 0.3, 0.3, 2.4, 0.3, 0.6, 0.3, 0.3, 1.2, 1.2];
    let next = AtomicUsize::new(0);
    let total = Mutex::new([Sums::new(), Sums::new()]);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut sums = [Sums::new(), Sums::new()];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(f) = files.get(i) else { break };
                    walk(f, &mut sums[1 - i % 2]);
                }
                total.lock().unwrap().iter_mut().zip(&sums).for_each(|(a, b)| a.join(b));
            });
        }
    });
    let mut sums = total.into_inner().unwrap();
    let solved = sums.each_ref().map(|s| s.solve(SPREAD, FACTION, SOON_BY));
    let (slope, unsure, size) = sums[1].check(&solved[1].0, &solved[0].1);
    let mut report = format!(
        "after {:.0} actions: a point of what half of them say was {slope:.2}±{unsure:.2} after the others; it is {size:.2} points for a usual one\n",
        sums[0].n + sums[1].n
    );
    let table = |points: &[f64]| After { points: points.iter().map(|&x| x as f32).collect() };
    let halves = solved.each_ref().map(|s| table(&s.1));
    let [all, other] = &mut sums;
    all.join(other);
    let tried = (0..CLASSES * TRAITS).map(|k| (all.tried[k] / all.xx[k / TRAITS * T2 + k % TRAITS * (TRAITS + 1)].max(1.0)) as f32).collect();
    let all = table(&all.solve(SPREAD, FACTION, SOON_BY).1);
    for (x, name) in all.strongest(16) {
        let _ = writeln!(report, "{x:+6.2} {name}");
    }
    Learnt { all, halves, tried, report }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn who_saves_for_a_tile_spends_no_books() {
        let mut rng = Rng::new(11);
        let mut legal = Vec::new();
        let (mut kept, mut taken, mut gone, mut even) = (0, 0, 0, 0);
        for seed in 0..60u64 {
            let mut st = State::new(Config { players: 2 + (seed % 4) as u8, draft: 0, map: 0, exp: (seed % 2) as u8 }, &mut rng);
            while !st.over() {
                if st.top().kind == T_MAIN && rng.below(6) == 0 {
                    // some books from nowhere, or random players hardly ever get a tile
                    let who = st.to_move();
                    st.p[who].books[rng.below(4)] += 2;
                }
                st.legal(&mut legal);
                for i in 0..XINNOV {
                    let wish = Wish { class: INNOV + i, points: 5.0, save: true, until: 5, calm: false, known: false };
                    for &a in &legal {
                        let x = wanted(&st, a, &wish);
                        let book = state::BOOKS.has(a as usize);
                        if st.round > wish.until {
                            // too late for any wish
                            assert_eq!((x, wanted(&st, a, &Wish { save: false, ..wish })), (0.0, 0.0));
                            continue;
                        }
                        if st.innov_at[i] == NONE {
                            assert_eq!(x, 0.0);
                            gone += 1;
                        } else if a as usize == INNOVS.act(i) {
                            assert_eq!(x, 1.0);
                            taken += 1;
                        } else if book {
                            // one can bring back in power what it takes
                            assert!(x == -1.0 || x == 0.0);
                            kept += (x < 0.0) as i32;
                            even += (x == 0.0) as i32;
                        }
                        // who does not save only asks for the tile
                        let now = wanted(&st, a, &Wish { save: false, ..wish });
                        assert_eq!(now, (a as usize == INNOVS.act(i)) as u8 as f32);
                    }
                }
                let busy: Vec<u16> = legal.iter().copied().filter(|&a| !is_pass(a as usize) && !is_conversion(a as usize)).collect();
                let from = if busy.is_empty() || rng.unit() < 0.05 { &legal } else { &busy };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
        assert!(kept > 1000 && taken > 10 && gone > 100 && even < kept / 3, "{kept} {taken} {gone} {even}");
    }
}
