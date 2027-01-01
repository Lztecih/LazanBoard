//! Which faction goes with which tiles.
//!
//! In the draft a player puts a set together: faction, terrain, palace tile and
//! first bonus. How good it is depends on the parts together and on what lies
//! on the table, but one game says next to nothing about a pair of tiles, and a
//! network that learns from one game after the other sees such things only
//! roughly: with a certain book action on the table the Philosophers did 4.2
//! points better, and it expected 1.0. All stored games together show it
//! clearly. So a ridge regression over them finds by how many points a set
//! came out better than expected right after the draft, as a sum over its
//! parts, over pairs of parts, and over pairs of a part and something on the
//! table. In the draft a search adds that to what it thinks of an action
//! (`Amend::of`); the values it notes down for the network stay as they were.

use crate::data::*;
use crate::record::{read_file, QUICK, VALUED};
use crate::state::*;
use crate::trace::*;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

// parts of a set, and the seat it is for
const TERRAIN: usize = XFACTIONS;
const PALACE: usize = TERRAIN + 7;
const BONUS: usize = PALACE + XPALACES;
const SEAT: usize = BONUS + XBONUS;
const OWN: usize = SEAT + MAXP;
// what lies on the table comes after them
const ROUND: usize = OWN + XINNOV;
const WHEN: usize = ROUND + NROUND;
const FINAL: usize = WHEN + 6 * NROUND;
const BOOK: usize = FINAL + NFINAL;
const COMP: usize = BOOK + XBOOKACT;
const PLAYERS: usize = COMP + 4 * XCOMP;
const MAP: usize = PLAYERS + MAXP + 1;
const MAPS: usize = 8;
const ALL: usize = MAP + MAPS;

fn names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut v: Vec<String> = FACTION_IDS.iter().map(|x| x.to_string()).collect();
        v.extend(TERRAIN_IDS.iter().map(|x| x.to_string()));
        v.extend((1..=XPALACES).map(|k| format!("palace {k}")));
        v.extend((0..XBONUS).map(|k| format!("bonus {}", bonus_id(k))));
        v.extend((1..=MAXP).map(|k| format!("turn {k}")));
        v.extend((1..=XINNOV).map(|k| format!("I{k}")));
        v.extend((1..=NROUND).map(|k| format!("RS{k}")));
        v.extend((1..=6).flat_map(|r| (1..=NROUND).map(move |k| format!("RS{k} in round {r}"))));
        v.extend(FINAL_IDS.iter().map(|k| format!("FS{k}")));
        v.extend(BOOK_IDS.iter().map(|k| format!("B{k}")));
        v.extend((1..=XCOMP).flat_map(|k| (0..4).map(move |d| format!("C{k} in {}", DISC_IDS[d]))));
        v.extend((0..=MAXP).map(|k| format!("{k} players")));
        v.extend((0..MAPS).map(|k| format!("map {k}")));
        assert_eq!(v.len(), ALL);
        v
    })
}

/// What a seat has picked so far.
pub fn parts(st: &State, q: usize, out: &mut Vec<u16>) {
    let p = &st.p[q];
    out.clear();
    if (p.faction as usize) < XFACTIONS {
        out.push(p.faction as u16);
    }
    if p.home < 7 {
        out.push((TERRAIN + p.home as usize) as u16);
    }
    if (1..=XPALACES).contains(&(p.palace as usize)) {
        out.push((PALACE + p.palace as usize - 1) as u16);
    }
    if (p.bonus as usize) < XBONUS {
        out.push((BONUS + p.bonus as usize) as u16);
    }
    out.push((SEAT + q) as u16);
}

/// What an action of the draft adds to that.
pub fn picked(st: &State, act: u16, out: &mut Vec<u16>) {
    let a = act as usize;
    match a {
        A_COLOR..A_BONUS => {
            let c = a - A_COLOR;
            out.push((TERRAIN + c) as u16);
            // in a Standard draft they come with a faction and a bonus
            if st.set_faction[c] != NONE {
                out.push(st.set_faction[c] as u16);
            }
            if st.set_bonus[c] != NONE {
                out.push((BONUS + st.set_bonus[c] as usize) as u16);
            }
        }
        _ => {
            for (block, at) in [(BONUSES, BONUS), (FACTIONS, 0), (PALACES, PALACE)] {
                out.extend(block.of(a).map(|i| (at + i) as u16));
            }
        }
    }
}

/// What lies on the table for everybody.
pub fn table(st: &State, out: &mut Vec<u16>) {
    out.clear();
    let mut add = |x: usize| out.push(x as u16);
    (0..XINNOV).filter(|&i| st.innov_at[i] != NONE).for_each(|i| add(OWN + i));
    for (r, &t) in st.round_tiles.iter().enumerate().filter(|x| *x.1 != NONE) {
        add(ROUND + t as usize);
        add(WHEN + r * NROUND + t as usize);
    }
    add(FINAL + st.final_tile as usize);
    st.book_actions.iter().for_each(|&b| add(BOOK + b as usize));
    (0..XCOMP).filter(|&i| st.comp_at[i] != NONE).for_each(|i| add(COMP + 4 * i + st.comp_at[i] as usize / 3));
    add(PLAYERS + st.n());
    add(MAP + (st.cfg.map as usize).min(MAPS - 1));
}

/// Where the pairs of a set are: each part alone, with the other parts and with
/// everything on the table.
fn each(own: &[u16], table: &[u16], mut f: impl FnMut(usize)) {
    for (k, &i) in own.iter().enumerate() {
        let row = i as usize * ALL;
        f(row + i as usize);
        own[k + 1..].iter().for_each(|&j| f(i.min(j) as usize * ALL + i.max(j) as usize));
        table.iter().for_each(|&t| f(row + t as usize));
    }
}

/// Points of the parts and pairs.
#[derive(Clone, Debug, PartialEq)]
pub struct Combo {
    points: Vec<f32>,
}

impl Default for Combo {
    fn default() -> Combo {
        Combo { points: vec![0.0; OWN * ALL] }
    }
}

impl Combo {
    /// By how many points a set comes out better than expected.
    pub fn of(&self, own: &[u16], table: &[u16]) -> f32 {
        let mut x = 0.0;
        each(own, table, |k| x += self.points[k]);
        x
    }

    /// Believe only so much of it.
    pub fn believe(&mut self, share: f32) {
        self.points.iter_mut().for_each(|x| *x *= share);
    }

    /// One line of a file.
    pub fn read(&mut self, x: f32, name: &str) {
        let find = |s: &str| names().iter().position(|n| n == s.trim());
        let (a, b) = name.split_once(" with ").unwrap_or((name, name));
        // what this version does not know any more is no harm
        if let (Some(a), Some(b)) = (find(a), find(b)) {
            if a.min(b) < OWN {
                self.points[a.min(b) * ALL + a.max(b)] = x;
            }
        }
    }

    pub fn write(&self, o: &mut String) {
        for (k, x) in self.points.iter().enumerate().filter(|x| x.1.abs() >= 0.005) {
            let (a, b) = (&names()[k / ALL], &names()[k % ALL]);
            let _ = if a == b { writeln!(o, "{x:+.2} set {a}") } else { writeln!(o, "{x:+.2} set {a} with {b}") };
        }
    }

    /// The strongest pairs.
    pub fn strongest(&self, most: usize) -> Vec<(f32, String)> {
        let mut v: Vec<(f32, String)> = (0..self.points.len())
            .map(|k| (self.points[k], if k / ALL == k % ALL { names()[k % ALL].clone() } else { format!("{} with {}", names()[k / ALL], names()[k % ALL]) }))
            .collect();
        v.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        v.truncate(most);
        v
    }
}

/// A game that was played: the table, and the set of each seat with by how many
/// points it did better than expected right after the draft.
pub struct Played {
    table: Vec<u16>,
    seats: Vec<(Vec<u16>, f64)>,
}

fn played(path: &str) -> Vec<Played> {
    let mut list = vec![];
    for game in read_file(path).unwrap_or_default() {
        let mut st = State::from_setup(&game.setup);
        let mut at = 0;
        // those with an odd taste, weak or hurried ones play as nobody expects
        // them to; only the others are noted down with quick searches
        let mut usual = [false; MAXP];
        let mut walk = st.clone();
        let mut recs = game.recs.iter().peekable();
        for (i, &a) in game.actions.iter().enumerate() {
            while recs.peek().is_some_and(|r| (r.step as usize) < i) {
                recs.next();
            }
            if recs.peek().is_some_and(|r| r.step as usize == i && r.flags & QUICK != 0) {
                usual[walk.to_move()] = true;
            }
            if (0..walk.n()).all(|q| usual[q]) || walk.round > 2 {
                break;
            }
            walk.apply(a as usize);
        }
        while st.phase == PH_DRAFT {
            st.apply(game.actions[at] as usize);
            at += 1;
        }
        let Some(r) = game.recs.iter().find(|r| r.step as usize >= at && r.flags & VALUED != 0) else { continue };
        let mut g = Played { table: vec![], seats: vec![] };
        table(&st, &mut g.table);
        for q in (0..st.n()).filter(|&q| usual[q]) {
            let mut own = vec![];
            parts(&st, q, &mut own);
            g.seats.push((own, (game.vp[q] as f32 - r.value[10 + q]) as f64));
        }
        if g.seats.len() > 1 {
            // against each other
            let mean = g.seats.iter().map(|s| s.1).sum::<f64>() / g.seats.len() as f64;
            g.seats.iter_mut().for_each(|s| s.1 -= mean);
            list.push(g);
        }
    }
    list
}

pub fn read_games(files: &[String], threads: usize) -> Vec<Vec<Played>> {
    let next = AtomicUsize::new(0);
    let all = Mutex::new(vec![]);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(f) = files.get(i) else { return };
                let g = played(f);
                all.lock().unwrap().push((i, g));
            });
        }
    });
    let mut all = all.into_inner().unwrap();
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// What `points` say about each seat, against the others of its game.
fn say(g: &Played, points: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.extend(g.seats.iter().map(|(own, _)| {
        let mut x = 0.0;
        each(own, &g.table, |k| x += points[k]);
        x
    }));
    let mean = out.iter().sum::<f64>() / out.len() as f64;
    out.iter_mut().for_each(|x| *x -= mean);
}

/// How large the points of a part, of two parts, and of a part with something
/// on the table are taken to be.
pub type Spread = [f64; 3];

/// Ridge regression by conjugate gradients.
pub fn fit(games: &[&Played], spread: Spread, threads: usize) -> Combo {
    let size = OWN * ALL;
    let seats: f64 = games.iter().map(|g| g.seats.len() as f64).sum();
    let noise = games.iter().flat_map(|g| &g.seats).map(|s| s.1 * s.1).sum::<f64>() / seats;
    let hold: Vec<f64> = (0..size)
        .map(|k| {
            let (a, b) = (k / ALL, k % ALL);
            noise / spread[if a == b { 0 } else { 1 + (b >= OWN) as usize }].powi(2)
        })
        .collect();
    // X'X p + hold p, or with `None` X'y
    let through = |p: Option<&[f64]>| -> Vec<f64> {
        let part = games.len().div_ceil(threads);
        let sums: Vec<Vec<f64>> = std::thread::scope(|s| {
            let hands: Vec<_> = games
                .chunks(part.max(1))
                .map(|games| {
                    s.spawn(move || {
                        let (mut sum, mut x) = (vec![0.0; size], vec![]);
                        for g in games {
                            match p {
                                Some(p) => say(g, p, &mut x),
                                None => {
                                    x.clear();
                                    x.extend(g.seats.iter().map(|s| s.1));
                                }
                            }
                            for ((own, _), x) in g.seats.iter().zip(&x) {
                                each(own, &g.table, |k| sum[k] += x);
                            }
                        }
                        sum
                    })
                })
                .collect();
            hands.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut out = p.map_or(vec![0.0; size], |p| p.iter().zip(&hold).map(|(a, b)| a * b).collect::<Vec<f64>>());
        for s in sums {
            out.iter_mut().zip(&s).for_each(|(a, b)| *a += b);
        }
        out
    };
    // how often each pair came up, for the preconditioner
    let mut count = hold.clone();
    for g in games {
        g.seats.iter().for_each(|(own, _)| each(own, &g.table, |k| count[k] += 1.0));
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut x = vec![0.0; size];
    let mut r = through(None);
    let mut z: Vec<f64> = r.iter().zip(&count).map(|(a, b)| a / b).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let first = rz;
    for _ in 0..60 {
        let ap = through(Some(&p));
        let step = rz / dot(&p, &ap);
        x.iter_mut().zip(&p).for_each(|(a, b)| *a += step * b);
        r.iter_mut().zip(&ap).for_each(|(a, b)| *a -= step * b);
        z.iter_mut().zip(r.iter().zip(&count)).for_each(|(z, (a, b))| *z = a / b);
        let new = dot(&r, &z);
        if new < 1e-5 * first {
            break;
        }
        p.iter_mut().zip(&z).for_each(|(p, z)| *p = z + new / rz * *p);
        rz = new;
    }
    Combo { points: x.into_iter().map(|x| x as f32).collect() }
}

/// What stored games say about sets.
pub struct Learnt {
    pub all: Combo,
    /// From half of the files each: `halves[i % 2]` does not know file i.
    pub halves: [Combo; 2],
    pub report: String,
}

/// Learn from the games of these files.
pub fn learn(files: &[String], threads: usize) -> Learnt {
    // with these the points came true in newer games in full, neither more nor less
    const SPREAD: Spread = [1.0, 0.7, 0.2];
    let games = read_games(files, threads);
    let half = |h: usize| games.iter().enumerate().filter(move |x| h == 2 || x.0 % 2 != h).flat_map(|x| x.1).collect::<Vec<&Played>>();
    let [a, b, all] = [0, 1, 2].map(|h| fit(&half(h), SPREAD, threads));
    let (slope, unsure, size) = check(&half(1), &a);
    let mut report = format!(
        "sets of {} games: a point of what half of them say was {slope:.2}±{unsure:.2} in the others; it is {size:.1} points for a usual set\n",
        half(2).len()
    );
    for (x, name) in all.strongest(24) {
        let _ = writeln!(report, "{x:+6.2} {name}");
    }
    Learnt { all, halves: [a, b], report }
}

/// How well the points explain these games: the slope of what happened on what
/// they say (1: just right), its error, and the size of what they say.
pub fn check(games: &[&Played], c: &Combo) -> (f64, f64, f64) {
    let points: Vec<f64> = c.points.iter().map(|&x| x as f64).collect();
    let (mut xx, mut xy, mut yy, mut n, mut x) = (0.0, 0.0, 0.0, 0.0, vec![]);
    for g in games {
        say(g, &points, &mut x);
        for (a, (_, b)) in x.iter().zip(&g.seats) {
            xx += a * a;
            xy += a * b;
            yy += b * b;
            n += 1.0;
        }
    }
    (xy / xx, (yy / n / xx).sqrt(), (xx / n).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Sets with known points, drowned in noise, are found again, and a file
    /// keeps them.
    #[test]
    fn finds_what_goes_together() {
        let mut rng = Rng::new(5);
        let (six, swamp) = ((BOOK + 5) as u16, (TERRAIN + 2) as u16);
        let mut games = vec![];
        for _ in 0..12000 {
            let mut table: Vec<u16> = rng.sample(XBOOKACT, 3).into_iter().map(|b| (BOOK + b) as u16).collect();
            table.push((PLAYERS + 4) as u16);
            let (f, t) = (rng.sample(XFACTIONS, 4), rng.sample(7, 4));
            let mut seats: Vec<(Vec<u16>, f64)> = (0..4)
                .map(|q| {
                    let own = vec![f[q] as u16, (TERRAIN + t[q]) as u16, (SEAT + q) as u16];
                    let mut x = 12.0 * (rng.unit() + rng.unit() - 1.0) as f64;
                    x += if own[0] == 3 && table.contains(&six) { 3.0 } else { 0.0 };
                    x -= if own[0] == 7 && own[1] == swamp { 4.0 } else { 0.0 };
                    (own, x)
                })
                .collect();
            let mean = seats.iter().map(|s| s.1).sum::<f64>() / 4.0;
            seats.iter_mut().for_each(|s| s.1 -= mean);
            games.push(Played { table, seats });
        }
        let games: Vec<&Played> = games.iter().collect();
        let c = fit(&games, [1.0, 1.0, 1.0], 2);
        let good = c.of(&[3], &[six]) - c.of(&[3], &[six - 1]);
        let bad = c.of(&[7, swamp], &[]) - c.of(&[7, swamp + 1], &[]);
        assert!((good - 3.0).abs() < 0.8 && (bad + 4.0).abs() < 1.2, "{good} {bad}");
        let (slope, unsure, _) = check(&games, &c);
        assert!((slope - 1.0).abs() < 0.2 && unsure < 0.1);
    }

    /// The parts of a set are what was picked, in every kind of draft.
    #[test]
    fn picks_become_parts() {
        let (mut legal, mut own, mut then) = (vec![], vec![], vec![]);
        for g in 0..40u64 {
            let mut rng = Rng::new(g);
            let players = 2 + g as usize % 4;
            let cfg = Config { players: players as u8, draft: (g % 5) as u8, map: (players == 2) as u8, exp: 0 };
            let mut st = State::from_setup(&Setup::random(cfg, &mut rng));
            while st.phase == PH_DRAFT {
                st.legal(&mut legal);
                let (a, q) = (legal[rng.below(legal.len())], st.to_move());
                parts(&st, q, &mut own);
                picked(&st, a, &mut own);
                st.apply(a as usize);
                parts(&st, q, &mut then);
                own.sort_unstable();
                then.sort_unstable();
                assert_eq!(own, then);
            }
            table(&st, &mut own);
            assert!(own.len() > 20 && own.iter().all(|&t| (OWN..ALL).contains(&(t as usize))));
        }
    }
}
