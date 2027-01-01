//! What the search misjudges, learnt from how games really ended.
//!
//! The deep searches of self-play draw their action from the improved policy:
//! noise decides between actions that look about as good. So the stored games
//! hold an experiment. Wherever an action had the probability p it was taken in
//! a share of about p, whatever else is special about the position. If games in
//! which it was taken then end better than those in which it was not, by more
//! than the search expected, the search thinks too little of it. One point is
//! nothing against the twenty by which the results of equal players scatter, so
//! a network learns such things slowly; some million decisions show them.
//!
//! Every action has marks: its kind, whether somebody else could take the same
//! thing right now, which faction or tile it picks. A ridge regression finds by
//! how many points an action with a mark is better than the search says. A
//! search adds that to the actions of its root (`Params::amend`), where it was
//! measured. In the last round a planner chooses and nothing is added.
//!
//! What a search thinks of an action by itself is what it made of the first idea
//! of the network it asked, less what the lessons of then added. It has to be
//! that very network: a later one has learnt to prefer what the lessons praise,
//! so with it they confirm themselves and grow. That went on for half a day in
//! December 2026, until the same network without that mistake won by four points
//! against itself. Networks also get better, so newer games count more, and of
//! the lessons only as much as older ones proved true in the games after them.
//!
//! No lessons are in use since 29 December 2026, 14:29: the network of 120M
//! samples played 1.4 +- .5 points better without them. Before any are used
//! again they have to win a match against none.
//!
//! The experiment is too coarse for what goes together, a faction and a tile
//! for instance. That is learnt in other ways, for drafts in `combo.rs`, for the
//! actions of the game in `after.rs` and for positions in `stand.rs`, which a
//! search adds wherever it gets to; the experiment then tells whether a choice by
//! those does as much good as they say, and the marks say what is left.

use crate::after::{self, After};
use crate::combo::{self, Combo};
use crate::data::*;
use crate::encode::{policy_index, results, unhalf, NOUT};
use crate::hex::N;
use crate::late::fill;
use crate::mcts::{shared, Outcome, Params, NV, PER_POINT};
use crate::net::Gpu;
use crate::acts::{settle, tell_all};
use crate::record::{read_file, FULL, TRIED, VALUED};
use crate::stand::{self, Stand};
use crate::state::*;
use crate::think::evaluate;
use crate::trace::*;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const KINDS: [&str; 18] = [
    "build", "terraform", "guild", "school", "palace", "university", "annex", "river city", "sail", "terra", "innovation",
    "scholar", "special", "pass", "convert", "tunnel", "flight", "other",
];
const POWER: usize = KINDS.len();
/// Kinds of main actions, the power and book actions one by one.
const NK: usize = POWER + 6 + XBOOKACT;
/// The same again, times how late it is: -1 in round 1, 1 in round 5.
const LATE: usize = NK;
/// Something others could take right now; the same for the leader among them.
const WANTED: usize = 2 * NK;
const SPACE: usize = WANTED + 6;
const SPECIAL: usize = SPACE + 3;
const PASS: usize = SPECIAL + SPECIAL_IDS.len();
const INNOV: usize = PASS + XBONUS;
const COMP: usize = INNOV + XINNOV;
const CITY: usize = COMP + XCOMP;
const TILE: usize = CITY + XCITY;
/// From here on what is picked in the draft.
const DRAFT: usize = TILE + XPALACES;
const TERRAIN: usize = DRAFT + XFACTIONS;
const PALACE: usize = TERRAIN + 7;
const BONUS: usize = PALACE + XPALACES;
pub const MARKS: usize = BONUS + XBONUS;
/// In the regression there are also what `combo.rs` and `after.rs` say, the
/// latter for each family of actions in two parts.
const SAYS: usize = MARKS + 1;
/// And what `stand.rs` says about the position an action leads to.
const STANDS: usize = SAYS + 2 * after::FAMILIES.len();
const TERMS: usize = STANDS + 1;
/// Networks get better, so old games say less about the one in use. The games
/// are counted in so many parts by their age, each part `FADES` times as much as
/// the one after it. Which of these it is, and how much of what older games say
/// is still true, is found by predicting each part, but the first `FIRST`, from
/// those before it.
const AGES: usize = 10;
const FIRST: usize = 5;
const FADES: [f64; 7] = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4];

/// What the marks are called, in their order.
fn names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let kinds: Vec<String> = KINDS
            .iter()
            .map(|x| x.to_string())
            .chain((1..=6).map(|k| format!("power P{k}")))
            .chain(BOOK_IDS.iter().map(|k| format!("book B{k}")))
            .collect();
        let mut v = kinds.clone();
        v.extend(kinds.iter().map(|k| format!("late {k}")));
        for what in ["action", "hex", "innovation"] {
            v.extend([format!("wanted {what}"), format!("wanted {what} of the leader")]);
        }
        v.extend((1..=3).map(|k| format!("scholar to {k}")));
        v.extend(SPECIAL_IDS.iter().map(|k| k.to_string()));
        v.extend((0..XBONUS).map(|k| format!("pass for {}", bonus_id(k))));
        v.extend((1..=XINNOV).map(|k| format!("innovation I{k}")));
        v.extend((1..=XCOMP).map(|k| format!("competency C{k}")));
        v.extend(CITY_IDS.iter().map(|k| format!("city CT{k}")));
        v.extend((1..=XPALACES).map(|k| format!("palace tile {k}")));
        v.extend(FACTION_IDS.iter().map(|k| format!("draft faction {k}")));
        v.extend(TERRAIN_IDS.iter().map(|k| format!("draft terrain {k}")));
        v.extend((1..=XPALACES).map(|k| format!("draft palace {k}")));
        v.extend((0..XBONUS).map(|k| format!("draft bonus {}", bonus_id(k))));
        assert_eq!(v.len(), MARKS);
        v
    })
}

fn kind(a: usize) -> usize {
    let name = match a {
        _ if a < G0 => match a / N {
            H_TB => "build",
            H_T | H_TP => "terraform",
            H_GUILD => "guild",
            H_SCHOOL => "school",
            H_PALACE => "palace",
            H_UNIV => "university",
            H_ANNEX => "annex",
            H_PLACE => "river city",
            _ => "other",
        },
        A_SAIL => "sail",
        A_TERRA => "terra",
        A_SCHOLAR..A_POWER => "scholar",
        A_POWER..A_BOOK => return POWER + a - A_POWER,
        A_TUNNEL => "tunnel",
        A_FLIGHT => "flight",
        _ if INNOVS.has(a) => "innovation",
        _ if SPECIALS.has(a) => "special",
        _ if is_pass(a) => "pass",
        _ if is_conversion(a) => "convert",
        _ => match BOOKS.of(a) {
            Some(k) => return POWER + 6 + k,
            None => "other",
        },
    };
    KINDS.iter().position(|k| *k == name).unwrap()
}

/// What the others could do if it were their turn.
struct Rivals {
    can: Vec<Vec<u16>>,
    lead: usize,
}

impl Rivals {
    /// `points`: the final points expected of every seat.
    fn new(st: &State, points: &[f32]) -> Rivals {
        let me = st.to_move();
        let mut can = vec![vec![]; st.n()];
        for q in (0..st.n()).filter(|&q| q != me && !st.p[q].passed) {
            st.legal_main(q, &mut can[q]);
        }
        let lead = (0..st.n()).filter(|&q| q != me).max_by(|&a, &b| points[a].total_cmp(&points[b])).unwrap();
        Rivals { can, lead }
    }

    fn want(&self, q: usize, act: u16) -> bool {
        if shared(act) || INNOVS.has(act as usize) {
            return self.can[q].contains(&act);
        }
        // the hex, with or without a building
        self.can[q].iter().any(|&b| (b as usize) < G0 && b as usize / N <= H_TP && b as usize % N == act as usize % N)
    }
}

/// Say what marks an action has, and how strong each is.
fn marks(st: &State, rivals: Option<&Rivals>, act: u16, mut mark: impl FnMut(usize, f32)) {
    let a = act as usize;
    match st.top().kind {
        T_DRAFT => match a {
            A_COLOR..A_BONUS => {
                let c = a - A_COLOR;
                mark(TERRAIN + c, 1.0);
                // in a Standard draft they come with a faction and a bonus
                if st.set_faction[c] != NONE {
                    mark(DRAFT + st.set_faction[c] as usize, 1.0);
                }
                if st.set_bonus[c] != NONE {
                    mark(BONUS + st.set_bonus[c] as usize, 1.0);
                }
            }
            _ => {
                for (block, at) in [(BONUSES, BONUS), (FACTIONS, DRAFT), (PALACES, PALACE)] {
                    if let Some(i) = block.of(a) {
                        mark(at + i, 1.0);
                    }
                }
            }
        },
        T_MAIN if st.round < 6 => {
            let k = kind(a);
            mark(k, 1.0);
            mark(LATE + k, (st.round as f32 - 3.0) / 2.0);
            match a {
                _ if (A_SCHOLAR..A_POWER).contains(&a) => mark(SPACE + 2 - (a - A_SCHOLAR) % 3, 1.0),
                _ => {
                    for (block, at) in [(SPECIALS, SPECIAL), (PASSES, PASS), (INNOVS, INNOV)] {
                        if let Some(i) = block.of(a) {
                            mark(at + i, 1.0);
                        }
                    }
                }
            }
            let what = match a {
                _ if shared(act) => Some(0),
                _ if a < G0 && a / N <= H_TP => Some(1),
                _ if INNOVS.has(a) => Some(2),
                _ => None,
            };
            if let Some((r, what)) = rivals.zip(what) {
                let at = WANTED + 2 * what;
                if (0..r.can.len()).any(|q| r.want(q, act)) {
                    mark(at, 1.0);
                }
                if r.want(r.lead, act) {
                    mark(at + 1, 1.0);
                }
            }
        }
        T_COMP | T_CITY | T_PALACE if st.round < 6 => {
            for (block, at) in [(COMPS, COMP), (CITIES, CITY), (PALACES, TILE)] {
                if let Some(i) = block.of(a) {
                    mark(at + i, 1.0);
                }
            }
        }
        _ => {}
    }
}

/// By how many points an action with each mark is better than a search says.
#[derive(Clone, Debug, PartialEq)]
pub struct Amend {
    points: [f32; MARKS],
    /// What goes together in a draft.
    pub combo: Combo,
    /// What the actions of the game are worth, depending on the position.
    pub after: After,
    /// What positions are worth beyond what the network says, for all of them
    /// a search gets to.
    pub stand: Stand,
}

/// More than this is a mistake in the measurement.
const MOST: f32 = 4.0;
/// The same for what `after.rs` says, and for the sum. Moles with the Workshop
/// tile in round 2 end twenty points better than a network thought that had
/// never seen it.
const MOST_AFTER: f32 = 25.0;

impl Default for Amend {
    fn default() -> Amend {
        Amend { points: [0.0; MARKS], combo: Combo::default(), after: After::default(), stand: Stand::default() }
    }
}

/// By how many points each of these actions of a draft makes a better set than
/// expected.
fn sets(combo: &Combo, st: &State, acts: impl Iterator<Item = u16>, out: &mut Vec<f32>) {
    let (mut own, mut table) = (vec![], vec![]);
    combo::parts(st, st.to_move(), &mut own);
    combo::table(st, &mut table);
    let (n, before) = (own.len(), combo.of(&own, &table));
    out.extend(acts.map(|a| {
        own.truncate(n);
        combo::picked(st, a, &mut own);
        combo.of(&own, &table) - before
    }));
}

impl Amend {
    /// The points of these actions; `value` is the outcome expected here.
    pub fn of(&self, st: &State, value: &Outcome, acts: impl Iterator<Item = u16>, out: &mut Vec<f32>) {
        out.clear();
        if !matches!(st.top().kind, T_DRAFT | T_MAIN | T_COMP | T_CITY | T_PALACE) || st.round > 5 {
            return;
        }
        let acts: Vec<u16> = acts.collect();
        if st.top().kind == T_DRAFT {
            sets(&self.combo, st, acts.iter().copied(), out);
        } else {
            let mut own = vec![];
            after::traits(st, &mut own);
            out.extend(acts.iter().map(|&a| after::class(st, a).map_or(0.0, |c| self.after.of(c, &own).iter().sum())));
        }
        let rivals = (st.top().kind == T_MAIN).then(|| Rivals::new(st, &value[10..]));
        for (x, &a) in out.iter_mut().zip(&acts) {
            marks(st, rivals.as_ref(), a, |k, size| *x += size * self.points[k]);
            *x = x.clamp(-MOST_AFTER, MOST_AFTER);
        }
    }

    /// A line for each mark: its points, and what it is called.
    pub fn read(text: &str) -> Result<Amend, String> {
        let mut a = Amend::default();
        for line in text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (x, name) = line.trim().split_once(' ').ok_or("expected points and a name")?;
            let x: f32 = x.parse().map_err(|_| format!("not a number of points: {x}"))?;
            if !x.is_finite() {
                return Err("not a number".into());
            }
            if let Some(set) = name.trim().strip_prefix("set ") {
                a.combo.read(x.clamp(-MOST, MOST), set);
                continue;
            }
            if let Some(what) = name.trim().strip_prefix("after ") {
                a.after.read(x.clamp(-MOST_AFTER, MOST_AFTER), what);
                continue;
            }
            if let Some(what) = name.trim().strip_prefix("stand ") {
                a.stand.read(x, what);
                continue;
            }
            // a mark this version does not know any more is no harm
            if let Some(k) = names().iter().position(|n| n == name.trim()) {
                a.points[k] = x.clamp(-MOST, MOST);
            }
        }
        Ok(a)
    }

    pub fn write(&self) -> String {
        let mut o = String::from("# points by which an action is better than the search says, see engine/src/amend.rs\n");
        for (x, name) in self.points.iter().zip(names()) {
            let _ = writeln!(o, "{x:+.3} {name}");
        }
        self.combo.write(&mut o);
        self.after.write(&mut o);
        self.stand.write(&mut o);
        o
    }
}

/// What the searches of this program use, for `Params::amend`.
static NOW: AtomicPtr<Amend> = AtomicPtr::new(std::ptr::null_mut());

/// None: nothing is known.
pub fn current() -> Option<&'static Amend> {
    unsafe { NOW.load(Ordering::Acquire).as_ref() }
}

/// Use this from now on. The old one stays, as a search may be reading it: a
/// kilobyte every few hours.
pub fn install(a: Option<Amend>) {
    NOW.store(a.map_or(std::ptr::null_mut(), |a| Box::into_raw(Box::new(a))), Ordering::Release);
}

/// The sums for a regression, of decisions that come in groups with a mean of
/// their own.
#[derive(Clone)]
struct Sums {
    xx: Vec<f64>,
    xy: Vec<f64>,
    yy: f64,
    /// Of each group: how many, sum of y and of x.
    groups: BTreeMap<u16, (f64, f64, Vec<f64>)>,
}

impl Sums {
    fn new() -> Sums {
        Sums { xx: vec![0.0; TERMS * TERMS], xy: vec![0.0; TERMS], yy: 0.0, groups: BTreeMap::new() }
    }

    fn add(&mut self, group: u16, x: &[(usize, f64)], y: f64) {
        let g = self.groups.entry(group).or_insert_with(|| (0.0, 0.0, vec![0.0; TERMS]));
        g.0 += 1.0;
        g.1 += y;
        self.yy += y * y;
        for &(i, a) in x {
            g.2[i] += a;
            self.xy[i] += a * y;
            for &(j, b) in x {
                self.xx[i * TERMS + j] += a * b;
            }
        }
    }

    /// Put others to these, each counted `w` times.
    fn join(&mut self, o: &Sums, w: f64) {
        self.yy += w * o.yy;
        self.xx.iter_mut().zip(&o.xx).for_each(|(a, b)| *a += w * b);
        self.xy.iter_mut().zip(&o.xy).for_each(|(a, b)| *a += w * b);
        for (k, v) in &o.groups {
            let g = self.groups.entry(*k).or_insert_with(|| (0.0, 0.0, vec![0.0; TERMS]));
            g.0 += w * v.0;
            g.1 += w * v.1;
            g.2.iter_mut().zip(&v.2).for_each(|(a, b)| *a += w * b);
        }
    }

    /// Parts from the oldest to the newest, each counted `fade` times as much as
    /// the one after it.
    fn faded(parts: &[Sums], fade: f64) -> Sums {
        let mut all = Sums::new();
        parts.iter().rev().enumerate().for_each(|(k, p)| all.join(p, fade.powi(k as i32)));
        all
    }

    /// Take the means of the groups out.
    fn centred(mut self) -> Sums {
        for (n, y, x) in self.groups.values() {
            self.yy -= y * y / n;
            let some: Vec<usize> = (0..TERMS).filter(|&i| x[i] != 0.0).collect();
            for &i in &some {
                self.xy[i] -= x[i] * y / n;
                for &j in &some {
                    self.xx[i * TERMS + j] -= x[i] * x[j] / n;
                }
            }
        }
        self
    }

    fn count(&self) -> f64 {
        self.groups.values().map(|g| g.0).sum()
    }

    /// Points of the marks, and their errors, if they are expected to be of a
    /// size of `spread`.
    fn solve(&self, spread: impl Fn(usize) -> f64) -> (Vec<f64>, Vec<f64>) {
        let noise = self.yy / self.count().max(1.0);
        // Cholesky
        let mut l = self.xx.clone();
        for i in 0..TERMS {
            l[i * TERMS + i] += noise / spread(i).powi(2);
        }
        for i in 0..TERMS {
            for j in 0..=i {
                let s: f64 = (0..j).map(|k| l[i * TERMS + k] * l[j * TERMS + k]).sum();
                let x = l[i * TERMS + j] - s;
                l[i * TERMS + j] = if i == j { x.max(1e-9).sqrt() } else { x / l[j * TERMS + j] };
            }
        }
        let solve = |b: &[f64]| {
            let mut x = b.to_vec();
            for i in 0..TERMS {
                let s: f64 = (0..i).map(|k| l[i * TERMS + k] * x[k]).sum();
                x[i] = (x[i] - s) / l[i * TERMS + i];
            }
            for i in (0..TERMS).rev() {
                let s: f64 = (i + 1..TERMS).map(|k| l[k * TERMS + i] * x[k]).sum();
                x[i] = (x[i] - s) / l[i * TERMS + i];
            }
            x
        };
        let errors = (0..TERMS).map(|i| {
            let mut e = vec![0.0; TERMS];
            e[i] = 1.0;
            (noise * solve(&e)[i]).sqrt()
        });
        (solve(&self.xy), errors.collect())
    }

    /// What happened times what these points say, and that times itself: the
    /// first over the second is the share of it that comes true.
    fn agree(&self, points: &[f64]) -> (f64, f64) {
        let xy: f64 = points.iter().zip(&self.xy).map(|(a, b)| a * b).sum();
        let xx: f64 = (0..TERMS).map(|i| points[i] * (0..TERMS).map(|j| self.xx[i * TERMS + j] * points[j]).sum::<f64>()).sum();
        (xy, xx)
    }
}

/// A deep search of a stored game.
struct Spot {
    st: State,
    legal: Vec<u16>,
    policy: Vec<(u16, f32)>,
    /// Index of what was played.
    played: usize,
    marks: Vec<Vec<(usize, f64)>>,
    /// The outcome the search expected.
    value: Outcome,
    /// By how much the game ended better for the player than expected, in points.
    miss: f64,
    group: u16,
    /// What a table about positions says of those the actions lead to, for the
    /// one who acts: the new one, and the one the search had (empty: it had none).
    now: Vec<f64>,
    then: Vec<f64>,
}

/// Units of the logarithm by which a deep search of self-play raises an action
/// that is a point better.
fn steep(p: &Params) -> f64 {
    const TRIED: f32 = 65.0; // simulations through the best action of 256
    (p.c_scale * (p.c_visit + TRIED) * PER_POINT) as f64
}

fn spots(path: &str, table: &Stand, had: Option<&Stand>) -> Vec<Spot> {
    let util = Params::default().util;
    let mut spots = vec![];
    for game in read_file(path).unwrap_or_default() {
        let mut st = State::from_setup(&game.setup);
        let n = st.n();
        let mut end = [0.0; NV];
        for (q, (w, p, s)) in results(&game.vp).into_iter().enumerate() {
            (end[q], end[5 + q], end[10 + q]) = (w, p, s);
        }
        // what comes of something tried out says nothing about the decisions before
        let mut ends = vec![(usize::MAX, util.of(&end, n))];
        ends.extend(game.recs.iter().rev().filter(|r| r.flags & TRIED != 0).map(|r| (r.step as usize, util.of(&r.value, n))));
        let mut recs = game.recs.iter().peekable();
        for (i, &act) in game.actions.iter().enumerate() {
            while ends.last().unwrap().0 <= i {
                ends.pop();
            }
            let end = &ends.last().unwrap().1;
            while recs.peek().is_some_and(|r| (r.step as usize) < i) {
                recs.next();
            }
            let deep = |r: &&crate::record::Rec| r.step as usize == i && r.flags & (FULL | VALUED | TRIED) == FULL | VALUED && r.policy.len() > 1;
            let known = matches!(st.top().kind, T_DRAFT | T_MAIN | T_COMP | T_CITY | T_PALACE) && st.round < 6;
            if let Some(r) = recs.peek().copied().filter(|r| known && deep(r)) {
                if let Some(played) = r.policy.iter().position(|x| x.0 == act) {
                    let me = st.to_move();
                    let rivals = (st.top().kind == T_MAIN).then(|| Rivals::new(&st, &r.value[10..]));
                    let marks = r.policy.iter().map(|&(a, _)| {
                        let mut v = vec![];
                        marks(&st, rivals.as_ref(), a, |k, x| v.push((k, x as f64)));
                        v
                    });
                    let marks = marks.collect();
                    let mut legal = vec![];
                    st.legal(&mut legal);
                    let miss = ((end[me] - util.of(&r.value, n)[me]) / PER_POINT) as f64;
                    let group = st.top().kind as u16 * 8 + st.round as u16;
                    let (mut now, mut then) = (vec![], vec![]);
                    for &(a, _) in &r.policy {
                        let mut b = st.clone();
                        b.apply(a as usize);
                        // its plain questions answered
                        settle(&mut b, me, st.round, &mut legal);
                        if st.phase != PH_ACTION || b.over() || b.round != st.round {
                            // the tables differ from round to round
                            now.clear();
                            then.clear();
                            break;
                        }
                        now.push(table.of(&b)[me] as f64);
                        if let Some(t) = had {
                            then.push(t.of(&b)[me] as f64);
                        }
                    }
                    st.legal(&mut legal);
                    spots.push(Spot { st: st.clone(), legal, policy: r.policy.clone(), played, marks, value: r.value, miss, group, now, then });
                }
            }
            st.apply(act as usize);
        }
    }
    spots
}

/// A stored file of games, and what its searches had been told.
pub struct Source {
    pub path: String,
    pub told: Option<Arc<Amend>>,
    /// How much they trusted values, see `Params::c_scale`.
    pub scale: f32,
    /// When it was written, in seconds.
    pub at: u64,
}

/// A network of the run, and when it was written.
pub struct Then {
    pub net: Gpu,
    pub told: i32,
    pub at: u64,
}


/// `<dir>/scales.txt` tells since when (in seconds) a run weighs values how much.
fn scales(dir: &str) -> Vec<(u64, f32)> {
    let text = std::fs::read_to_string(format!("{dir}/scales.txt")).unwrap_or_default();
    text.lines().filter_map(|l| l.split_once(' ').and_then(|(t, x)| Some((t.parse().ok()?, x.trim().parse().ok()?)))).collect()
}

/// The weight of values in the searches of a run at a time.
pub fn scale_at(dir: &str, seconds: u64) -> f32 {
    scales(dir).iter().rev().find(|x| x.0 <= seconds).map_or(Params::default().c_scale, |x| x.1)
}

/// Self-play of a run begins with this weight.
pub fn note_scale(dir: &str, seconds: u64, scale: f32) -> std::io::Result<()> {
    if scale_at(dir, seconds) == scale {
        return Ok(());
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/scales.txt"))?;
    std::io::Write::write_all(&mut f, format!("{seconds} {scale}\n").as_bytes())
}

/// What stored games say. `net` is the network that will play with the lessons.
/// `then` are those of the run from the oldest to the newest: what a search
/// thought of an action by itself is what it made of the policy of the network
/// it asked, and a later one has learnt from the lessons already. With `net` in
/// their place the lessons of 29 December 2026 came out a third too large, and
/// the more so the longer they were in use. `tries` are files of games that
/// begin with something that was tried out. The report has the marks that count
/// most, and how well what older games say predicts those after them.
pub fn learn(net: &Gpu, files: &[Source], tries: &[String], threads: usize, wait: &(dyn Fn() + Sync), then: &[Then]) -> (Amend, String) {
    let mut paths: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
    let (table, about) = stand::learn(net, &paths, 8, threads, wait);
    let combos = combo::learn(&paths, threads);
    paths.extend_from_slice(tries);
    let afters = after::learn(&paths, threads);
    let next = AtomicUsize::new(0);
    let total: Mutex<[Sums; AGES]> = Mutex::new(std::array::from_fn(|_| Sums::new()));
    let gpu = Mutex::new(net);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut sums: [Sums; AGES] = std::array::from_fn(|_| Sums::new());
                let mut row: BTreeMap<usize, f64> = BTreeMap::new();
                let (mut set, mut told, mut traits) = (vec![], vec![], vec![]);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(f) = files.get(i) else { break };
                    let had = f.told.as_ref().map(|t| &t.stand).filter(|t| !t.is_empty());
                    let steep = steep(&Params { c_scale: f.scale, ..Params::default() });
                    let spots = spots(&f.path, &table, had);
                    let mut logits: Vec<Vec<f64>> = vec![vec![]; spots.len()];
                    let g = gpu.lock().unwrap();
                    wait();
                    // the one that played lay between two of them
                    let mut nets: Vec<(&Gpu, Option<i32>, f64)> = vec![];
                    match then.iter().rposition(|x| x.at <= f.at).or((!then.is_empty()).then_some(0)) {
                        Some(k) => {
                            let (a, b) = (&then[k], &then[(k + 1).min(then.len() - 1)]);
                            let w = if b.at > a.at { (f.at.saturating_sub(a.at) as f64 / (b.at - a.at) as f64).min(1.0) } else { 0.0 };
                            nets.extend([(&a.net, Some(a.told), 1.0 - w), (&b.net, Some(b.told), w)].into_iter().filter(|x| x.2 > 0.0));
                        }
                        None => nets.push((&g, None, 1.0)),
                    }
                    spots.iter().zip(&mut logits).for_each(|(s, l)| *l = vec![0.0; s.policy.len()]);
                    for (net, told, w) in nets {
                        if let Some(v) = told {
                            tell_all(v);
                        }
                        evaluate(net, spots.len(), &|i, x| fill(&spots[i].st, &spots[i].legal, x), &mut |i, out| {
                            let s = &spots[i];
                            let at = |a: u16| s.legal.iter().position(|&x| x == a).and_then(|k| out.get(NOUT + k)).map_or(0.0, |&x| unhalf(x));
                            for (l, &(a, _)) in logits[i].iter_mut().zip(&s.policy) {
                                *l += w * (unhalf(out[policy_index(a as usize)]) + at(a)) as f64;
                            }
                        });
                    }
                    drop(g);
                    for (s, logits) in spots.iter().zip(&logits) {
                        let sum: f64 = s.policy.iter().map(|x| x.1 as f64).sum();
                        let acts = || s.policy.iter().map(|x| x.0);
                        row.clear();
                        set.clear();
                        told.clear();
                        if s.st.top().kind == T_DRAFT {
                            sets(&combos.halves[i % 2], &s.st, acts(), &mut set);
                        } else {
                            after::traits(&s.st, &mut traits);
                        }
                        if let Some(t) = &f.told {
                            t.of(&s.st, &s.value, acts(), &mut told);
                        }
                        let mut y = s.miss;
                        for (k, &(a, p)) in s.policy.iter().enumerate() {
                            let p = p as f64 / sum;
                            // taken or not, against its probability
                            let d = (k == s.played) as u8 as f64 - p;
                            // what the search thought of it itself, without what it was told
                            let known = told.get(k).map_or(0.0, |x| *x as f64) + s.then.get(k).unwrap_or(&0.0);
                            y -= d * ((p.ln() - logits[k]) / steep - known);
                            if let Some(x) = s.now.get(k) {
                                *row.entry(STANDS).or_default() += d * x;
                            }
                            for &(m, x) in &s.marks[k] {
                                *row.entry(m).or_default() += d * x;
                            }
                            if let Some(x) = set.get(k) {
                                *row.entry(MARKS).or_default() += d * *x as f64;
                            } else if let Some(c) = after::class(&s.st, a) {
                                let two = afters.halves[i % 2].of(c, &traits);
                                for (j, x) in two.into_iter().enumerate() {
                                    *row.entry(SAYS + 2 * after::family(c) + j).or_default() += d * x as f64;
                                }
                            }
                        }
                        let x: Vec<(usize, f64)> = row.iter().map(|(&k, &v)| (k, v)).collect();
                        sums[i * AGES / files.len()].add(s.group, &x, y);
                    }
                }
                let mut t = total.lock().unwrap();
                t.iter_mut().zip(&sums).for_each(|(a, b)| a.join(b, 1.0));
            });
        }
    });
    let parts = total.into_inner().unwrap();
    let count: f64 = parts.iter().map(|p| p.count()).sum();
    // what is good at all the marks know better: they go by choices alone
    let spread = |k: usize| if k < MARKS { 0.5 } else if (SAYS..STANDS).contains(&k) && (k - SAYS) % 2 == 0 { 1e-3 } else { 1.0 };
    let later: Vec<Sums> = parts[FIRST..].iter().map(|p| p.clone().centred()).collect();
    let noise = later.iter().map(|p| p.yy).sum::<f64>() / later.iter().map(|p| p.count()).sum::<f64>().max(1.0);
    // how much of the squared miss goes away, with which fade, and what comes true
    let mut best = (0.0, 1.0, 1.0);
    let mut fades = String::new();
    for fade in FADES {
        let shares: Vec<(f64, f64)> = later.iter().enumerate().map(|(k, p)| p.agree(&Sums::faded(&parts[..FIRST + k], fade).centred().solve(spread).0)).collect();
        let (xy, xx) = shares.iter().fold((0.0, 0.0), |a, x| (a.0 + x.0, a.1 + x.1));
        let gain = xy * xy / xx;
        if xy > 0.0 && gain > best.0 {
            best = (gain, fade, (xy / xx).min(1.2));
        }
        let each: Vec<String> = shares.iter().map(|x| format!("{:.2}", x.0 / x.1)).collect();
        let _ = writeln!(fades, "  each part counted {fade} times the next: explains {:.0}, comes true by {:.2}±{:.2}; part by part {}", gain / noise, xy / xx, (noise / xx).sqrt(), each.join(" "));
    }
    let whole = Sums::faded(&parts, best.1);
    let (mut found, errors) = whole.centred().solve(spread);
    found.iter_mut().for_each(|x| *x *= best.2);
    let mut new = Amend { points: [0.0; MARKS], combo: combos.all, after: afters.all, stand: table };
    for (x, y) in new.points.iter_mut().zip(&found) {
        *x = (*y as f32).clamp(-MOST, MOST);
    }
    // how much of what the other two say is true of choices
    let share = |k: usize| found[k].clamp(0.0, 1.2) as f32;
    new.combo.believe(share(MARKS));
    new.after.believe(&std::array::from_fn(|f| [0, 1].map(|j| share(SAYS + 2 * f + j))), &afters.tried);
    // Of what makes positions better than expected not all makes the choice better
    // that leads there. But a search that adds all of it wherever it gets to won
    // .8±.4 points more in 1,600 games: halfway between.
    new.stand.believe((share(STANDS) + 1.0) / 2.0);
    let mut report = format!("{}{}positions: {about}", combos.report, afters.report);
    let _ = writeln!(report, "{} files, {count} deep searches; what older games say about those after them:", files.len());
    report += &fades;
    let _ = writeln!(report, "true of what is said about sets: {:.2}±{:.2}", found[MARKS], errors[MARKS]);
    for (f, name) in after::FAMILIES.iter().enumerate() {
        let k = SAYS + 2 * f + 1;
        let _ = writeln!(report, "true of what is said after {name}: {:.2}±{:.2}", found[k], errors[k]);
    }
    let _ = writeln!(report, "true of what is said about positions: {:.2}±{:.2}", found[STANDS], errors[STANDS]);
    let mut order: Vec<usize> = (0..MARKS).collect();
    order.sort_by(|&a, &b| (found[b] / errors[b]).abs().total_cmp(&(found[a] / errors[a]).abs()));
    for &k in order.iter().take(30) {
        let _ = writeln!(report, "{:+6.2}±{:.2} {}", found[k], errors[k], names()[k]);
    }
    (new, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn a_run_remembers_how_it_searched() {
        let dir = std::env::temp_dir().join(format!("aoi-scales-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_str().unwrap();
        assert_eq!(scale_at(d, 50), 1.5);
        note_scale(d, 60, 1.5).unwrap();
        assert!(!dir.join("scales.txt").exists());
        note_scale(d, 100, 3.0).unwrap();
        note_scale(d, 150, 3.0).unwrap();
        note_scale(d, 200, 1.5).unwrap();
        assert_eq!([99, 100, 199, 200, 999].map(|t| scale_at(d, t)), [1.5, 3.0, 3.0, 1.5, 1.5]);
        assert_eq!(std::fs::read_to_string(dir.join("scales.txt")).unwrap(), "100 3\n200 1.5\n");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_file_keeps_everything() {
        let mut rng = Rng::new(1);
        let mut a = Amend { points: std::array::from_fn(|_| (8000.0 * rng.unit()).round() / 1000.0 - 4.0), ..Amend::default() };
        a.combo.read(1.25, "philosophers with B6");
        a.combo.read(-0.5, "swamp");
        a.after.read(0.75, "innovation I13 if moles");
        let b = Amend::read(&a.write()).unwrap();
        assert!(a.points.iter().zip(&b.points).all(|(x, y)| (x - y).abs() < 1e-4));
        assert!(a.combo == b.combo && a.combo != Combo::default());
        assert!(a.after == b.after && a.after != After::default());
        assert!(Amend::read("nonsense").is_err() && Amend::read("NaN build").is_err());
        assert_eq!(Amend::read("+1.0 something forgotten\n").unwrap(), Amend::default());
    }

    /// Every action of a game has the marks it should, and only the coins get
    /// the points of the coins.
    #[test]
    fn marks_fit_the_actions() {
        let coins = Amend::read("1.5 power P4\n0.25 wanted action").unwrap();
        let (mut legal, mut out) = (vec![], vec![]);
        let mut seen = 0;
        for g in 0..40u64 {
            let mut rng = Rng::new(g);
            let players = 2 + g as usize % 4;
            let cfg = Config { players: players as u8, draft: (g % 5) as u8, map: (players == 2) as u8, exp: 0 };
            let mut st = State::from_setup(&Setup::random(cfg, &mut rng));
            while !st.over() {
                st.legal(&mut legal);
                coins.of(&st, &[0.0; NV], legal.iter().copied(), &mut out);
                if st.top().kind == T_MAIN && st.round < 6 {
                    for (&a, &x) in legal.iter().zip(&out) {
                        let base = if a as usize == A_POWER + PA_COINS { 1.5 } else { 0.0 };
                        assert!(x == base || shared(a) && x == base + 0.25, "{} {x}", describe(&st, a as usize));
                        seen += (x == 1.75) as usize;
                    }
                }
                st.apply(legal[rng.below(legal.len())] as usize);
            }
        }
        assert!(seen > 20);
    }

    /// A made-up experiment gives back the points that were put in.
    #[test]
    fn regression_finds_what_is_there() {
        let mut rng = Rng::new(2);
        let mut s = Sums::new();
        for i in 0..200_000 {
            let (a, b) = (rng.below(6), rng.below(6));
            let p = 0.2 + 0.6 * rng.unit() as f64;
            let t = (rng.unit() as f64) < p;
            let d = t as u8 as f64 - p;
            let truth = [0.0, 1.0, -0.5, 0.0, 2.0, 0.0];
            let y = 3.0 + d * (truth[a] - truth[b]) + 5.0 * (rng.unit() as f64 - 0.5);
            let x: Vec<(usize, f64)> = if a == b { vec![] } else { vec![(a.min(b), if a < b { d } else { -d }), (a.max(b), if a < b { -d } else { d })] };
            s.add((i % 3) as u16, &x, y);
        }
        let (x, e) = s.centred().solve(|_| 5.0);
        for (k, want) in [(1, 1.0), (2, -0.5), (4, 2.0)] {
            assert!((x[k] - x[0] - want).abs() < 0.12, "{k}: {} ±{}", x[k] - x[0], e[k]);
        }
    }
}
