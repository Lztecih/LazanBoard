//! Training data in memory: games are replayed from their action lists and
//! random decisions are turned into batches.

use crate::acts::{encode_full, NFULL};
use crate::encode::*;
use crate::hex::Bits;
use crate::mcts::{exact, Outcome, NV, VP_SCALE};
use crate::record::*;
use crate::rng::Rng;
use crate::state::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Positions are kept every so many actions; the others are replayed.
const EVERY: usize = 32;
/// Numbers per sample besides policy and final buildings:
/// win 5, place 5, points 5, present 5, kind of sample 1 (policy target: 0
/// none, 1 of a deep search, 2 of a quick one; 3 a position beside the course
/// of the game: no policy and nothing about the end), final levels 20, final
/// cities 5, final buildings 5, final area 5, final points for area 5 and for
/// science 5, points still to come before the final scoring 5.
pub const NTARGET: usize = 71;

/// What is written for each sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// The inputs of `encode`, and the first `NTARGET_PLAIN` of the numbers above.
    Plain,
    /// All inputs, with what every legal action brings (`acts.rs`).
    Wide,
}
pub const NTARGET_PLAIN: usize = 56;

impl Form {
    pub fn sizes(self) -> (usize, usize) {
        match self {
            Form::Plain => (NIN, NTARGET_PLAIN),
            Form::Wide => (NFULL, NTARGET),
        }
    }
}

/// Policy targets of some decisions of a game.
struct Targets {
    /// The decision and where its target starts in `policy`; one more entry
    /// marks the end.
    of: Box<[(u32, u32)]>,
    /// Action and probability in 1/65535.
    policy: Box<[(u16, u16)]>,
}

impl Targets {
    fn new(g: &GameRec, flag: u8) -> Targets {
        Targets::of(g.recs.iter().map(|r| (r.flags & flag != 0).then_some(&r.policy[..])))
    }

    fn of<'a>(all: impl Iterator<Item = Option<&'a [(u16, f32)]>>) -> Targets {
        let (mut of, mut policy) = (Vec::new(), Vec::new());
        for (i, p) in all.enumerate() {
            if let Some(p) = p {
                of.push((i as u32, policy.len() as u32));
                policy.extend(p.iter().map(|&(a, p)| (a, (p * 65535.0).round() as u16)));
            }
        }
        of.push((u32::MAX, policy.len() as u32));
        Targets { of: of.into(), policy: policy.into() }
    }

    fn get(&self, r: usize) -> Option<&[(u16, u16)]> {
        let k = self.of.binary_search_by_key(&(r as u32), |x| x.0).ok()?;
        Some(&self.policy[self.of[k].1 as usize..self.of[k + 1].1 as usize])
    }

    fn len(&self) -> usize {
        self.of.len() - 1
    }
}

/// How often each of some things was drawn, up to 255.
struct Uses(Box<[AtomicU8]>);

impl Uses {
    fn new(n: usize) -> Uses {
        Uses((0..n).map(|_| AtomicU8::new(0)).collect())
    }

    fn of(&self, k: usize) -> u8 {
        self.0[k].load(Ordering::Relaxed)
    }

    fn count(&self, k: usize) {
        self.0[k].update(Ordering::Relaxed, Ordering::Relaxed, |u| u.saturating_add(1));
    }
}

/// Positions the searches of a game looked into beside its course.
struct Asides {
    /// The decision, and where the way from there starts in `path`; one more
    /// entry marks the end.
    of: Box<[(u16, u32)]>,
    path: Box<[u16]>,
    /// 3 numbers per player in half precision.
    worth: Box<[u16]>,
    /// What to do there, for some of them.
    lessons: Targets,
    uses: Uses,
}

impl Asides {
    fn new(g: &GameRec) -> Asides {
        let (mut of, mut path, mut worth) = (vec![], vec![], vec![]);
        for (i, r) in g.recs.iter().enumerate() {
            for l in &r.looks {
                of.push((i as u16, path.len() as u32));
                path.extend_from_slice(&l.path);
                for part in 0..3 {
                    worth.extend((0..g.vp.len()).map(|q| half(l.value[5 * part + q])));
                }
            }
        }
        let uses = Uses::new(of.len());
        of.push((u16::MAX, path.len() as u32));
        let lessons = Targets::of(g.recs.iter().flat_map(|r| &r.looks).map(|l| (!l.policy.is_empty()).then_some(&l.policy[..])));
        Asides { of: of.into(), path: path.into(), worth: worth.into(), lessons, uses }
    }

    fn len(&self) -> usize {
        self.of.len() - 1
    }
}

/// A game in memory, packed: a long run keeps tens of millions of decisions.
struct Loaded {
    /// Positions every so many actions. A game without policy targets, of
    /// which there are many and little is asked, has only the first.
    snaps: Box<[State]>,
    every: usize,
    actions: Box<[u16]>,
    /// Actions played before each decision.
    steps: Box<[u16]>,
    /// Smoothed outcome of each decision (TD(lambda) over the search values),
    /// 3 numbers per player in half precision.
    td: Box<[u16]>,
    full: Targets,
    quick: Targets,
    asides: Asides,
    /// The targets are from searches in the last round as well.
    searched: bool,
    /// Of the decisions, in whichever way they were drawn.
    uses: Uses,
    end: State,
    fin: Outcome,
    /// Where something was tried, and what the position was worth there: for
    /// the decisions before, that stands for the result.
    tried: Box<[(u32, Outcome)]>,
}

/// Can these actions be played one after another from here?
fn leads_on(st: &State, path: &[u16], legal: &mut Vec<u16>) -> bool {
    let mut st = st.clone();
    path.iter().all(|&a| {
        if st.over() {
            return false;
        }
        st.legal(legal);
        let good = legal.contains(&a);
        if good {
            st.apply(a as usize);
        }
        good
    })
}

impl Loaded {
    fn new(mut g: GameRec, lambda: f32) -> Option<Loaded> {
        let mut st = State::from_setup(&g.setup);
        let every = if g.recs.iter().any(|r| !r.policy.is_empty()) { EVERY } else { usize::MAX };
        let mut snaps = Vec::with_capacity(g.actions.len() / every + 1);
        let mut legal = Vec::new();
        let mut decisions = g.recs.iter_mut().peekable();
        for (i, &a) in g.actions.iter().enumerate() {
            if i % every == 0 {
                snaps.push(st.clone());
            }
            // what a search looked at under other rules may lead nowhere today
            while let Some(r) = decisions.next_if(|r| r.step as usize <= i) {
                r.looks.retain(|l| leads_on(&st, &l.path, &mut legal));
            }
            // games recorded by an engine with other rules are turned down
            st.legal(&mut legal);
            if st.over() || a < PATCH as u16 && !legal.contains(&a) {
                return None;
            }
            st.apply(a as usize);
        }
        let n = st.n();
        if !st.over() || (0..n).any(|q| st.p[q].vp != g.vp[q]) {
            return None;
        }
        if g.recs.iter().any(|r| r.step as usize >= g.actions.len()) {
            return None;
        }
        // values no search can have found: the file is damaged
        if g.recs.iter().any(|r| !r.value.iter().all(|x| x.abs() < 1000.0)) {
            return None;
        }
        let fin = exact(&st);
        let mut td = vec![0u16; g.recs.len() * 3 * n];
        let mut acc = fin;
        for t in (0..g.recs.len()).rev() {
            // what came of trying something else does not say what this
            // position is worth
            if g.recs[t].flags & TRIED != 0 {
                acc = g.recs[t].value;
            }
            for part in 0..3 {
                for q in 0..n {
                    td[(3 * t + part) * n + q] = half(acc[5 * part + q]);
                }
            }
            if g.recs[t].flags & VALUED != 0 {
                for k in 0..NV {
                    acc[k] = lambda * acc[k] + (1.0 - lambda) * g.recs[t].value[k];
                }
            }
        }
        Some(Loaded {
            snaps: snaps.into(),
            every,
            steps: g.recs.iter().map(|r| r.step).collect(),
            td: td.into(),
            full: Targets::new(&g, FULL),
            quick: Targets::new(&g, QUICK),
            asides: Asides::new(&g),
            searched: g.recs.iter().any(|r| r.flags & SEARCHED != 0),
            uses: Uses::new(g.recs.len()),
            actions: g.actions.into(),
            end: st,
            fin,
            tried: g.recs.iter().enumerate().filter(|x| x.1.flags & TRIED != 0).map(|(t, r)| (t as u32, r.value)).collect(),
        })
    }

    fn uses(&self, pool: Pool) -> &Uses {
        match pool {
            Pool::All | Pool::Deep => &self.uses,
            Pool::Beside => &self.asides.uses,
        }
    }

    fn state(&self, step: usize) -> State {
        let k = step / self.every;
        let mut st = self.snaps[k].clone();
        for &a in &self.actions[k * self.every..step] {
            st.apply(a as usize);
        }
        // what a player of a real table converted after the turn is not known before it
        st.forget_late();
        st
    }
}

pub struct Batch<'a> {
    pub x: &'a mut [u16],
    pub policy: &'a mut [u16],
    pub mask: &'a mut [u8],
    pub target: &'a mut [f32],
    pub occ: &'a mut [u8],
}

/// What a row is drawn from.
#[derive(Clone, Copy, PartialEq)]
enum Pool {
    /// All decisions.
    All,
    /// Those of deep searches.
    Deep,
    /// Positions beside the games.
    Beside,
}

#[derive(Default)]
pub struct Replay {
    games: VecDeque<Loaded>,
    /// Running totals of decisions, of full-search decisions and of positions
    /// beside the games.
    all: Vec<u64>,
    full: Vec<u64>,
    beside: Vec<u64>,
    pub rejected: u64,
    /// Share of the rows of a batch that are positions beside the games.
    pub aside: f32,
    /// Every row is the least used of so many random ones (none: any one).
    pub fresh: usize,
}

/// Spread `n` jobs over threads.
fn spread(n: usize, threads: usize, job: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                job(i);
            });
        }
    });
}

/// Pointer that may be shared between threads writing disjoint rows.
struct Rows<T>(*mut T);
unsafe impl<T> Sync for Rows<T> {}
impl<T> Rows<T> {
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, i: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(i * len), len)
    }
}

impl Replay {
    pub fn load(&mut self, path: &str, lambda: f32, threads: usize) -> std::io::Result<usize> {
        let games: Vec<Mutex<Option<GameRec>>> = read_file(path)?.into_iter().map(|g| Mutex::new(Some(g))).collect();
        let out: Vec<Mutex<Option<Loaded>>> = games.iter().map(|_| Mutex::new(None)).collect();
        spread(games.len(), threads, |i| {
            let g = games[i].lock().unwrap().take().unwrap();
            *out[i].lock().unwrap() = Loaded::new(g, lambda);
        });
        let mut added = 0;
        for l in out {
            match l.into_inner().unwrap() {
                Some(l) if !l.steps.is_empty() => {
                    self.games.push_back(l);
                    added += 1;
                }
                _ => self.rejected += 1,
            }
        }
        self.index();
        Ok(added)
    }

    /// Drop the oldest games until at most `max` decisions remain.
    pub fn trim(&mut self, max: u64) {
        let mut total = self.decisions();
        while total > max && self.games.len() > 1 {
            total -= self.games.pop_front().unwrap().steps.len() as u64;
        }
        self.index();
    }

    fn index(&mut self) {
        let sums = |f: &dyn Fn(&Loaded) -> usize| {
            let mut t = 0;
            self.games
                .iter()
                .map(|g| {
                    t += f(g) as u64;
                    t
                })
                .collect::<Vec<u64>>()
        };
        let all = sums(&|g| g.steps.len());
        let full = sums(&|g| g.full.len());
        let beside = sums(&|g| g.asides.len());
        self.all = all;
        self.full = full;
        self.beside = beside;
    }

    pub fn games(&self) -> usize {
        self.games.len()
    }

    pub fn decisions(&self) -> u64 {
        self.all.last().copied().unwrap_or(0)
    }

    pub fn full_decisions(&self) -> u64 {
        self.full.last().copied().unwrap_or(0)
    }

    /// How many positions beside the games there are.
    pub fn asides(&self) -> u64 {
        self.beside.last().copied().unwrap_or(0)
    }

    /// Any one of the pool: its game, and which decision or position of that.
    fn any(&self, rng: &mut Rng, pool: Pool) -> (&Loaded, usize) {
        let sums = match pool {
            Pool::All => &self.all,
            Pool::Deep => &self.full,
            Pool::Beside => &self.beside,
        };
        let k = rng.below(*sums.last().unwrap() as usize) as u64;
        let g = sums.partition_point(|&s| s <= k);
        let before = if g == 0 { 0 } else { sums[g - 1] };
        let (g, k) = (&self.games[g], (k - before) as usize);
        (g, if pool == Pool::Deep { g.full.of[k].0 as usize } else { k })
    }

    /// The least used of `fresh` random ones, of equals the first: nearly
    /// everything is learnt once before anything is learnt twice, and little
    /// leaves the window unused. Decisions that say nothing about the choice must
    /// not be passed over for the others: two in three are those of odd players
    /// (`Game::odd`), who end well behind. Without them the forecast takes whoever
    /// is to move for better than the rest, and drops as soon as he has moved.
    fn draw(&self, rng: &mut Rng, pool: Pool) -> (&Loaded, usize) {
        (0..self.fresh.max(1)).map(|_| self.any(rng, pool)).min_by_key(|(g, k)| g.uses(pool).of(*k)).unwrap()
    }

    /// Fill a batch. `full_share` of the rows come from full searches only;
    /// value targets are `mix` parts final result, the rest smoothed values:
    /// `mix[0]` for win share and place, `mix[1]` for the points.
    #[allow(clippy::too_many_arguments)]
    pub fn sample(&self, n: usize, seed: u64, threads: usize, full_share: f32, mix: [f32; 2], form: Form, out: Batch) {
        let (inputs, targets) = form.sizes();
        assert_eq!(out.x.len(), n * inputs);
        assert_eq!(out.policy.len(), n * NPOLICY);
        assert_eq!(out.mask.len(), n * NPOLICY);
        assert_eq!(out.target.len(), n * targets);
        assert_eq!(out.occ.len(), n * MAXP * CELLS);
        let (x, policy, mask, target, occ) = (
            Rows(out.x.as_mut_ptr()),
            Rows(out.policy.as_mut_ptr()),
            Rows(out.mask.as_mut_ptr()),
            Rows(out.target.as_mut_ptr()),
            Rows(out.occ.as_mut_ptr()),
        );
        spread(n, threads, |i| {
            let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(i as u64));
            // rows are disjoint, one per job
            let (x, policy, mask, target, occ) = unsafe {
                (
                    x.row(i, inputs),
                    policy.row(i, NPOLICY),
                    mask.row(i, NPOLICY),
                    target.row(i, targets),
                    occ.row(i, MAXP * CELLS),
                )
            };
            if form == Form::Wide && self.asides() > 0 && rng.unit() < self.aside {
                let (g, k) = self.draw(&mut rng, Pool::Beside);
                g.uses(Pool::Beside).count(k);
                return fill_aside(g, k, x, policy, mask, target, occ);
            }
            let full = self.full_decisions() > 0 && rng.unit() < full_share;
            let pool = if full { Pool::Deep } else { Pool::All };
            let (g, r) = self.draw(&mut rng, pool);
            g.uses(pool).count(r);
            fill(g, r, mix, form, x, policy, mask, target, occ);
        });
    }
}

/// Points as the network tells them: from those a player has.
fn ahead(st: &State, q: usize, points: f32) -> f32 {
    (points - st.p[q].vp as f32 - VP_LEFT[st.round as usize]) / VP_SCALE
}

/// A position beside the game: all that is known is what the search thought,
/// of some also what it would do (kind 4 instead of 3).
fn fill_aside(g: &Loaded, k: usize, x: &mut [u16], policy: &mut [u16], mask: &mut [u8], target: &mut [f32], occ: &mut [u8]) {
    let a = &g.asides;
    let mut st = g.state(g.steps[a.of[k].0 as usize] as usize);
    for &act in &a.path[a.of[k].1 as usize..a.of[k + 1].1 as usize] {
        st.apply(act as usize);
    }
    policy.fill(0);
    mask.fill(0);
    target.fill(0.0);
    occ.fill(0);
    let mut legal = Vec::new();
    st.legal(&mut legal);
    encode_full(&st, &legal, legal.iter().copied(), x);
    for &a in &legal {
        mask[policy_index(a as usize)] = 1;
    }
    let n = st.n();
    let worth = &a.worth[k * 3 * n..(k + 1) * 3 * n];
    for (k, &q) in slots(&st).iter().enumerate().take(n) {
        target[k] = unhalf(worth[q]);
        target[5 + k] = unhalf(worth[n + q]);
        target[10 + k] = ahead(&st, q, unhalf(worth[2 * n + q]));
        target[15 + k] = 1.0;
    }
    target[20] = 3.0;
    if let Some(list) = a.lessons.get(k) {
        tell(list, policy);
        target[20] = 4.0;
    }
}

/// The probabilities of a lesson, made to add up to 1.
fn tell(list: &[(u16, u16)], policy: &mut [u16]) {
    let sum: f32 = list.iter().map(|p| p.1 as f32).sum();
    for &(a, p) in list {
        policy[policy_index(a as usize)] = half(p as f32 / sum);
    }
}

#[allow(clippy::too_many_arguments)]
fn fill(
    g: &Loaded,
    r: usize,
    mix: [f32; 2],
    form: Form,
    x: &mut [u16],
    policy: &mut [u16],
    mask: &mut [u8],
    target: &mut [f32],
    occ: &mut [u8],
) {
    let st = g.state(g.steps[r] as usize);
    policy.fill(0);
    mask.fill(0);
    target.fill(0.0);
    occ.fill(0);
    let mut legal = Vec::new();
    st.legal(&mut legal);
    match form {
        Form::Plain => encode(&st, x),
        Form::Wide => encode_full(&st, &legal, legal.iter().copied(), x),
    }
    for &a in &legal {
        mask[policy_index(a as usize)] = 1;
    }
    for (kind, list) in [(1.0, g.full.get(r)), (2.0, g.quick.get(r))] {
        let Some(list) = list else { continue };
        // In older games this is the move of a plan for the rest of the last
        // round: one of many orders to do the same things in. As a target it
        // says too much.
        if form == Form::Wide && !g.searched && st.round == 6 && list.len() == 1 && legal.len() > 1 {
            continue;
        }
        tell(list, policy);
        target[20] = kind;
    }
    let slot = slots(&st);
    let n = st.n();
    let td = &g.td[r * 3 * n..(r + 1) * 3 * n];
    let fin = g.tried.iter().find(|x| x.0 as usize >= r).map_or(&g.fin, |x| &x.1);
    for k in 0..n {
        let q = slot[k];
        let v = |part: usize| {
            let m = mix[part / 2];
            m * fin[5 * part + q] + (1.0 - m) * unhalf(td[part * n + q])
        };
        target[k] = v(0);
        target[5 + k] = v(1);
        target[10 + k] = ahead(&st, q, v(2));
        target[15 + k] = 1.0;
        let e = &g.end.p[q];
        for d in 0..4 {
            target[21 + 4 * k + d] = e.sci[d] as f32 / 12.0;
        }
        target[41 + k] = e.city_count() as f32 / 4.0;
        target[46 + k] = e.occ.count_ones() as f32 / 16.0;
        target[51 + k] = g.end.area(q) as f32 / 16.0;
        if form == Form::Wide {
            let [area, science, _] = g.end.final_parts[q];
            target[56 + k] = area as f32 / 18.0;
            target[61 + k] = science as f32 / 16.0;
            target[66 + k] = (g.end.p[q].vp - area - science - st.p[q].vp) as f32 / 100.0;
        }
        for h in Bits(e.occ) {
            occ[k * CELLS + CELL[h] as usize] = 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{Look, Rec, SEARCHED};

    /// A game of random actions with a record for each.
    fn game(seed: u64, flags: impl Fn(usize) -> u8) -> GameRec {
        let mut rng = Rng::new(seed);
        let setup = Setup::random(Config { players: 3, draft: 0, map: 0, exp: 0 }, &mut rng);
        let mut st = State::from_setup(&setup);
        let (mut legal, mut actions, mut recs) = (Vec::new(), Vec::new(), Vec::new());
        while !st.over() {
            st.legal(&mut legal);
            let a = legal[rng.below(legal.len())];
            let mut value = [0.0; NV];
            value[10..13].fill(50.0);
            recs.push(Rec { step: actions.len() as u16, flags: flags(actions.len()), value, policy: vec![], looks: vec![] });
            actions.push(a);
            st.apply(a as usize);
        }
        let vp = st.p[..3].iter().map(|p| p.vp).collect();
        GameRec { setup, actions, recs, vp }
    }

    #[test]
    fn positions_beside_the_games_are_told_as_the_search_saw_them() {
        let g = game(5, |_| VALUED);
        // after the 30th decision: what another action leads to, and what follows
        let (at, mut st) = (30, State::from_setup(&g.setup));
        g.actions[..at].iter().for_each(|&a| st.apply(a as usize));
        let (mut legal, mut path) = (vec![], vec![]);
        for i in 0..3 {
            st.legal(&mut legal);
            let a = *legal.iter().rev().find(|&&a| i > 0 || a != g.actions[at]).unwrap_or(&legal[0]);
            st.apply(a as usize);
            path.push(a);
        }
        let mut value = [0.0; NV];
        (value[0], value[6], value[12]) = (0.25, 0.5, 70.0);
        st.legal(&mut legal);
        assert!(legal.len() > 1);
        // without and with what to do there
        for lesson in [vec![], vec![(legal[0], 0.75), (legal[1], 0.25)]] {
            let mut g = g.clone();
            g.recs[at].looks.push(Look { path: path.clone(), value, policy: lesson.clone() });
            // as it comes back from a file
            let file = std::env::temp_dir().join(format!("aoi_looks_{}.aog", std::process::id()));
            let file = file.to_str().unwrap();
            let mut w = Writer::create(file).unwrap();
            w.push(&g).unwrap();
            w.finish().unwrap();
            let back = read_file(file).unwrap();
            std::fs::remove_file(file).unwrap();
            let (a, b) = (&back[0].recs[at].looks[0], &g.recs[at].looks[0]);
            assert!((&a.path, a.value) == (&b.path, b.value) && a.policy.len() == b.policy.len());
            assert!(a.policy.iter().zip(&b.policy).all(|(x, y)| x.0 == y.0 && (x.1 - y.1).abs() < 1e-4));
            assert!(back[0].recs[at].flags == VALUED && back[0].recs[at + 1].looks.is_empty());

            let mut r = Replay { aside: 1.0, ..Default::default() };
            r.games.extend(back.into_iter().map(|g| Loaded::new(g, 0.9).unwrap()));
            r.index();
            assert_eq!((r.asides(), r.decisions()), (1, g.recs.len() as u64));
            let (inputs, targets) = Form::Wide.sizes();
            let (mut x, mut policy, mut mask) = (vec![0; inputs], vec![1; NPOLICY], vec![0; NPOLICY]);
            let (mut target, mut occ) = (vec![0.0; targets], vec![1; MAXP * CELLS]);
            let out = Batch { x: &mut x, policy: &mut policy, mask: &mut mask, target: &mut target, occ: &mut occ };
            r.sample(1, 3, 1, 1.0, [0.5; 2], Form::Wide, out);
            let mut same = vec![0; inputs];
            encode_full(&st, &legal, legal.iter().copied(), &mut same);
            assert!(x == same && occ.iter().all(|&o| o == 0));
            for (i, &p) in policy.iter().enumerate() {
                let want: f32 = lesson.iter().filter(|x| policy_index(x.0 as usize) == i).map(|x| x.1).sum();
                assert!((unhalf(p) - want).abs() < 1e-3);
            }
            assert_eq!(mask.iter().filter(|&&m| m == 1).count(), legal.len());
            let slot = slots(&st);
            for k in 0..3 {
                let (q, t) = (slot[k], &target);
                assert_eq!((t[k], t[5 + k], t[15 + k]), (value[q], value[5 + q], 1.0));
                assert!((t[10 + k] - ahead(&st, q, value[10 + q])).abs() < 1e-3);
            }
            assert!(target[20] == if lesson.is_empty() { 3.0 } else { 4.0 } && target[21..].iter().all(|&t| t == 0.0));
        }
    }

    #[test]
    fn everything_comes_once_before_anything_comes_twice() {
        // with so many candidates there is always one that was not used yet
        let mut r = Replay { fresh: 4000, ..Default::default() };
        r.games.extend([11, 12].map(|seed| Loaded::new(game(seed, |i| if i % 3 == 0 { FULL } else { 0 }), 0.9).unwrap()));
        r.index();
        let draw = |n: usize, seed: u64, full_share: f32| {
            let (inputs, targets) = Form::Wide.sizes();
            let (mut x, mut policy, mut mask) = (vec![0; n * inputs], vec![0; n * NPOLICY], vec![0; n * NPOLICY]);
            let (mut target, mut occ) = (vec![0.0; n * targets], vec![0; n * MAXP * CELLS]);
            let out = Batch { x: &mut x, policy: &mut policy, mask: &mut mask, target: &mut target, occ: &mut occ };
            r.sample(n, seed, 1, full_share, [0.5; 2], Form::Wide, out);
        };
        let used = |u: u8| r.games.iter().map(|g| (0..g.steps.len()).filter(|&k| g.uses.of(k) == u).count()).sum::<usize>();
        let n = r.decisions() as usize;
        assert!(r.full_decisions() as usize > n / 4);
        // through the list of deep ones and through that of all decisions
        draw(n / 2, 3, 0.2);
        assert_eq!((used(0), used(1)), (n - n / 2, n / 2));
        draw(n - n / 2, 4, 0.0);
        assert_eq!(used(1), n);
        draw(100, 5, 0.0);
        assert_eq!((used(1), used(2)), (n - 100, 100));
        let u = Uses::new(1);
        (0..300).for_each(|_| u.count(0));
        assert_eq!(u.of(0), 255);
    }

    #[test]
    fn what_was_tried_out_says_nothing_about_the_moves_before() {
        let at = 20;
        let points = |g: GameRec, r: usize| {
            let l = Loaded::new(g, 1.0).unwrap();
            let form = Form::Wide;
            let (inputs, targets) = form.sizes();
            let (mut x, mut policy, mut mask) = (vec![0; inputs], vec![0; NPOLICY], vec![0; NPOLICY]);
            let (mut target, mut occ) = (vec![0.0; targets], vec![0; MAXP * CELLS]);
            fill(&l, r, [1.0, 1.0], form, &mut x, &mut policy, &mut mask, &mut target, &mut occ);
            let st = l.state(l.steps[r] as usize);
            let q = slots(&st)[0];
            (target[10] * VP_SCALE + st.p[q].vp as f32 + VP_LEFT[st.round as usize], l.end.p[q].vp as f32)
        };
        let usual = |i: usize| VALUED | SEARCHED | if i == at { TRIED } else { 0 };
        for r in [0, 7, at, at + 1, at + 9] {
            let (told, end) = points(game(3, usual), r);
            let want = if r <= at { 50.0 } else { end };
            assert!((told - want).abs() < 0.1, "{r}: {told} for {want}");
        }
    }
}
