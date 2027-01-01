//! Many games at once: every worker thread runs lanes of games in lockstep
//! with the GPU. The same code serves self-play and matches between agents.

use crate::acts::tell_here;
use crate::{after, amend, goal};
use crate::heur::{Heuristic, Weights as HeurWeights};
use crate::mcts::*;
use crate::net::Gpu;
use crate::plan::{follow, plan, Step};
use crate::record::*;
use crate::rng::Rng;
use crate::state::*;
use crate::think::evaluate;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

/// Who plays a seat.
#[derive(Clone)]
pub enum Agent {
    /// Network number, search settings.
    Net { model: usize, params: Params },
    Heur { w: HeurWeights, budget: usize, temp: f32 },
}

/// Search effort in self-play: some decisions get a full search and a policy
/// target, the others a quick one. Few deep searches teach the network more
/// than many shallow ones, most of all where it is unsure: measured against
/// searches of 2048 simulations, what a deep search adds grows about like the
/// square root of what the best prior leaves to the other actions. So that is
/// the chance of a full search, times `full_rate`, but at least `check` times
/// `full_rate`; and `minor` times as much for the small decisions within an
/// action (books, scholars, power), where little is lost.
#[derive(Clone, Copy, Debug)]
pub struct Caps {
    pub full: Params,
    pub fast: Params,
    pub full_rate: f32,
    pub check: f32,
    pub minor: f32,
    /// Share of games whose draft is picked at random, for coverage.
    pub random_draft: f32,
    /// Share of players with an odd taste. They show the network positions its
    /// own style never reaches; their choices are no policy targets.
    pub odd: f32,
    /// Share of players who do not search but take what comes to their mind,
    /// some nearly always the best of it and some hardly ever. Against equals
    /// alone the network never sees what weaker players leave to it. Their
    /// choices are no policy targets either.
    pub weak: f32,
    /// Share of players who hurry for what only one can have in a round, the
    /// power and book actions, and take more of the power that neighbours
    /// offer, two thirds of them as much as strong people do. Among players who
    /// all wait for the last good moment the network never learns that somebody
    /// else may be faster. No policy targets from them.
    pub eager: f32,
    /// Share of players who once in the game try something that the search
    /// thinks a little worse: some innovation tile, say, after some round. What
    /// the network thinks little of from the start is never played, and it
    /// never learns otherwise. Moles took the Workshop tile in none of a
    /// hundred games, and it was worth nine points to them in round 2. Just
    /// anything would not do: tiles taken at random cost fourteen points.
    pub tries: f32,
    /// Share of games with a planned last round (see plan.rs): what is worth
    /// how much before it depends on how well it is played. Plans take
    /// `width` tries per level and are made anew every `renew` turns. A plan
    /// looks at the own points only, so for two it does harm: tables with
    /// fewer than `late_from` players do without.
    pub late: f32,
    pub late_from: usize,
    pub width: usize,
    pub renew: usize,
    /// So many positions a deep search looked into are kept with it, for the
    /// value of what was not played.
    pub looks: usize,
    /// Those that so many simulations went through also teach what to do there (0: none does).
    pub taught: u32,
    /// Share of the places for games, and so of the evaluations, that go to
    /// light games, in which nobody searches: everyone takes what comes to
    /// their mind, the draft by the odds of the policy, the rest nearly always
    /// the best of it. Such a game costs a thirtieth of one with searches and
    /// tells as much about what its positions were worth. Only that is learnt
    /// from it. It counts up to the last round, which the other games plan:
    /// from there on the network says how it would end.
    pub light: f32,
}

/// Of the decisions of a light game one in so many is kept.
const LIGHT: usize = 8;

/// Simulations through a position from which on its mean says more than the
/// network does at once.
const LOOKED: u32 = 8;

/// One or two random tastes, mostly for more of something. Half of these
/// players like what strong people do: they have a Palace early and twice as
/// many innovation tiles at the same moment. Among copies of itself a network
/// can wait for a tile at no risk, against people it cannot, and liking both
/// costs a player next to nothing (matches of 2026-12-29). With the expansion
/// a third of them like projections: people reserve more than twice as many
/// hexes as the network does, and it has to meet that.
fn odd_taste(exp: bool, rng: &mut Rng) -> Tilt {
    // largest size of each taste, in points: see TASTES
    const MOST: Tilt = [12.0, 6.0, 8.0, 4.0, 4.0, 4.0, 4.0, 2.5, 1.2, 3.0, 6.0];
    let mut t = Tilt::default();
    if exp && rng.below(3) == 0 {
        t[10] = 2.0 + 4.0 * rng.unit();
        return t;
    }
    if rng.below(2) == 0 {
        (t[0], t[1]) = (2.0 + 8.0 * rng.unit(), 1.0 + 5.0 * rng.unit());
        return t;
    }
    for _ in 0..1 + rng.below(2) {
        let k = rng.below(t.len() - !exp as usize);
        let size = MOST[k] * (0.25 + 0.75 * rng.unit());
        t[k] = if rng.unit() < 0.75 { size } else { -size };
    }
    t
}

/// Turns on the GPU and the Neural Engine. Two programs at once slow each
/// other down badly, so the trainer writes into a small file until when
/// (milliseconds since 1970) it wants the GPU for itself, and self-play holds
/// its batches back that long. The Neural Engine has the second number in the
/// file. The server for games against people takes both, a moment at a time,
/// whichever of them it uses: self-play on the other one would still leave it
/// too little of the processor.
pub struct Gate(std::fs::File, u64);

impl Gate {
    pub fn open(path: &str, neural: bool) -> Option<Gate> {
        let file = std::fs::OpenOptions::new().read(true).write(true).open(path).ok()?;
        Some(Gate(file, 8 * neural as u64))
    }

    /// The time, and for how many more milliseconds the one at that place is taken.
    fn left(&self, at: u64) -> (u64, u64) {
        use std::os::unix::fs::FileExt;
        let mut b = [0u8; 8];
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(u64::MAX, |d| d.as_millis() as u64);
        let until = self.0.read_exact_at(&mut b, at).map_or(0, |_| u64::from_le_bytes(b));
        (now, until.saturating_sub(now))
    }

    /// Wait until it is free. A trainer that died does not block for long.
    pub fn pass(&self) {
        while self.left(self.1).1 > 0 {
            std::thread::sleep(std::time::Duration::from_micros(300));
        }
    }

    /// Ask for both for the next `ms` milliseconds.
    pub fn hold(&self, ms: u64) {
        use std::os::unix::fs::FileExt;
        for at in [0, 8] {
            let (now, left) = self.left(at);
            if left < ms {
                let _ = self.0.write_all_at(&(now + ms).to_le_bytes(), at);
            }
        }
    }
}

/// Plans for the last round are made on threads of their own: one takes up to
/// 50 ms, in which a worker could not feed the GPU.
#[derive(Default)]
pub struct Pool {
    /// What is to be planned, and whether it is time to go.
    orders: Mutex<(VecDeque<Order>, bool)>,
    bell: Condvar,
}

/// A plan in the making.
type Hope = Arc<OnceLock<Vec<Step>>>;

struct Order {
    start: State,
    line: Vec<(u8, u8, u16)>,
    width: usize,
    seed: u64,
    done: Hope,
}

impl Pool {
    fn ask(&self, start: State, line: Vec<(u8, u8, u16)>, width: usize, seed: u64) -> Hope {
        let done = Hope::default();
        self.orders.lock().unwrap().0.push_back(Order { start, line, width, seed, done: done.clone() });
        self.bell.notify_one();
        done
    }

    /// Body of a thread that makes plans, until `close`. If it fails, `stop`
    /// tells the workers not to wait for it.
    pub fn serve(&self, stop: &AtomicBool) {
        struct Alarm<'a>(&'a AtomicBool);
        impl Drop for Alarm<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.store(true, Ordering::Relaxed);
                }
            }
        }
        let _alarm = Alarm(stop);
        loop {
            let mut q = self.orders.lock().unwrap();
            let o = loop {
                match q.0.pop_front() {
                    _ if q.1 => return,
                    Some(o) => break o,
                    None => q = self.bell.wait(q).unwrap(),
                }
            };
            drop(q);
            let me = o.start.to_move();
            let _ = o.done.set(plan(&o.start, me, &[], &o.line, o.width, 3, None, &mut Rng::new(o.seed)).steps);
        }
    }

    pub fn close(&self) {
        self.orders.lock().unwrap().1 = true;
        self.bell.notify_all();
    }
}

/// Finds out whether to save up for something, see `goal.rs`, on threads with
/// lanes of their own: that takes thousands of evaluations.
#[derive(Default)]
pub struct Scouts {
    /// Where, and whether it is time to go.
    orders: Mutex<(VecDeque<Quest>, bool)>,
    bell: Condvar,
}

/// What a scout has found, once that is known.
type Found = Arc<OnceLock<Option<after::Wish>>>;

struct Quest {
    spot: goal::Spot,
    games: usize,
    done: Found,
}

impl Scouts {
    fn ask(&self, st: State, games: usize) -> Found {
        let done = Found::default();
        let me = st.to_move();
        self.orders.lock().unwrap().0.push_back(Quest { spot: goal::Spot { st, me }, games, done: done.clone() });
        self.bell.notify_one();
        done
    }

    /// Body of the thread, until `close`.
    pub fn serve(&self, gpu: &Gpu, gate: Option<&Gate>, evals: &AtomicU64, seed: u64, stop: &AtomicBool) {
        let mut rng = Rng::new(seed);
        loop {
            let mut q = self.orders.lock().unwrap();
            while q.0.is_empty() && !q.1 {
                q = self.bell.wait(q).unwrap();
            }
            if q.1 {
                return;
            }
            // those with the same effort together
            let games = q.0[0].games;
            let n = q.0.iter().take(32).take_while(|x| x.games == games).count();
            let (spots, found): (Vec<_>, Vec<_>) = q.0.drain(..n).map(|x| (x.spot, x.done)).unzip();
            drop(q);
            let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| {
                if let Some(g) = gate {
                    g.pass();
                }
                evals.fetch_add(n as u64, Ordering::Relaxed);
                evaluate(gpu, n, row, seen)
            };
            let ways = goal::look(&mut net, &spots, goal::Effort::palace(16, games), &|| stop.load(Ordering::Relaxed), &mut rng);
            for ((s, w), f) in spots.iter().zip(&ways).zip(found) {
                let _ = f.set(goal::wish(&s.st, w).map(|x| x.0));
            }
        }
    }

    pub fn close(&self) {
        self.orders.lock().unwrap().1 = true;
        self.bell.notify_all();
    }
}

/// Where games come from: configuration and the agent of each seat.
pub trait Source: Sync {
    fn next(&self, rng: &mut Rng) -> Option<Job>;
    fn done(&self, job: Job, game: GameRec, st: &State);
    /// The same for a light game, see `Caps::light`.
    fn light(&self, job: Job, game: GameRec, st: &State) {
        self.done(job, game, st);
    }
    /// A game to go on with, light or not, from when the program last had to end.
    fn resume(&self, _light: bool) -> Option<Paused> {
        None
    }
    /// The program has to end in the middle of this one.
    fn pause(&self, _game: Paused) {}
}

pub struct Job {
    pub id: u64,
    pub setup: Setup,
    /// Agent index per seat.
    pub seats: [u8; MAXP],
    /// Lab: begin here instead of with the draft.
    pub start: Option<Box<State>>,
    /// Lab: what a seat wants, and from which round on.
    pub wish: Option<(usize, u8, after::Wish)>,
    /// What has been played already when the game begins, see `people.rs`.
    pub first: Vec<u16>,
}

/// Lab: the first choices of a decision in the last round, one after another.
struct Fan {
    real: State,
    picks: Vec<u16>,
    at: usize,
    best: Option<((i32, i32, i32, i32), u16)>,
}

/// Share of the first place, average rank, margin, own points.
fn fan_key(scores: &[i32], actor: usize) -> (i32, i32, i32, i32) {
    let vp = scores[actor];
    let ties = scores.iter().filter(|&&p| p == vp).count() as i32;
    let higher = scores.iter().filter(|&&p| p > vp).count() as i32;
    let share = if higher == 0 { 60 / ties } else { 0 };
    let margin = scores.len() as i32 * vp - scores.iter().sum::<i32>();
    (share, -(2 * higher + ties), margin, vp)
}

struct Game {
    job: Option<Job>,
    /// Nobody searches in the games at this place.
    light: bool,
    st: State,
    search: Search,
    /// Agent whose tree is held in `search`.
    owner: u8,
    /// A search for the next move is under way, with this network.
    thinking: bool,
    model: usize,
    /// Its effort is still to be settled, see `Caps`.
    open: bool,
    full: bool,
    random_draft: bool,
    /// Odd tastes of some players in self-play.
    tastes: [Tilt; MAXP],
    /// Those who do not search, and how much noise is in their choices: with
    /// 1 they follow the probabilities of the policy.
    weak: [Option<f32>; MAXP],
    /// Those who hurry for the shared actions, see `Search::eager`.
    eager: [f32; MAXP],
    /// What a player is going to try: from which round on, the class of the
    /// action, see `after::class`, and how many points worse it may look.
    tries: [Option<(u8, after::Wish)>; MAXP],
    /// The same for the decision at hand, if it is possible there.
    wish: Option<after::Wish>,
    actions: Vec<u16>,
    recs: Vec<Rec>,
    /// While an agent with a planner plays out how the last round might go,
    /// `st` is that imagined game and this the real one.
    awake: Option<State>,
    /// What everyone did in the imagined game.
    line: Vec<(u8, u8, u16)>,
    /// The last plan of every seat, and how far it was followed.
    plans: [(Vec<Step>, usize); MAXP],
    /// The same for the one who imagines, in the imagined game.
    ahead: usize,
    /// Self-play with a planned last round: turns every seat still goes on
    /// with its plan, and what the plan says for the decision at hand.
    late: bool,
    trust: [usize; MAXP],
    next: Option<(u16, usize)>,
    /// The plan the player to move waits for.
    hope: Option<Hope>,
    /// In a match: what every seat saves up for, the answer a player waits for,
    /// and how many actions there were at the last question.
    aims: [Option<after::Wish>; MAXP],
    scout: Option<Found>,
    asked: usize,
    fan: Option<Fan>,
    fanning: usize,
    rng: Rng,
    /// Network number, node and row of the evaluation asked for.
    waiting: Option<(usize, usize, usize)>,
    /// With more than one at a time: the nodes, in rows from that one on.
    wave: Vec<usize>,
}

pub struct Table<'a> {
    pub agents: &'a [Agent],
    /// Playout caps when all seats learn; None in matches. Their searches add
    /// what `amend::current` knows.
    pub caps: Option<Caps>,
    pub source: &'a dyn Source,
    pub evals: &'a AtomicU64,
    pub stop: &'a AtomicBool,
    pub gate: Option<&'a Gate>,
    /// Makes the plans; without one the workers do it themselves.
    pub pool: Option<&'a Pool>,
    /// For players with `Params::aims`.
    pub scouts: Option<&'a Scouts>,
    /// Evaluations a game may ask for at once (1: a search goes one by one).
    /// More make good use of the GPU with few games and long searches.
    pub rows: usize,
}

impl Game {
    fn new(seed: u64, table: &Table, light: bool) -> Option<Game> {
        let mut rng = Rng::new(seed);
        let job = table.source.next(&mut rng)?;
        let st = State::from_setup(&job.setup);
        let mut g = Game {
            job: None,
            light,
            search: Search::new(st.clone(), Params::default()),
            st,
            owner: NONE,
            thinking: false,
            model: 0,
            open: false,
            full: false,
            random_draft: false,
            tastes: Default::default(),
            weak: [None; MAXP],
            eager: [0.0; MAXP],
            tries: [None; MAXP],
            wish: None,
            actions: Vec::new(),
            recs: Vec::new(),
            awake: None,
            line: Vec::new(),
            plans: Default::default(),
            ahead: 0,
            late: false,
            trust: [0; MAXP],
            next: None,
            hope: None,
            aims: [None; MAXP],
            scout: None,
            asked: usize::MAX,
            fan: None,
            fanning: 0,
            rng,
            waiting: None,
            wave: Vec::new(),
        };
        if !g.resume(table) {
            g.start(job, table);
        }
        Some(g)
    }

    /// What the players of this game are like, as numbers: whether the draft is random and the last
    /// round planned, then for each seat the tastes, `weak`, `eager` and `tries`.
    fn quirks(&self) -> Vec<f32> {
        let mut x = vec![self.random_draft as u8 as f32, self.late as u8 as f32];
        for q in 0..MAXP {
            x.extend(self.tastes[q]);
            x.extend([self.weak[q].unwrap_or(-1.0), self.eager[q]]);
            x.extend(match &self.tries[q] {
                Some((from, w)) => [*from as f32, w.class as f32, w.points, w.save as u8 as f32, w.until as f32, w.calm as u8 as f32, w.known as u8 as f32],
                None => [0.0; 7],
            });
        }
        x
    }

    /// The game so far, to go on with when the program runs again. A search or a plan under way is lost.
    fn pause(self) -> Option<Paused> {
        let quirks = self.quirks();
        let job = self.job?;
        let vp = vec![0; job.setup.cfg.players as usize];
        Some(Paused { game: GameRec { setup: job.setup, actions: self.actions, recs: self.recs, vp }, light: self.light, quirks })
    }

    /// Go on with a game from before the last end of the program, if there is one left.
    fn resume(&mut self, table: &Table) -> bool {
        while let Some(old) = table.source.resume(self.light) {
            // the rules may have been corrected in between
            let fits = old.game.end().is_some_and(|st| !st.over());
            if !fits || old.quirks.len() != self.quirks().len() {
                continue;
            }
            let GameRec { setup, actions, recs, .. } = old.game;
            self.start(Job { id: 0, setup, seats: [0; MAXP], start: None, wish: None, first: actions }, table);
            self.recs = recs;
            (self.random_draft, self.late) = (old.quirks[0] > 0.0, old.quirks[1] > 0.0);
            let each = (old.quirks.len() - 2) / MAXP;
            for (q, x) in old.quirks[2..].chunks_exact(each).enumerate() {
                let (tastes, x) = x.split_at(self.tastes[q].len());
                self.tastes[q].copy_from_slice(tastes);
                self.weak[q] = (x[0] >= 0.0).then_some(x[0]);
                self.eager[q] = x[1];
                let w = after::Wish { class: x[3] as usize, points: x[4], save: x[5] > 0.0, until: x[6] as u8, calm: x[7] > 0.0, known: x[8] > 0.0 };
                self.tries[q] = (x[2] > 0.0).then_some((x[2] as u8, w));
            }
            return true;
        }
        false
    }

    fn start(&mut self, job: Job, table: &Table) {
        self.st = match &job.start {
            Some(st) => (**st).clone(),
            None => State::from_setup(&job.setup),
        };
        job.first.iter().for_each(|&a| self.st.apply(a as usize));
        self.actions.clone_from(&job.first);
        self.tries = [None; MAXP];
        if let Some((q, from, wish)) = job.wish {
            self.tries[q] = Some((from, wish));
        }
        self.job = Some(job);
        self.recs.clear();
        self.plans = Default::default();
        self.aims = [None; MAXP];
        self.asked = usize::MAX;
        self.owner = NONE;
        self.random_draft = self.job.as_ref().unwrap().first.is_empty() && table.caps.is_some_and(|c| self.rng.unit() < c.random_draft);
        self.tastes = Default::default();
        self.weak = [None; MAXP];
        self.eager = [0.0; MAXP];
        self.trust = [0; MAXP];
        self.late = !self.light && table.caps.is_some_and(|c| c.late > 0.0 && self.st.n() >= c.late_from && self.rng.unit() < c.late);
        if let Some(c) = table.caps.filter(|_| !self.light) {
            for q in 0..self.st.n() {
                if self.rng.unit() < c.odd {
                    self.tastes[q] = odd_taste(self.st.cfg.exp > 0, &mut self.rng);
                } else if c.weak > 0.0 && self.rng.unit() < c.weak {
                    self.weak[q] = Some(1.2 * self.rng.unit());
                } else if c.eager > 0.0 && self.rng.unit() < c.eager {
                    if self.rng.below(3) == 0 {
                        self.eager[q] = 1.0 + 5.0 * self.rng.unit();
                    } else {
                        // like strong people, by what they prefer beyond what a
                        // search thinks of it (examples/human.rs): what others
                        // could take, offers of power, Palace, tiles, Schools
                        self.eager[q] = 0.3 + 1.1 * self.rng.unit();
                        self.tastes[q][0] = 0.8 + 2.0 * self.rng.unit();
                        self.tastes[q][1] = self.rng.unit();
                        self.tastes[q][3] = 1.2 * self.rng.unit();
                    }
                } else if c.tries > 0.0 && self.rng.unit() < c.tries {
                    // A tile takes several rounds of saving, so the wish to save for one
                    // comes early. It ended 7 points worse than what the searches advise
                    // (258 players of 2026-12-29), so most just take a tile they can pay.
                    // Saving up for the Palace is no better on average, 8.6 points worse in
                    // 3000 positions, but where it is good it is worth a lot, and nobody
                    // finds out where without having seen it.
                    let palace = self.rng.below(8) == 0;
                    let class = if palace { after::class_of("palace") } else { after::rare(&self.st, &mut self.rng) };
                    let save = palace || after::tile_of(class).is_some() && self.rng.below(5) == 0;
                    let (last, least) = if save { (3, 8.0) } else { (5, 3.0) };
                    let points = least + 12.0 * self.rng.unit();
                    let from = 1 + self.rng.below(last) as u8;
                    let (until, calm) = if palace { (from + 1, self.rng.below(2) == 0) } else { (5, false) };
                    self.tries[q] = Some((from, after::Wish { class, points, save, until, calm, known: false }));
                }
            }
        }
    }

    /// Play one action and keep the search tree in step.
    fn play(&mut self, a: usize) {
        if self.awake.is_some() {
            self.line.push((self.st.to_move() as u8, self.st.top().kind, a as u16));
        } else {
            self.actions.push(a as u16);
        }
        let before = self.st.round;
        self.st.apply(a);
        if self.owner == NONE {
            return;
        }
        let root = self.search.root();
        let known = self.st.over() || self.st.n() == 2 && before < 6 && self.st.round == 6;
        match root.edges.iter().position(|e| e.act as usize == a) {
            Some(e) if !known && root.ready => self.search.advance(e),
            _ => self.owner = NONE,
        }
    }

    /// Move on until a network evaluation is needed. False if none is: no
    /// games are left, or there is a plan to wait for.
    fn run(&mut self, table: &Table, legal: &mut Vec<u16>, bots: &mut [Option<Heuristic>]) -> bool {
        loop {
            if self.job.is_none() {
                return false;
            }
            if let Some(done) = &self.hope {
                let Some(steps) = done.get().cloned() else { return false };
                self.hope = None;
                self.adopt(table, steps);
                continue;
            }
            if let Some(done) = &self.scout {
                let Some(&aim) = done.get() else { return false };
                self.scout = None;
                self.aims[self.st.to_move()] = aim;
            }
            if self.thinking {
                if self.open && self.search.root().ready {
                    self.settle_effort(table.caps.as_ref().unwrap());
                }
                if table.rows > 1 {
                    let each = (table.rows / self.search.rivals().max(1)).clamp(1, 8);
                    self.wave = self.search.wave(table.rows, each, &mut self.rng);
                    if let Some(&node) = self.wave.first() {
                        self.waiting = Some((self.model, node, 0));
                        return true;
                    }
                    self.decide(table);
                    continue;
                }
                match self.search.next(&mut self.rng) {
                    Next::Eval(node) => {
                        self.waiting = Some((self.model, node, 0));
                        return true;
                    }
                    Next::Done => self.decide(table),
                }
                continue;
            }
            if self.st.over() && self.awake.is_some() {
                if self.fan.is_some() {
                    self.fan_next();
                } else {
                    self.wake(table);
                }
                continue;
            }
            if self.st.over() {
                let job = self.job.take().unwrap();
                let n = self.st.n();
                let rec = GameRec {
                    setup: job.setup.clone(),
                    actions: std::mem::take(&mut self.actions),
                    recs: std::mem::take(&mut self.recs),
                    vp: (0..n).map(|q| self.st.p[q].vp).collect(),
                };
                if self.light {
                    table.source.light(job, rec, &self.st);
                } else {
                    table.source.done(job, rec, &self.st);
                }
                if self.resume(table) {
                    continue;
                }
                match table.source.next(&mut self.rng) {
                    Some(job) => self.start(job, table),
                    None => return false,
                }
                continue;
            }
            self.st.legal(legal);
            if legal.len() == 1 {
                self.play(legal[0] as usize);
                continue;
            }
            let seat = self.st.to_move();
            // in an imagined game all seats are played by the one who imagines
            let who = self.job.as_ref().unwrap().seats[self.awake.as_ref().map_or(seat, |st| st.to_move())];
            if self.random_draft && self.st.phase == PH_DRAFT {
                let a = legal[self.rng.below(legal.len())] as usize;
                self.play(a);
                continue;
            }
            match &table.agents[who as usize] {
                Agent::Heur { .. } => {
                    let a = bots[who as usize].as_mut().unwrap().choose(&self.st, legal, &mut self.rng);
                    self.play(a);
                }
                Agent::Net { model, params } => {
                    let mut params = *params;
                    let kind = self.st.top().kind;
                    if let Some(real) = &self.awake {
                        // the one who imagines goes on with the last plan as
                        // far as it still fits; the new one starts from there
                        if seat == real.to_move() {
                            if let Some(a) = follow(&self.plans[seat].0, &mut self.ahead, kind, legal) {
                                self.play(a as usize);
                                continue;
                            }
                        }
                        params = Params { sims: 1, top: 1, noise: 0.0, ..params };
                    } else if self.late && self.st.round == 6 && !self.odd(seat) {
                        if kind == T_MAIN && self.trust[seat] == 0 {
                            self.dream(seat);
                            continue;
                        }
                        let mut at = self.plans[seat].1;
                        self.next = follow(&self.plans[seat].0, &mut at, kind, legal).map(|a| (a, at));
                    } else if params.fan > 0 && self.st.round == 6 {
                        if kind == T_MAIN {
                            self.fanning = params.fan;
                        }
                        params = Params { sims: 1, top: 1, noise: 0.0, ..params };
                    } else if params.plan > 0 && self.st.round == 6 && self.st.n() >= params.plan_from {
                        if kind == T_MAIN {
                            self.dream(seat);
                            continue;
                        }
                        let (steps, at) = &mut self.plans[seat];
                        if let Some(a) = follow(steps, at, kind, legal) {
                            self.play(a as usize);
                            continue;
                        }
                    }
                    if params.aims > 0 && kind == T_MAIN && self.awake.is_none() && self.asked != self.actions.len() {
                        self.asked = self.actions.len();
                        self.aims[seat] = None;
                        if goal::open_question(&self.st) {
                            let mut st = self.st.clone();
                            hide(&mut st, &mut self.rng);
                            self.scout = Some(table.scouts.expect("no scouts").ask(st, params.aims));
                            continue;
                        }
                    }
                    if self.owner != who {
                        let mut st = self.st.clone();
                        hide(&mut st, &mut self.rng);
                        // in a match only the own seats have the agent's taste
                        let (mut tastes, mut eager) = (self.tastes, self.eager);
                        for q in 0..self.st.n() {
                            if table.caps.is_none() && self.job.as_ref().unwrap().seats[q] == who {
                                (tastes[q], eager[q]) = (params.tilt, params.eager);
                            }
                        }
                        self.search.p.tidy = params.tidy;
                        self.search.reset(st, tastes, eager);
                        self.owner = who;
                    }
                    let caps = table.caps.as_ref().filter(|_| self.awake.is_none());
                    let possible = |w: &after::Wish| {
                        // not years ahead
                        let far = w.save && goal::short(&self.st, seat, w.class).is_none_or(|x| x > 15.0);
                        !far && self.search.root().edges.iter().any(|e| after::wanted(&self.st, e.act, w) != 0.0)
                    };
                    let wish = self.tries[seat].filter(|t| self.awake.is_none() && (t.0..6).contains(&self.st.round) && possible(&t.1));
                    self.wish = wish.map(|t| t.1);
                    self.search.begin(match (caps, self.weak[seat]) {
                        (Some(c), _) if self.light => Params { sims: 1, top: 1, noise: if self.st.round == 0 { 1.0 } else { 0.3 }, sure: 2.0, ..c.fast },
                        (Some(c), Some(noise)) => Params { sims: 1, top: 1, noise, sure: 2.0, ..c.fast },
                        (Some(c), None) => {
                            let sure = if self.wish.is_some() { 2.0 } else { c.fast.sure };
                            Params { amend: amend::current(), wish: self.wish, sure, ..c.fast }
                        }
                        _ => Params { wish: self.wish.or(self.aims[seat]), ..params },
                    });
                    self.open = caps.is_some();
                    self.full = false;
                    self.model = *model;
                    self.thinking = true;
                }
            }
        }
    }

    /// Does this player choose otherwise than the network should?
    fn odd(&self, seat: usize) -> bool {
        self.weak[seat].is_some() || self.eager[seat] > 0.0 || self.tastes[seat] != Tilt::default()
    }

    /// Before the player to move plans the rest of the last round, play out
    /// how it might go.
    fn dream(&mut self, seat: usize) {
        self.awake = Some(self.st.clone());
        self.ahead = self.plans[seat].1;
        self.line.clear();
    }

    /// The imagined game is over: plan the own part anew.
    fn wake(&mut self, table: &Table) {
        self.st = self.awake.take().unwrap();
        self.owner = NONE;
        let me = self.st.to_move();
        let width = match (&table.caps, &table.agents[self.job.as_ref().unwrap().seats[me] as usize]) {
            (Some(c), _) => c.width,
            (_, Agent::Net { params, .. }) => params.plan,
            _ => unreachable!("only networks imagine"),
        };
        match table.pool {
            Some(pool) => self.hope = Some(pool.ask(self.st.clone(), std::mem::take(&mut self.line), width, self.rng.next())),
            None => {
                let steps = plan(&self.st, me, &[], &self.line, width, 3, None, &mut self.rng).steps;
                self.adopt(table, steps);
            }
        }
    }

    /// Take over a new plan; in a match also begin with it.
    fn adopt(&mut self, table: &Table, steps: Vec<Step>) {
        let me = self.st.to_move();
        if let Some(c) = &table.caps {
            self.plans[me] = (steps, 0);
            self.trust[me] = c.renew.max(1);
            return;
        }
        let a = steps[0].1 as usize;
        self.plans[me] = (steps, 1);
        self.play(a);
    }

    /// The network's view of the position is known: how deep to search?
    fn settle_effort(&mut self, c: &Caps) {
        self.open = false;
        let odd = self.odd(self.st.to_move());
        let mut chance = c.full_rate * (1.0 - self.search.best_prior()).max(0.0).sqrt().max(c.check);
        if !matches!(self.st.top().kind, T_DRAFT | T_PLACE | T_MAIN | T_CITY | T_COMP | T_INNOV | T_LIBELLA | T_FUTURE | T_CHRONO) {
            chance *= c.minor;
        }
        if !self.light && !odd && self.wish.is_none() && self.rng.unit() < chance {
            self.full = true;
            self.search.begin(Params { amend: amend::current(), ..c.full });
        }
    }

    /// The imagined game for one of the first choices is over.
    fn fan_next(&mut self) {
        let mut f = self.fan.take().unwrap();
        let me = f.real.to_move();
        let scores: Vec<i32> = self.st.p[..self.st.n()].iter().map(|p| p.vp as i32).collect();
        let key = fan_key(&scores, me);
        if f.best.is_none_or(|(k, _)| key > k) {
            f.best = Some((key, f.picks[f.at]));
        }
        f.at += 1;
        self.st = f.real.clone();
        self.owner = NONE;
        if f.at < f.picks.len() {
            let a = f.picks[f.at] as usize;
            self.fan = Some(f);
            self.play(a);
        } else {
            self.awake = None;
            self.play(f.best.unwrap().1 as usize);
        }
    }

    /// The search is over: note down what it found and play.
    fn decide(&mut self, table: &Table) {
        self.thinking = false;
        if self.fanning > 0 {
            let width = std::mem::take(&mut self.fanning);
            let mut list: Vec<(f32, u16)> = self.search.root().edges.iter().map(|e| (e.logit, e.act)).collect();
            list.sort_by(|a, b| b.0.total_cmp(&a.0));
            let picks: Vec<u16> = list.iter().take(width).map(|x| x.1).collect();
            self.awake = Some(self.st.clone());
            self.line.clear();
            self.owner = NONE;
            let a = picks[0] as usize;
            self.fan = Some(Fan { real: self.st.clone(), picks, at: 0, best: None });
            self.play(a);
            return;
        }
        let e = self.search.choose();
        let mut a = self.search.root().edges[e].act as usize;
        if table.caps.is_some() && self.awake.is_none() {
            let value = self.search.value();
            let seat = self.st.to_move();
            // without a search there is nothing to learn for the policy, and
            // from odd players it would learn their taste
            let kind = match self.full {
                true => FULL,
                false if self.light => 0,
                false if !self.odd(seat) && self.search.searched() => QUICK,
                false => 0,
            } | SEARCHED;
            let mut policy = Vec::new();
            if kind != SEARCHED {
                let least = if self.full { 5e-4 } else { 2e-3 };
                let acts: Vec<u16> = self.search.root().edges.iter().map(|e| e.act).collect();
                let t = self.search.target();
                policy = acts.into_iter().zip(t.iter().copied()).filter(|x| x.1 > least).collect();
            }
            if let Some((b, at)) = self.next.take() {
                // Played is what the plan says, which is better than what a
                // search finds. Learned is what the search says: a plan names
                // one of many orders to do the same things in, and taught as
                // the only good move it made the policy of round 6 worse.
                a = b as usize;
                self.plans[seat].1 = at;
            }
            if self.st.top().kind == T_MAIN {
                self.trust[seat] = self.trust[seat].saturating_sub(1);
            }
            let mut flags = VALUED | kind;
            if let Some(w) = self.wish.take() {
                // what comes of it does not say what this position is worth
                if self.search.swayed(e) {
                    flags |= TRIED;
                }
                if after::class(&self.st, a as u16) == Some(w.class) || !w.save {
                    self.tries[seat] = None;
                }
            }
            let most = table.caps.as_ref().map_or(0, |c| if self.full { c.looks } else { 0 });
            let taught = table.caps.as_ref().map_or(0, |c| c.taught);
            let looks = if most > 0 { self.search.looks(e, LOOKED, most, taught, &mut self.rng) } else { vec![] };
            let mut keep = true;
            if self.light {
                if self.st.round < 6 {
                    keep = self.rng.below(LIGHT) == 0;
                } else {
                    // stands for the result, once
                    keep = self.recs.last().is_none_or(|r| r.flags & TRIED == 0);
                    flags |= TRIED;
                }
            }
            if keep {
                self.recs.push(Rec { step: self.actions.len() as u16, flags, value, policy, looks });
            }
        }
        self.play(a);
    }
}

impl Default for Params {
    fn default() -> Self {
        Params {
            util: Utility::default(),
            c_visit: 50.0,
            c_scale: 1.5,
            doubt: 4.0,
            top: 8,
            sims: 32,
            noise: 0.0,
            tilt: Tilt::default(),
            sure: 2.0,
            plan: 0,
            plan_from: 4,
            tidy: true,
            fan: 0,
            eager: 0.0,
            amend: None,
            wish: None,
            aims: 0,
            stand: 1.0,
            recall: false,
        }
    }
}

/// Body of one worker thread. `lanes` are the GPU lanes it owns (the same
/// numbers on every model).
pub fn worker(table: &Table, models: &[Gpu], lanes: &[usize], seed: u64) {
    let batch = models.first().map_or(1, |g| g.batch);
    let mut bots: Vec<Option<Heuristic>> = table
        .agents
        .iter()
        .map(|a| match a {
            Agent::Heur { w, budget, temp } => Some(Heuristic::new(w.clone(), *budget, *temp)),
            _ => None,
        })
        .collect();
    let mut legal = Vec::new();
    let mut games: Vec<Vec<Game>> = Vec::new();
    let mut busy = vec![vec![false; models.len()]; lanes.len()];
    for l in 0..lanes.len() {
        let mut v = Vec::new();
        for i in 0..batch / table.rows {
            let s = seed.wrapping_mul(1_000_003).wrapping_add((l * batch + i) as u64);
            let light = table.caps.is_some_and(|c| (i as f32 + 0.5) * (table.rows as f32) < c.light * batch as f32);
            if let Some(g) = Game::new(s, table, light) {
                v.push(g);
            }
        }
        games.push(v);
    }
    loop {
        let mut any = false;
        for l in 0..lanes.len() {
            let lane = lanes[l];
            for (k, g) in models.iter().enumerate() {
                if busy[l][k] {
                    g.wait(lane);
                    busy[l][k] = false;
                }
            }
            let mut used = vec![0usize; models.len()];
            let mut waiting = false;
            for i in 0..games[l].len() {
                for step in 0..3 {
                    if let Some(g) = games[l].get(i + 3 - step) {
                        if let Some((_, node, _)) = g.waiting {
                            g.search.prefetch(node, step);
                        }
                    }
                }
                let g = &mut games[l][i];
                if let Some((model, node, row)) = g.waiting.take() {
                    if table.rows > 1 {
                        g.search.land((row..row + g.wave.len()).map(|r| models[model].output(lane, r)));
                    } else {
                        g.search.supply(node, models[model].output(lane, row));
                    }
                }
                if table.stop.load(Ordering::Relaxed) {
                    continue;
                }
                if g.run(table, &mut legal, &mut bots) {
                    let (model, node, row) = g.waiting.as_mut().unwrap();
                    *row = used[*model];
                    tell_here(models[*model].arch.told);
                    if table.rows > 1 {
                        for (i, &n) in g.wave.iter().enumerate() {
                            g.search.write_input(n, models[*model].input(lane, *row + i));
                        }
                        used[*model] += g.wave.len();
                        continue;
                    }
                    used[*model] += 1;
                    g.search.write_input(*node, models[*model].input(lane, *row));
                }
                waiting |= g.hope.is_some() || g.scout.is_some();
            }
            if waiting && used.iter().all(|&n| n == 0) {
                any = true;
                std::thread::sleep(Duration::from_micros(200));
            }
            for (k, g) in models.iter().enumerate() {
                if used[k] > 0 {
                    if let Some(gate) = table.gate {
                        gate.pass();
                    }
                    g.submit(lane, used[k]);
                    busy[l][k] = true;
                    any = true;
                    table.evals.fetch_add(used[k] as u64, Ordering::Relaxed);
                }
            }
        }
        if !any {
            break;
        }
    }
    if table.stop.load(Ordering::Relaxed) {
        games.into_iter().flatten().filter_map(Game::pause).for_each(|g| table.source.pause(g));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// Ends the program after some games, and has kept those that were under way then.
    struct Pausing<'a> {
        left: AtomicUsize,
        stop: &'a AtomicBool,
        finished: Mutex<Vec<GameRec>>,
        paused: Mutex<Vec<Paused>>,
        kept: Mutex<Vec<Paused>>,
    }

    impl Source for Pausing<'_> {
        fn next(&self, rng: &mut Rng) -> Option<Job> {
            if self.stop.load(Ordering::Relaxed) {
                return None;
            }
            let cfg = Config { players: 2 + rng.below(4) as u8, draft: rng.below(5) as u8, map: 0, exp: rng.below(3) as u8 };
            Some(Job { id: 0, setup: Setup::random(cfg, rng), seats: [0; MAXP], start: None, wish: None, first: vec![] })
        }
        fn light(&self, _: Job, game: GameRec, _: &State) {
            self.finished.lock().unwrap().push(game);
        }
        fn done(&self, _: Job, game: GameRec, _: &State) {
            self.finished.lock().unwrap().push(game);
            if self.left.fetch_sub(1, Ordering::Relaxed) == 1 {
                self.stop.store(true, Ordering::Relaxed);
            }
        }
        fn resume(&self, light: bool) -> Option<Paused> {
            let mut k = self.kept.lock().unwrap();
            let i = k.iter().position(|p| p.light == light)?;
            Some(k.swap_remove(i))
        }
        fn pause(&self, game: Paused) {
            self.paused.lock().unwrap().push(game);
        }
    }

    /// Games that were under way when the program ended are finished later, with all that had been noted.
    #[test]
    fn games_go_on_after_a_pause() {
        let quick = |sims, top| Params { sims, top, ..Params::default() };
        let caps = Caps {
            full: quick(24, 6), fast: quick(4, 3), full_rate: 0.3, check: 0.1, minor: 0.3, random_draft: 0.2, odd: 0.3, weak: 0.3, eager: 0.3, tries: 0.5,
            late: 1.0, late_from: 2, width: 2, renew: 1, looks: 2, taught: 4, light: 0.5,
        };
        let agents = [Agent::Net { model: 0, params: caps.full }];
        // what is finished, what is under way at the end, and what could not be taken up
        let play = |kept: Vec<Paused>, games: usize, seed: u64, look: &dyn Fn(&Table)| {
            let (evals, stop) = (AtomicU64::new(0), AtomicBool::new(false));
            let src = Pausing { left: games.into(), stop: &stop, finished: Mutex::default(), paused: Mutex::default(), kept: Mutex::new(kept) };
            let table = Table { agents: &agents, caps: Some(caps), source: &src, evals: &evals, stop: &stop, gate: None, pool: None, scouts: None, rows: 1 };
            look(&table);
            if games > 0 {
                worker(&table, &[Gpu::dummy(16, 1)], &[0], seed);
            }
            (src.finished.into_inner().unwrap(), src.paused.into_inner().unwrap(), src.kept.into_inner().unwrap().len())
        };
        let (_, paused, _) = play(vec![], 12, 1, &|_| ());
        // the last one to be finished has no other after it
        assert_eq!(paused.len(), 15);
        assert!(paused.iter().any(|p| p.light) && paused.iter().any(|p| !p.light && !p.game.recs.is_empty()));
        let path = std::env::temp_dir().join(format!("aoi-paused-{}", std::process::id()));
        let path = path.to_str().unwrap();
        write_paused(path, &paused).unwrap();
        let kept = read_paused(path).unwrap();
        std::fs::remove_file(path).unwrap();
        // taken up and put away again at once they are the same
        let (_, _, left) = play(kept.clone(), 0, 2, &|table| {
            for p in &paused {
                let g = Game::new(5, table, p.light).unwrap().pause().unwrap();
                assert!(paused.iter().any(|p| (p.light, &p.quirks, p.game.to_bytes()) == (g.light, &g.quirks, g.game.to_bytes())));
            }
        });
        assert_eq!(left, 0);
        let (finished, _, left) = play(kept, 40, 3, &|_| ());
        assert_eq!(left, 0);
        assert!(finished.iter().all(GameRec::sound));
        for p in &paused {
            let (n, k) = (p.game.actions.len(), p.game.recs.len());
            let g = finished.iter().find(|g| g.setup.bonus == p.game.setup.bonus && g.actions.starts_with(&p.game.actions) && g.recs.len() >= k);
            let g = g.expect("a game was lost");
            assert!(g.actions.len() > n);
            assert!(g.recs.iter().zip(&p.game.recs).all(|(a, b)| a.step == b.step && a.flags == b.flags && a.value == b.value && a.looks.len() == b.looks.len()));
            assert!(g.recs.windows(2).all(|w| w[0].step < w[1].step));
        }
    }
}
