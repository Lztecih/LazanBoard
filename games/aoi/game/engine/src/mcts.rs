//! Gumbel AlphaZero search for 2-5 players.
//!
//! Every node keeps the mean outcome of all seats (win share, place score,
//! final points); each player maximises an utility built from their own part
//! (max^n). At the root the Gumbel-top-k trick with sequential halving spreads
//! a small number of simulations; below it the deterministic rule of Danihelka
//! et al. (2022) follows the improved policy.

use crate::acts::encode_full;
use crate::after;
use crate::amend::Amend;
use crate::data::{CP_CHRONO, GUILD, RB_CHRONO, SCHOOL, UNIVERSITY};
use crate::encode::{encode, policy_index, results, slots, unhalf, NIN, NOUT, NPOLICY, VP_LEFT};
use crate::record::Look;
use crate::relate::{encode_all, NROW};
use crate::rng::Rng;
use crate::state::*;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::mem::ManuallyDrop;

pub const NV: usize = 15;
/// Outcome per seat: 0..5 win share, 5..10 place score, 10..15 final points.
pub type Outcome = [f32; NV];
pub const VP_SCALE: f32 = 40.0;

/// How a player values an outcome.
#[derive(Clone, Copy, Debug)]
pub struct Utility {
    pub win: f32,
    pub place: f32,
    /// Weight of the points margin over the mean of the others, per 100 points.
    pub margin: f32,
}

impl Default for Utility {
    fn default() -> Self {
        Utility { win: 0.4, place: 0.25, margin: 0.6 }
    }
}

impl Utility {
    /// Utility of an outcome for each of the `n` seats.
    #[inline]
    pub fn of(&self, v: &Outcome, n: usize) -> [f32; MAXP] {
        let total: f32 = v[10..10 + n].iter().sum();
        let share = 1.0 / (n - 1) as f32;
        let mut u = [0.0; MAXP];
        for q in 0..n {
            let margin = v[10 + q] - (total - v[10 + q]) * share;
            u[q] = self.win * v[q] + self.place * v[5 + q] + self.margin * 0.01 * margin;
        }
        u
    }
}

/// Things a player can be given a taste for, see `Tilt`.
pub const TASTES: [&str; 11] = [
    "palace",
    "innovation",
    "city",
    "school",
    "sailing",
    "terraforming",
    "guild",
    "building",
    "science",
    "competency",
    "projection",
];

/// Extra points a player imagines for each of the `TASTES`. A network can be
/// stuck in one style of play; players with odd tastes show it others, and
/// matches with them show what it misjudges.
pub type Tilt = [f32; TASTES.len()];
/// Utility of one point in an average position.
pub const PER_POINT: f32 = 0.017;

fn taste(st: &State, q: usize, t: &Tilt) -> f32 {
    let p = &st.p[q];
    let x = [
        p.palace_on as u8,
        p.n_innov,
        p.city_count(),
        p.cnt[SCHOOL] + p.cnt[UNIVERSITY],
        p.sail,
        p.tf,
        p.cnt[GUILD],
        p.cnt.iter().sum(),
        p.sci.iter().sum(),
        p.comps.count_ones() as u8,
        // the card and the competency that bring one
        (p.bonus == RB_CHRONO) as u8 + p.has_comp(CP_CHRONO) as u8,
    ];
    PER_POINT * x.iter().zip(t).map(|(&x, w)| x as f32 * w).sum::<f32>()
}

impl Params {
    /// Value given to the untried actions of a node, a mix of the network's
    /// value and those of the actions tried so far; and the visits of the
    /// action tried most. `edges` has to contain all edges with visits.
    #[inline]
    fn mix<'a>(&self, nd: &Node, edges: impl Iterator<Item = &'a Edge>) -> (f32, u32) {
        let (mut total, mut most) = (0, 0);
        let (mut pv, mut pq) = (0f32, 0f32);
        for e in edges.filter(|e| e.visits > 0) {
            total += e.visits;
            most = most.max(e.visits);
            pv += e.weight;
            pq += e.weight * e.worth / e.visits as f32;
        }
        let mix = if total > 0 { (nd.own + total as f32 * pq / pv.max(1e-9)) / (1 + total) as f32 } else { nd.own };
        (mix, most)
    }

    /// What the value of a tried action adds to its logit. The value of an
    /// action seen once is mostly noise, so it counts less than the others.
    #[inline(always)]
    fn gain(&self, e: &Edge, mix: f32, most: u32) -> f32 {
        let n = e.visits as f32;
        self.c_scale * (self.c_visit + most as f32) * n / (n + self.doubt) * (e.worth / n - mix)
    }
}

impl Params {
    /// What is added to the logit of an action that is so many `points` better
    /// than it looks, or that a player thinks is. As in `gain` it counts for
    /// more the longer the search: `c_visit` when the action is new, and the
    /// visits of the one tried most later on, or a long search would forget
    /// about it.
    #[inline]
    fn zeal(&self, points: f32, visits: f32) -> f32 {
        self.c_scale * visits * PER_POINT * points
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub util: Utility,
    /// Weight of values against logits: `c_scale` times `c_visit` plus the
    /// visits of the action tried most, and for an action with n visits times
    /// n / (n + `doubt`).
    pub c_visit: f32,
    pub c_scale: f32,
    pub doubt: f32,
    /// Root actions considered.
    pub top: usize,
    pub sims: usize,
    /// Strength of the Gumbel noise at the root (0 when playing for strength).
    pub noise: f32,
    /// Taste of the seats that play with these settings.
    pub tilt: Tilt,
    /// A decision whose best move has at least this prior is made without a
    /// search (above 1: always search).
    pub sure: f32,
    /// Tries per level of the planner for the last round (0: do without it),
    /// see plan.rs, and the smallest table it is used at.
    pub plan: usize,
    pub plan_from: usize,
    /// Leave out conversions that lead nowhere, see `State::sensible`.
    pub tidy: bool,
    /// Lab: in the last round play each of so many first choices of the
    /// network out once with its first choices, instead of a search.
    pub fan: usize,
    /// In a match: how eager this player is, see `Search::eager`.
    pub eager: f32,
    /// What to add to the actions of the root, as searches misjudge them.
    pub amend: Option<&'static Amend>,
    /// A class of actions, see `after::class`, that is taken to be so many
    /// points better than it looks: to try it out. For a tile the actions that
    /// cost books look as much worse, see `after::wanted`.
    pub wish: Option<after::Wish>,
    /// In a match: ask at every main action whether to save up for the Palace,
    /// with so many games played out per plan (0: never), see `goal.rs`.
    pub aims: usize,
    /// How much of what `amend` says about positions is added to what the
    /// network says about them, see `stand.rs`.
    pub stand: f32,
    /// For long searches: bring back an action that was dropped early but looks
    /// best again, see `Search::recall`.
    pub recall: bool,
}

pub struct Edge {
    pub act: u16,
    pub child: u32,
    pub logit: f32,
    /// exp(logit), 1 for the best action; see `weigh`.
    weight: f32,
    /// Finished simulations through this edge, and the sum of what they were
    /// worth to the player who moves.
    pub visits: u32,
    pub worth: f32,
}

const NOCHILD: u32 = u32::MAX;
/// `Node::last` where nothing is known about it.
const NONE: [u16; 2] = [u16::MAX; 2];

impl Edge {
    fn new(act: u16) -> Edge {
        Edge { act, child: NOCHILD, logit: 0.0, weight: 0.0, visits: 0, worth: 0.0 }
    }
}

pub struct Node {
    pub edges: Vec<Edge>,
    pub visits: u32,
    /// Below the root the actions are tried from the best prior down. The
    /// first `tried` edges have been, and the next one is the best of the rest.
    tried: u16,
    pub who: u8,
    n: u8,
    over: bool,
    /// The network has answered about this position.
    pub ready: bool,
    /// A simulation waits for that, or has.
    asked: bool,
    /// What `value` is worth to the player who moves.
    pub own: f32,
    /// Highest logit, and the sum of all weights (0: not worked out yet).
    top: f32,
    weights: f32,
    pub sum: Outcome,
    /// Network (or exact) outcome of this position.
    pub value: Outcome,
    /// What the players' tastes and the lessons about positions add to their
    /// utility here.
    extra: [f32; MAXP],
    /// The last two actions before this position.
    last: [u16; 2],
    /// `State::mark`, 0 if nobody has asked for it.
    mark: u64,
    /// For reading the network's answer: seats in slot order, and the points
    /// of each to which it adds.
    seat: [u8; MAXP],
    base: [f32; MAXP],
    /// Apart from the rest, which is needed far more often.
    pub st: ManuallyDrop<Box<State>>,
}

// Nodes come and go by the million. Their memory is handed on within a thread,
// which costs less than the system's allocator and stays in the cache. Lists of
// edges are kept by size: most nodes have few, and handing on any list to any
// node would soon leave all of them with room for the longest.
struct Spare {
    states: Vec<Box<State>>,
    /// With room for 8, 16, 32, 64 and 128.
    edges: [Vec<Vec<Edge>>; 5],
}

thread_local! {
    static SPARE: RefCell<Spare> = const { RefCell::new(Spare { states: Vec::new(), edges: [const { Vec::new() }; 5] }) };
}

/// A copy of `st`.
fn copy(st: &State) -> Box<State> {
    match SPARE.with(|s| s.borrow_mut().states.pop()) {
        Some(mut b) => {
            (*b).clone_from(st);
            b
        }
        None => Box::new(st.clone()),
    }
}

/// An empty list with room for `len` edges.
fn list(len: usize) -> Vec<Edge> {
    let size = len.next_power_of_two().max(8);
    let k = size.trailing_zeros() as usize - 3;
    if k >= 5 {
        return Vec::with_capacity(len);
    }
    SPARE.with(|s| s.borrow_mut().edges[k].pop()).unwrap_or_else(|| Vec::with_capacity(size))
}

impl Drop for Node {
    fn drop(&mut self) {
        let st = unsafe { ManuallyDrop::take(&mut self.st) };
        let mut edges = std::mem::take(&mut self.edges);
        edges.clear();
        // the thread may be on its way out
        let _ = SPARE.try_with(|s| {
            let mut s = s.borrow_mut();
            if s.states.len() < 30_000 {
                s.states.push(st);
            }
            let room = edges.capacity();
            if room.is_power_of_two() && (8..=128).contains(&room) {
                let pool = &mut s.edges[room.trailing_zeros() as usize - 3];
                if pool.len() * room < 1 << 20 {
                    pool.push(edges);
                }
            }
        });
    }
}

impl Node {
    /// `legal` is room to work in.
    fn new(st: Box<State>, tidy: bool, last: [u16; 2], legal: &mut Vec<u16>) -> Node {
        let over = st.over();
        let mut nd = Node {
            edges: Vec::new(),
            visits: 0,
            tried: 0,
            who: 0,
            n: st.n() as u8,
            over,
            ready: false,
            asked: false,
            own: 0.0,
            top: 0.0,
            weights: 0.0,
            sum: [0.0; NV],
            value: [0.0; NV],
            extra: [0.0; MAXP],
            last,
            mark: 0,
            seat: [0; MAXP],
            base: [0.0; MAXP],
            st: ManuallyDrop::new(st),
        };
        if !over {
            let st = &nd.st;
            nd.who = st.to_move() as u8;
            nd.seat = slots(st).map(|q| q as u8);
            for q in 0..st.n() {
                nd.base[q] = st.p[q].vp as f32 + VP_LEFT[st.round as usize];
            }
            if tidy {
                st.sensible(legal);
            } else {
                st.legal(legal);
            }
            nd.edges = list(legal.len());
            nd.edges.extend(legal.iter().map(|&a| Edge::new(a)));
        }
        nd
    }

    /// Before the network has been asked: leave only these actions, whether
    /// they make sense or not.
    pub fn limit(&mut self, allowed: &[u16]) {
        self.edges.retain(|e| allowed.contains(&e.act));
        if self.edges.is_empty() {
            self.edges.extend(allowed.iter().map(|&a| Edge::new(a)));
        }
    }

    #[inline]
    pub fn mean(&self) -> Outcome {
        let k = 1.0 / self.visits.max(1) as f32;
        self.sum.map(|x| x * k)
    }

    /// Put the best of the edges from `k` on at `k`.
    #[inline]
    fn best_first(&mut self, k: usize) {
        let mut best = k;
        for i in k + 1..self.edges.len() {
            if self.edges[i].logit > self.edges[best].logit {
                best = i;
            }
        }
        if best > k {
            self.edges.swap(k, best);
        }
    }

    /// Work out the weights of the edges.
    fn weigh(&mut self) {
        if self.weights == 0.0 {
            for e in &mut self.edges {
                e.weight = exp(e.logit - self.top);
                self.weights += e.weight;
            }
        }
    }

    /// An offer of power as people like to take it: of five and more they turn down as many as we do.
    fn offer(&self) -> bool {
        let t = self.st.top();
        t.kind == T_LEECH && t.a < 5
    }

    /// Read the network's outputs; a player as eager as that adds `point` times
    /// the points of `zest` to the logits.
    fn read(&mut self, out: &[u16], eager: f32, point: f32) {
        self.top = f32::NEG_INFINITY;
        for e in &mut self.edges {
            e.logit = unhalf(out[policy_index(e.act as usize)]);
        }
        // what the actions bring, in the order they were written down
        for (e, x) in self.edges.iter_mut().zip(out.get(NOUT..).unwrap_or(&[])) {
            e.logit += unhalf(*x);
        }
        if eager != 0.0 {
            let offer = self.offer();
            self.edges.iter_mut().for_each(|e| e.logit += point * zest(eager, e.act, offer));
        }
        for e in &self.edges {
            self.top = self.top.max(e.logit);
        }
        self.best_first(0);
        let out = &out[NPOLICY..];
        // infinite or not a number: better to stop than to learn from it
        assert!(out[..15].iter().all(|x| x & 0x7C00 != 0x7C00), "the network gave no number");
        let n = self.n as usize;
        let mut w = [0f32; MAXP];
        for k in 0..n {
            w[k] = unhalf(out[k]);
        }
        let top = w[..n].iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
        let mut total = 0.0;
        for x in &mut w[..n] {
            *x = exp(*x - top);
            total += *x;
        }
        for k in 0..n {
            let q = self.seat[k] as usize;
            self.value[q] = w[k] / total;
            self.value[5 + q] = 1.0 / (1.0 + exp(-unhalf(out[5 + k])));
            self.value[10 + q] = self.base[q] + VP_SCALE * unhalf(out[10 + k]);
        }
    }
}

/// Power and book actions: only one player can have each of them in a round.
#[inline]
pub fn shared(act: u16) -> bool {
    (A_POWER..A_BOOK).contains(&(act as usize)) || BOOKS.has(act as usize)
}

/// Points an eager player imagines for an action: for what only one can have in
/// a round, and for power that a neighbour's building offers. Strong people like
/// the first .8 points more than a search does and the second 1.8
/// (examples/human.rs, 57 tables of 4).
#[inline]
fn zest(eager: f32, act: u16, offer: bool) -> f32 {
    match act as usize {
        _ if shared(act) => eager,
        A_YES if offer => (2.0 * eager).min(2.5),
        _ => 0.0,
    }
}

/// e^x to about seven digits, without the call and the special cases of the
/// library's (the polynomial is that of Cephes).
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(2.121_944_4e-4, n.mul_add(-0.693_359_375, x));
    let p = 1.987_569_1e-4f32
        .mul_add(r, 1.398_199_9e-3)
        .mul_add(r, 8.333_452e-3)
        .mul_add(r, 4.166_579_6e-2)
        .mul_add(r, 1.666_666_5e-1)
        .mul_add(r, 0.5);
    let y = p.mul_add(r * r, r) + 1.0;
    f32::from_bits((y.to_bits() as i32 + ((n as i32) << 23)) as u32)
}

/// Ask for the memory at `p` ahead of its use.
#[inline(always)]
fn prefetch<T>(p: *const T, bytes: usize) {
    for at in (0..bytes).step_by(64) {
        // no more than a hint: any address will do
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) (p as *const u8).wrapping_add(at),
                options(readonly, nostack, preserves_flags));
        }
    }
}

/// What the network's output says about a position.
pub fn decode(st: &State, out: &[u16]) -> Outcome {
    let (n, seat, out) = (st.n(), slots(st), &out[NPOLICY..]);
    let top = (0..n).map(|k| unhalf(out[k])).fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = (0..n).map(|k| exp(unhalf(out[k]) - top)).sum();
    let mut v = [0.0; NV];
    for k in 0..n {
        let q = seat[k];
        v[q] = exp(unhalf(out[k]) - top) / total;
        v[5 + q] = 1.0 / (1.0 + exp(-unhalf(out[5 + k])));
        v[10 + q] = st.p[q].vp as f32 + VP_LEFT[st.round as usize] + VP_SCALE * unhalf(out[10 + k]);
    }
    v
}

/// Outcome of a finished game.
pub fn exact(st: &State) -> Outcome {
    let n = st.n();
    let vp: Vec<i16> = (0..n).map(|q| st.p[q].vp).collect();
    let mut v = [0.0; NV];
    for (q, (w, p, s)) in results(&vp).into_iter().enumerate() {
        v[q] = w;
        v[5 + q] = p;
        v[10 + q] = s;
    }
    v
}

pub struct Search {
    pub nodes: Vec<Node>,
    pub p: Params,
    /// Tastes of all seats (all zero: play for the result alone).
    tastes: Option<[Tilt; MAXP]>,
    /// How many points more than they bring each seat thinks those actions are
    /// worth that only one player can have in a round, the power and book
    /// actions. The network only knows players like itself, who all wait for
    /// the last good moment; people hurry.
    pub eager: [f32; MAXP],
    /// Nodes of the running simulation, with the edge taken from each.
    path: Vec<(u32, u32)>,
    gumbel: Vec<f32>,
    /// By how many points each action of the root is better than the search
    /// says, from `Params::amend` (empty: nothing is known).
    more: Vec<f32>,
    /// The same from `Params::wish`. It decides what is played, but it is no
    /// part of what the position is worth.
    hope: Vec<f32>,
    /// Root candidates still in the running (edge indices).
    alive: Vec<u16>,
    /// Visits each candidate should have reached in the running phase.
    quota: u32,
    /// When `recall` looks again, counted in simulations of this search.
    recheck: usize,
    base: Vec<u32>,
    done: usize,
    phases: usize,
    probs: Vec<f32>,
    legal: Vec<u16>,
    /// Positions of `wave` the network has been asked about, the oldest first,
    /// how many simulations wait for them, and through which edges of the root.
    flying: VecDeque<Flight>,
    waiting: usize,
    aloft: Vec<u16>,
    /// Looking ahead: the best reply when the same two actions came before the
    /// same question last time (a hash table; empty: `wave` does not).
    replies: Vec<(u32, u16)>,
    /// By their marks: 1 + the number of every position but the root (a hash table), see `twin`.
    places: Vec<u32>,
    /// How many questions to the network that has spared.
    pub spared: usize,
}

/// A position the network has been asked about in `wave`.
struct Flight {
    leaf: usize,
    /// Edge of the root the simulation that waits for it went through, and its
    /// path; no path if this is only a look ahead.
    root: u16,
    path: Vec<(u32, u32)>,
    /// What it has added to the `worth` of the edges on the path meanwhile.
    lent: Vec<f32>,
}

/// Where a simulation ended.
enum End {
    /// At a new position the network has to be asked about.
    New(usize),
    /// At a position the network has been asked about to look ahead.
    Asked(usize),
    /// At one whose value was known already; it is counted.
    Known,
    /// At a position another simulation waits for.
    Busy,
}

/// What the search wants next.
pub enum Next {
    /// Evaluate this node with the network, then call `supply`.
    Eval(usize),
    /// The budget is spent.
    Done,
}

impl Search {
    pub fn new(st: State, p: Params) -> Search {
        let mut legal = Vec::new();
        Search {
            nodes: vec![Node::new(Box::new(st), p.tidy, NONE, &mut legal)],
            p,
            tastes: None,
            eager: [0.0; MAXP],
            path: Vec::new(),
            gumbel: Vec::new(),
            more: Vec::new(),
            hope: Vec::new(),
            alive: Vec::new(),
            quota: 0,
            recheck: 0,
            base: Vec::new(),
            done: 0,
            phases: 0,
            probs: Vec::new(),
            legal,
            flying: VecDeque::new(),
            waiting: 0,
            aloft: Vec::new(),
            replies: Vec::new(),
            places: Vec::new(),
            spared: 0,
        }
    }

    pub fn root(&self) -> &Node {
        &self.nodes[0]
    }

    /// Start a new search from the current root.
    pub fn begin(&mut self, p: Params) {
        self.p = p;
        self.done = 0;
        self.recheck = 0;
        self.alive.clear();
        self.gumbel.clear();
        self.more.clear();
        self.hope.clear();
        self.aloft.clear();
    }

    /// Improved policy of a node: softmax(logits + sigma(completed Q)).
    /// Leaves it in `self.probs`.
    fn improved(&mut self, node: usize) {
        let nd = &mut self.nodes[node];
        nd.weigh();
        let (mix, most) = self.p.mix(nd, nd.edges.iter());
        self.probs.clear();
        let eager = self.eager[nd.who as usize];
        let offer = eager != 0.0 && nd.offer();
        let gain = |e: &Edge| match e.visits {
            0 => 0.0,
            _ if eager != 0.0 => self.p.gain(e, mix, most) + self.p.zeal(zest(eager, e.act, offer), most as f32),
            _ => self.p.gain(e, mix, most),
        };
        self.probs.extend(nd.edges.iter().map(|e| e.logit + gain(e)));
        let part = self.p.zeal(1.0, self.p.c_visit + most as f32);
        if node == 0 && !self.more.is_empty() {
            // An action nobody looked at counts as the mean of the others. Its own
            // lesson is in its prior already, and taken again in every search it
            // would grow without end.
            let seen = || nd.edges.iter().zip(&self.more).filter(|x| x.0.visits > 0);
            let sum: f32 = seen().map(|x| x.0.weight).sum();
            let mean = seen().map(|(e, points)| e.weight * points).sum::<f32>() / sum.max(1e-9);
            for ((x, e), points) in self.probs.iter_mut().zip(&nd.edges).zip(&self.more) {
                *x += part * if e.visits > 0 { *points } else { mean };
            }
        }
        let best = self.probs.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
        let mut sum = 0.0;
        for x in &mut self.probs {
            *x = exp(*x - best);
            sum += *x;
        }
        for x in &mut self.probs {
            *x /= sum;
        }
    }

    /// Policy target of the root over its edges.
    pub fn target(&mut self) -> &[f32] {
        self.improved(0);
        &self.probs
    }

    /// Would the search have done something else than `e` but for the wish?
    pub fn swayed(&mut self, e: usize) -> bool {
        self.improved(0);
        self.nodes[0].edges.iter().zip(&self.probs).any(|(x, &p)| x.visits > 0 && p > self.probs[e])
    }

    /// Outcome of the root under the improved policy: like the mean of all
    /// simulations, but without the cost of the actions tried only once.
    pub fn value(&mut self) -> Outcome {
        self.improved(0);
        let (mut v, mut sum) = ([0.0; NV], 0.0);
        for (e, &p) in self.nodes[0].edges.iter().zip(&self.probs) {
            if e.visits > 0 {
                let m = self.nodes[e.child as usize].mean();
                for k in 0..NV {
                    v[k] += p * m[k];
                }
                sum += p;
            }
        }
        if sum < 0.05 {
            return self.nodes[0].mean();
        }
        v.map(|x| x / sum)
    }

    /// Positions below the root that at least `least` simulations went through,
    /// but for the one `taken` leads to, which the game itself will show; not
    /// more than `most` of them, drawn at random. Those with `taught` simulations
    /// or more (0: none) come with what the search would do there, and as many
    /// as two in three are of these. A player with a taste has nothing to teach.
    pub fn looks(&mut self, taken: usize, least: u32, most: usize, taught: u32, rng: &mut Rng) -> Vec<Look> {
        let mut found: Vec<(u32, Vec<u16>)> = vec![];
        let mut open: Vec<(u32, Vec<u16>)> = vec![(0, vec![])];
        // round 6 of a game for two was searched with a guessed area tile (`hide`), the network would be shown the real one
        let guessed = |st: &State| st.n() == 2 && st.round == 6 && self.nodes[0].st.round < 6;
        while let Some((at, path)) = open.pop() {
            for (e, x) in self.nodes[at as usize].edges.iter().enumerate() {
                let Some(kid) = self.nodes.get(x.child as usize).filter(|k| k.visits >= least && k.ready && !k.over && !guessed(&k.st)) else { continue };
                debug_assert!(kid.visits > 0);
                let mut path = path.clone();
                path.push(x.act);
                if at > 0 || e != taken {
                    found.push((x.child, path.clone()));
                }
                open.push((x.child, path));
            }
        }
        let teaches = |x: &(u32, Vec<u16>)| {
            let (kid, q) = (&self.nodes[x.0 as usize], self.nodes[x.0 as usize].who as usize);
            taught > 0 && kid.visits >= taught && kid.edges.len() > 1 && self.eager[q] == 0.0 && self.tastes.is_none_or(|t| t[q] == Tilt::default())
        };
        for i in 0..most.min(found.len()) {
            // the first ones are drawn from those that teach, as long as there are any
            let good: Vec<usize> = if taught > 0 && i < (2 * most).div_ceil(3) { (i..found.len()).filter(|&k| teaches(&found[k])).collect() } else { vec![] };
            let k = if good.is_empty() { i + rng.below(found.len() - i) } else { good[rng.below(good.len())] };
            found.swap(i, k);
        }
        found.truncate(most);
        let good: Vec<bool> = found.iter().map(teaches).collect();
        let mut out = Vec::with_capacity(found.len());
        for ((at, path), good) in found.into_iter().zip(good) {
            let at = at as usize;
            let mut policy = vec![];
            if good {
                self.improved(at);
                policy.extend(self.nodes[at].edges.iter().zip(&self.probs).filter(|x| *x.1 > 4e-3).map(|(e, &p)| (e.act, p)));
            }
            out.push(Look { path, value: self.nodes[at].mean(), policy });
        }
        out
    }

    /// Next action below the root: the one whose share of the visits lags
    /// most behind the improved policy. That is one of those tried already or
    /// the best of the others, so the rest need no look.
    fn select_inner(&mut self, node: usize) -> usize {
        let nd = &mut self.nodes[node];
        let k = nd.tried as usize;
        if k == 0 {
            return 0;
        }
        nd.weigh();
        let (tried, rest) = nd.edges.split_at(k);
        let (mix, most) = self.p.mix(nd, tried.iter());
        let eager = self.eager[nd.who as usize];
        let offer = eager != 0.0 && nd.offer();
        self.probs.clear();
        // relative to the best prior, whose logit counts as 0 here
        let mut best = 0f32;
        let mut left = nd.weights;
        for e in tried {
            let mut x = e.logit - nd.top + self.p.gain(e, mix, most);
            if eager != 0.0 {
                x += self.p.zeal(zest(eager, e.act, offer), most as f32);
            }
            best = best.max(x);
            left -= e.weight;
            self.probs.push(x);
        }
        let shrink = exp(-best);
        let mut sum = left.max(0.0) * shrink;
        for x in &mut self.probs {
            *x = exp(*x - best);
            sum += *x;
        }
        let share = 1.0 / nd.visits as f32;
        let mut pick = (k, rest.first().map_or(f32::NEG_INFINITY, |e| e.weight * shrink / sum));
        for (i, (e, x)) in tried.iter().zip(&self.probs).enumerate() {
            let x = x / sum - e.visits as f32 * share;
            if x > pick.1 {
                pick = (i, x);
            }
        }
        pick.0
    }

    /// How good the root actions look, for comparing the candidates.
    fn root_scores(&mut self) {
        self.nodes[0].weigh();
        let nd = &self.nodes[0];
        let (mix, most) = self.p.mix(nd, nd.edges.iter());
        let eager = self.eager[nd.who as usize];
        let offer = eager != 0.0 && nd.offer();
        let gain = |e: &Edge| match e.visits {
            0 => 0.0,
            _ if eager != 0.0 => self.p.gain(e, mix, most) + self.p.zeal(zest(eager, e.act, offer), most as f32),
            _ => self.p.gain(e, mix, most),
        };
        self.probs.clear();
        self.probs.extend(nd.edges.iter().zip(&self.gumbel).map(|(e, g)| g + e.logit + gain(e)));
        let part = self.p.zeal(1.0, self.p.c_visit + most as f32);
        self.probs.iter_mut().zip(&self.more).for_each(|(x, points)| *x += part * points);
        self.probs.iter_mut().zip(&self.hope).for_each(|(x, points)| *x += part * points);
    }

    fn start_root(&mut self, rng: &mut Rng) {
        let k = self.nodes[0].edges.len();
        let noise = self.p.noise;
        self.gumbel = (0..k).map(|_| if noise > 0.0 { noise * rng.gumbel() } else { 0.0 }).collect();
        self.more.clear();
        self.hope.clear();
        if let Some(a) = self.p.amend {
            let nd = &self.nodes[0];
            a.of(&nd.st, &nd.value, nd.edges.iter().map(|e| e.act), &mut self.more);
        }
        if let Some(w) = &self.p.wish {
            let nd = &self.nodes[0];
            let to = if w.known { &mut self.more } else { &mut self.hope };
            to.resize(k, 0.0);
            to.iter_mut().zip(&nd.edges).for_each(|(x, e)| *x += w.points * after::wanted(&nd.st, e.act, w));
        }
        let mut order: Vec<u16> = (0..k as u16).collect();
        let part = self.p.zeal(1.0, self.p.c_visit);
        let key = |e: &u16| self.gumbel[*e as usize] + self.nodes[0].edges[*e as usize].logit + part * (self.amended(*e as usize) + self.hoped(*e as usize));
        order.sort_by(|a, b| key(b).total_cmp(&key(a)));
        let most = self.p.top.min(self.p.sims).max(1);
        let mut late = order.split_off(most.min(order.len()));
        if most >= 32 {
            // where so many are compared, no tile that can be paid is left out
            late.retain(|&e| INNOVS.has(self.nodes[0].edges[e as usize].act as usize));
            order.extend(late);
        }
        self.phases = (usize::BITS - (order.len() - 1).leading_zeros()).max(1) as usize;
        self.alive = order;
        self.base = self.nodes[0].edges.iter().map(|e| e.visits).collect();
        self.quota = 0;
        self.next_quota();
    }

    fn next_quota(&mut self) {
        let each = self.p.sims / (self.phases * self.alive.len()).max(1);
        self.quota += each.max(1) as u32;
    }

    /// What was found out about an action before it was dropped stays as it is,
    /// while the last two are looked into more deeply and mostly lose by it. So
    /// it may look best again without anybody knowing whether it is. Now and
    /// then the best of all joins the last two, until it has been looked into
    /// as well as they have; the next phase drops the worst of the three.
    fn recall(&mut self) {
        if !self.p.recall || self.alive.len() != 2 || self.done < self.recheck {
            return;
        }
        self.recheck = self.done + (self.p.sims / 64).max(64);
        self.root_scores();
        let (nd, probs) = (&self.nodes[0], &self.probs);
        let tried = (0..nd.edges.len()).filter(|&e| nd.edges[e].visits > 0);
        if let Some(e) = tried.max_by(|&a, &b| probs[a].total_cmp(&probs[b])) {
            if !self.alive.contains(&(e as u16)) {
                self.alive.push(e as u16);
            }
        }
    }

    /// Next root action by sequential halving.
    fn select_root(&mut self) -> usize {
        loop {
            let pick = self
                .alive
                .iter()
                .copied()
                .map(|e| (self.root_visits(e), e))
                .min_by_key(|x| x.0)
                .unwrap();
            if pick.0 < self.quota {
                return pick.1 as usize;
            }
            if self.alive.len() > 2 {
                self.root_scores();
                let probs = &self.probs;
                self.alive.sort_by(|x, y| probs[*y as usize].total_cmp(&probs[*x as usize]));
                self.alive.truncate((self.alive.len() + 1) / 2);
            }
            self.next_quota();
        }
    }

    /// Does a lesson speak clearly against what the network is sure of?
    fn warned(&mut self) -> bool {
        let Some(a) = self.p.amend else { return false };
        let nd = &self.nodes[0];
        a.of(&nd.st, &nd.value, nd.edges.iter().map(|e| e.act), &mut self.more);
        let first = (0..nd.edges.len()).max_by(|&x, &y| nd.edges[x].logit.total_cmp(&nd.edges[y].logit));
        let line = first.and_then(|e| self.more.get(e)).map(|x| x + 3.0);
        let far = line.is_some_and(|l| self.more.iter().any(|&x| x > l));
        self.more.clear();
        far
    }

    /// Was there a search, or was the network sure enough?
    pub fn searched(&self) -> bool {
        self.done > 0
    }

    /// Prior of the best root action.
    pub fn best_prior(&mut self) -> f32 {
        self.nodes[0].weigh();
        1.0 / self.nodes[0].weights
    }

    /// Run simulations until one needs the network. A decision that needs no
    /// search is `Done` at once, with nothing simulated (see `Params::sure`).
    pub fn next(&mut self, rng: &mut Rng) -> Next {
        if !self.nodes[0].ready {
            self.path.clear();
            self.path.push((0, 0));
            return Next::Eval(0);
        }
        if self.done == 0 && self.alive.is_empty() && self.p.sure < 1.0 && self.best_prior() >= self.p.sure && !self.warned() {
            return Next::Done;
        }
        if self.alive.is_empty() {
            self.start_root(rng);
        }
        while self.done < self.p.sims {
            self.recall();
            self.done += 1;
            let e = self.select_root();
            if let End::New(node) = self.descend(e, false) {
                return Next::Eval(node);
            }
        }
        Next::Done
    }

    /// One simulation through root edge `e`. With `ahead` nothing is counted: it
    /// is one of those that may follow, see `look`.
    fn descend(&mut self, mut e: usize, ahead: bool) -> End {
        self.path.clear();
        let mut node = 0usize;
        loop {
            self.path.push((node as u32, e as u32));
            let nd = &mut self.nodes[node];
            let c = nd.edges[e].child;
            // the root has no such order
            let first = node > 0 && nd.ready && e >= nd.tried as usize;
            if first {
                debug_assert_eq!(e, nd.tried as usize);
                nd.tried += 1;
                nd.best_first(e + 1);
            }
            if c == NOCHILD {
                let nd = &self.nodes[node];
                let act = nd.edges[e].act;
                let last = [act, nd.last[0]];
                let mut new = copy(&nd.st);
                new.apply(act as usize);
                let id = self.nodes.len();
                self.nodes.push(Node::new(new, self.p.tidy, last, &mut self.legal));
                self.nodes[node].edges[e].child = id as u32;
                self.path.push((id as u32, 0));
                if self.nodes[id].over {
                    self.nodes[id].value = exact(&self.nodes[id].st);
                } else if !self.twin(id) {
                    return End::New(id);
                }
                self.know(id);
                if !ahead {
                    self.backup(id);
                }
                return End::Known;
            }
            node = c as usize;
            let nd = &self.nodes[node];
            if nd.over || nd.ready && nd.visits == 0 {
                self.path.push((c, 0));
                if !ahead {
                    self.backup(node);
                }
                return End::Known;
            }
            if nd.ready {
                e = self.select_inner(node);
                continue;
            }
            // The network has been asked about this one. What follows can be
            // guessed: the reply that was best after the same actions before.
            match self.reply(node).filter(|_| ahead) {
                Some(guess) => e = guess,
                None => {
                    self.path.push((c, 0));
                    return if nd.asked { End::Busy } else { End::Asked(node) };
                }
            }
        }
    }

    /// Has the network answered about the same position before, reached in another
    /// order? Then the new node takes that over. In training games this spares 6 %
    /// of all questions.
    fn twin(&mut self, id: usize) -> bool {
        if self.p.sims < 2 {
            return false;
        }
        let mark = self.nodes[id].st.mark() | 1;
        self.nodes[id].mark = mark;
        if self.places.len() < 2 * self.nodes.len() {
            self.sort_places();
        }
        let mask = self.places.len() - 1;
        let mut at = mark as usize >> 1 & mask;
        while self.places[at] != 0 {
            let k = self.places[at] as usize - 1;
            if self.nodes[k].mark == mark && k != id {
                let (old, new) = self.nodes.split_at_mut(id);
                let (old, new) = (&old[k], &mut new[0]);
                // the root may have been left with some of its actions only
                if !old.ready || old.edges.len() != new.edges.len() {
                    return false;
                }
                for (a, b) in new.edges.iter_mut().zip(&old.edges) {
                    (a.act, a.logit) = (b.act, b.logit);
                }
                (new.value, new.top) = (old.value, old.top);
                self.spared += 1;
                return true;
            }
            at = (at + 1) & mask;
        }
        self.places[at] = id as u32 + 1;
        false
    }

    /// Fill `places` again, with room for as many positions as there are now and some more.
    fn sort_places(&mut self) {
        let size = (4 * self.nodes.len()).next_power_of_two().max(64);
        self.places.clear();
        self.places.resize(size, 0);
        for (k, nd) in self.nodes.iter().enumerate().skip(1).filter(|(_, nd)| nd.mark != 0) {
            let mut at = nd.mark as usize >> 1 & (size - 1);
            while self.places[at] != 0 {
                at = (at + 1) & (size - 1);
            }
            self.places[at] = k as u32 + 1;
        }
    }

    /// Where the best reply in a position like `node` is found, and is kept.
    fn place(&self, node: usize) -> (usize, u32) {
        let nd = &self.nodes[node];
        let key = (nd.who as u64) << 40 | (nd.st.top().kind as u64) << 32 | (nd.last[0] as u64) << 16 | nd.last[1] as u64;
        let h = (key + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 48) as usize & (self.replies.len() - 1), h as u32)
    }

    /// The edge of `node` that is likely the best, before the network says so.
    fn reply(&self, node: usize) -> Option<usize> {
        if self.replies.is_empty() {
            return None;
        }
        let (at, tag) = self.place(node);
        let (t, act) = self.replies[at];
        if t != tag {
            return None;
        }
        self.nodes[node].edges.iter().position(|e| e.act == act)
    }

    /// Like `next`, but starts many simulations at once and returns up to `most`
    /// leaves to evaluate (answer with `land`, in the same order). At most `each`
    /// simulations through the same root candidate wait at any time. More waves
    /// can follow before the first has landed. An empty list means that some
    /// have to land first or, with none in flight, that the budget is spent.
    ///
    /// The candidates have separate subtrees and sequential halving only
    /// compares them between phases, so with `each` = 1 the result is the same
    /// as one by one. With more, a simulation counts as a visit that found what
    /// was expected until its answer is back, so the next one looks elsewhere;
    /// those chosen that way are worth less, the more of them there are. One
    /// that ends at a position another waits for has to be made up for later;
    /// for the rest of the wave it counts as a visit too.
    pub fn wave(&mut self, most: usize, each: usize, rng: &mut Rng) -> Vec<usize> {
        if !self.nodes[0].ready {
            if !self.flying.is_empty() {
                return Vec::new();
            }
            self.flying.push_back(Flight { root: u16::MAX, leaf: 0, path: vec![(0, 0)], lent: Vec::new() });
            self.waiting += 1;
            return vec![0];
        }
        if self.alive.is_empty() {
            self.start_root(rng);
        }
        self.recall();
        self.aloft.resize(self.nodes[0].edges.len(), 0);
        let mut leaves = Vec::with_capacity(most);
        let mut early: Vec<Flight> = Vec::new();
        let ahead = !self.replies.is_empty();
        let enough = if ahead { self.alive.len() } else { most };
        while self.done < self.p.sims && leaves.len() < most && early.len() < enough {
            let e = if self.waiting == 0 {
                self.select_root()
            } else {
                // the next phase can only begin once all are back
                let Some(&e) = self.alive.iter().min_by_key(|&&e| self.root_visits(e)) else { break };
                if self.root_visits(e) >= self.quota || self.aloft[e as usize] as usize >= each {
                    break;
                }
                e as usize
            };
            match self.descend(e, false) {
                End::Known => self.done += 1,
                End::Busy => early.push(self.lend(e, 0, true)),
                End::New(leaf) => {
                    let f = self.lend(e, leaf, each > 1);
                    self.nodes[leaf].asked = true;
                    self.flying.push_back(f);
                    self.waiting += 1;
                    self.aloft[e] += 1;
                    leaves.push(leaf);
                    self.done += 1;
                }
                End::Asked(leaf) => {
                    let f = self.lend(e, leaf, each > 1);
                    self.nodes[leaf].asked = true;
                    *self.flying.iter_mut().find(|f| f.leaf == leaf).expect("asked about") = f;
                    self.waiting += 1;
                    self.aloft[e] += 1;
                    self.done += 1;
                }
            }
        }
        while let Some(f) = early.pop() {
            self.repay(&f);
        }
        if ahead && self.done < self.p.sims {
            self.look(most, &mut leaves);
        }
        leaves
    }

    /// From now on `wave` fills up with positions the search is likely to want
    /// next. They change nothing in what is found, but once it gets there it
    /// need not wait. So a single search can keep the network busy with few
    /// simulations at once.
    pub fn look_ahead(&mut self) {
        if self.replies.is_empty() {
            self.replies = vec![(0, 0); 1 << 14];
        }
    }

    /// Go on as if whatever the network has been asked about were as good as
    /// expected, and add the positions the search gets to that way to `leaves`.
    /// Then forget all of it but the positions.
    fn look(&mut self, most: usize, leaves: &mut Vec<usize>) {
        // paths, and what the `worth` of their edges was before
        let mut done: Vec<(Vec<(u32, u32)>, Vec<f32>)> = Vec::new();
        while leaves.len() < most && done.len() < 3 * most {
            let Some(&e) = self.alive.iter().min_by_key(|&&e| self.root_visits(e)) else { break };
            let end = self.descend(e as usize, true);
            let path = self.path.clone();
            let last = path[path.len() - 1].0 as usize;
            let known = matches!(end, End::Known).then(|| self.gains(last));
            let mut before = Vec::with_capacity(path.len());
            for &(i, e) in &path[..path.len() - 1] {
                let nd = &mut self.nodes[i as usize];
                let ed = &mut nd.edges[e as usize];
                before.push(ed.worth);
                ed.worth += match (known, ed.visits) {
                    (Some(u), _) => u[nd.who as usize],
                    (_, 0) => nd.own,
                    (_, n) => ed.worth / n as f32,
                };
                ed.visits += 1;
                nd.visits += 1;
            }
            // the end counts as seen, so that the next one can go on from there
            self.nodes[last].visits += 1;
            done.push((path, before));
            if let End::New(leaf) = end {
                self.flying.push_back(Flight { root: u16::MAX, leaf, path: Vec::new(), lent: Vec::new() });
                leaves.push(leaf);
            }
        }
        while let Some((path, before)) = done.pop() {
            self.nodes[path[path.len() - 1].0 as usize].visits -= 1;
            for (&(i, e), worth) in path.iter().zip(before) {
                let nd = &mut self.nodes[i as usize];
                let ed = &mut nd.edges[e as usize];
                ed.worth = worth;
                ed.visits -= 1;
                nd.visits -= 1;
                // an action tried for the first time is untried again
                if i > 0 && nd.ready && ed.visits == 0 && nd.tried as usize == e as usize + 1 {
                    nd.tried -= 1;
                }
            }
        }
    }

    /// Count the running simulation as a visit for now. `fair`: with the value
    /// expected; with one at a time nobody looks at it, which spares the rounding.
    fn lend(&mut self, root: usize, leaf: usize, fair: bool) -> Flight {
        let path = self.path.clone();
        let mut lent = Vec::with_capacity(path.len());
        for &(i, e) in &path[..path.len() - 1] {
            let nd = &mut self.nodes[i as usize];
            let ed = &mut nd.edges[e as usize];
            let x = match (fair, ed.visits) {
                (false, _) => 0.0,
                (_, 0) => nd.own,
                (_, n) => ed.worth / n as f32,
            };
            ed.worth += x;
            ed.visits += 1;
            nd.visits += 1;
            lent.push(x);
        }
        Flight { root: root as u16, leaf, path, lent }
    }

    fn repay(&mut self, f: &Flight) {
        for (&(i, e), x) in f.path.iter().zip(&f.lent) {
            let nd = &mut self.nodes[i as usize];
            nd.visits -= 1;
            nd.edges[e as usize].visits -= 1;
            nd.edges[e as usize].worth -= x;
        }
    }

    /// The network's answers for the leaves of the oldest `wave` in flight.
    pub fn land<'a>(&mut self, outs: impl Iterator<Item = &'a [u16]>) {
        for out in outs {
            let f = self.flying.pop_front().expect("nothing in flight");
            if f.path.is_empty() {
                self.read(f.leaf, out);
                self.know(f.leaf);
                continue;
            }
            self.waiting -= 1;
            if let Some(n) = self.aloft.get_mut(f.root as usize) {
                *n -= 1;
            }
            self.repay(&f);
            self.path = f.path;
            self.supply(f.leaf, out);
        }
    }

    /// By how many points the best root action leads the others, as far as they
    /// have been tried.
    pub fn lead(&self) -> f32 {
        let (mut best, mut next) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, e) in self.nodes[0].edges.iter().enumerate().filter(|e| e.1.visits > 0) {
            let x = e.worth / e.visits as f32 + (self.amended(i) + self.hoped(i)) * PER_POINT;
            (best, next) = if x > best { (x, best) } else { (best, next.max(x)) };
        }
        (best - next) / PER_POINT
    }

    /// By how many points this action of the root is better than the search says.
    #[inline]
    pub fn amended(&self, e: usize) -> f32 {
        self.more.get(e).copied().unwrap_or(0.0)
    }

    /// And what a wish adds to it, see `Params::wish`.
    pub fn hoped(&self, e: usize) -> f32 {
        self.hope.get(e).copied().unwrap_or(0.0)
    }

    /// Root candidates still in the running.
    pub fn rivals(&self) -> usize {
        self.alive.len()
    }

    /// Simulations of the running search so far.
    pub fn done(&self) -> usize {
        self.done
    }

    /// Change the number of simulations of the running search; the phases to
    /// come share the new number.
    pub fn stretch(&mut self, sims: usize) {
        self.p.sims = sims;
    }

    /// Visits of a root candidate in this search, those in flight included.
    fn root_visits(&self, e: u16) -> u32 {
        self.nodes[0].edges[e as usize].visits - self.base[e as usize]
    }

    /// What the outcome of a node is worth to every seat.
    fn gains(&self, node: usize) -> [f32; MAXP] {
        let nd = &self.nodes[node];
        let mut u = self.p.util.of(&nd.value, nd.n as usize);
        for (a, b) in u.iter_mut().zip(&nd.extra) {
            *a += b;
        }
        u
    }

    /// Add the outcome of `leaf` to every node on the path.
    fn backup(&mut self, leaf: usize) {
        let v = self.nodes[leaf].value;
        let u = self.gains(leaf);
        for &(i, e) in &self.path {
            let nd = &mut self.nodes[i as usize];
            nd.visits += 1;
            for k in 0..NV {
                nd.sum[k] += v[k];
            }
            if i as usize != leaf {
                let ed = &mut nd.edges[e as usize];
                ed.visits += 1;
                ed.worth += u[nd.who as usize];
            }
        }
    }

    /// The outcome of a new node is known.
    fn know(&mut self, node: usize) {
        let nd = &mut self.nodes[node];
        nd.ready = true;
        let n = nd.n as usize;
        if let Some(t) = &self.tastes {
            for q in 0..n {
                nd.extra[q] = taste(&nd.st, q, &t[q]);
            }
        }
        if let Some(a) = self.p.amend.filter(|_| self.p.stand > 0.0) {
            let more = a.stand.of(&nd.st);
            for q in 0..n {
                nd.extra[q] += self.p.stand * PER_POINT * more[q];
            }
        }
        let q = nd.who as usize;
        nd.own = self.p.util.of(&nd.value, n)[q] + nd.extra[q];
        if !self.replies.is_empty() && nd.edges.len() > 1 {
            let act = nd.edges[0].act;
            let (at, tag) = self.place(node);
            self.replies[at] = (tag, act);
        }
    }

    /// The same, and it ends the running simulation.
    fn settle(&mut self, node: usize) {
        self.know(node);
        self.backup(node);
    }

    pub fn write_input(&self, node: usize, row: &mut [u16]) {
        let st = &self.nodes[node].st;
        if row.len() > NIN {
            thread_local!(static LEGAL: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) });
            LEGAL.with(|v| {
                let mut v = v.borrow_mut();
                st.legal(&mut v);
                if row.len() == NROW {
                    encode_all(st, &v, row);
                } else {
                    encode_full(st, &v, self.nodes[node].edges.iter().map(|e| e.act), row);
                }
            });
        } else {
            encode(st, row);
        }
    }

    fn read(&mut self, node: usize, out: &[u16]) {
        let nd = &mut self.nodes[node];
        let (eager, point) = (self.eager[nd.who as usize], self.p.zeal(1.0, self.p.c_visit));
        nd.read(out, eager, point);
    }

    /// Give the network's answer for the node `next` asked about.
    pub fn supply(&mut self, node: usize, out: &[u16]) {
        self.read(node, out);
        self.settle(node);
    }

    /// Lab: the network's answer about the root, before any search.
    pub fn land_root(&mut self, out: &[u16]) {
        self.path = vec![(0, 0)];
        self.supply(0, out);
    }

    /// Edge to play once the budget is spent.
    pub fn choose(&mut self) -> usize {
        if self.alive.is_empty() {
            // no search: highest logit plus noise
            return (0..self.nodes[0].edges.len())
                .max_by(|&a, &b| self.nodes[0].edges[a].logit.total_cmp(&self.nodes[0].edges[b].logit))
                .unwrap();
        }
        // the candidates left differ by one visit at most, so all of them count
        self.root_scores();
        self.alive.iter().map(|&e| e as usize).max_by(|&a, &b| self.probs[a].total_cmp(&self.probs[b])).unwrap()
    }

    /// Make the child behind edge `e` the new root and keep its subtree.
    pub fn advance(&mut self, e: usize) {
        self.alive.clear();
        self.more.clear();
        self.hope.clear();
        let c = self.nodes[0].edges[e].child;
        if c == NOCHILD {
            let mut new = copy(&self.nodes[0].st);
            new.apply(self.nodes[0].edges[e].act as usize);
            self.nodes.clear();
            self.places.clear();
            self.nodes.push(Node::new(new, self.p.tidy, NONE, &mut self.legal));
            return;
        }
        // A node always comes after its parent, so one pass finds all of the
        // subtree and moves it to the front.
        let map = &mut self.base;
        map.clear();
        map.resize(self.nodes.len(), NOCHILD);
        map[c as usize] = 0;
        let mut kept = 0;
        for i in c as usize..self.nodes.len() {
            if map[i] == NOCHILD {
                continue;
            }
            map[i] = kept as u32;
            for ed in &self.nodes[i].edges {
                if ed.child != NOCHILD {
                    map[ed.child as usize] = 0;
                }
            }
            self.nodes.swap(kept, i);
            kept += 1;
        }
        self.nodes.truncate(kept);
        for nd in &mut self.nodes {
            for ed in nd.edges.iter_mut().filter(|ed| ed.child != NOCHILD) {
                ed.child = map[ed.child as usize];
            }
        }
        if self.nodes.capacity() > 64 + 4 * kept {
            self.nodes.shrink_to(32 + 2 * kept);
        }
        if self.places.len() > 256 + 16 * kept {
            self.places = Vec::new();
        }
        self.places.clear(); // `twin` fills it again
        if self.nodes[0].ready && self.nodes[0].visits == 0 {
            // nobody has been here, but `wave` looked ahead
            self.path = vec![(0, 0)];
            self.backup(0);
        }
    }

    /// Fetch what `supply` and the next simulation will read first, in three
    /// steps, as each needs the pointers of the one before. A thread plays
    /// thousands of games in turn, so none of it is in the cache otherwise.
    pub fn prefetch(&self, node: usize, step: usize) {
        match step {
            0 => prefetch(self, std::mem::size_of::<Search>()),
            1 => {
                for i in [0, node] {
                    prefetch(self.nodes.as_ptr().wrapping_add(i), std::mem::size_of::<Node>());
                }
            }
            _ => {
                for i in [0, node] {
                    let e = &self.nodes[i].edges;
                    prefetch(e.as_ptr(), std::mem::size_of::<Edge>() * e.len().min(40));
                }
            }
        }
    }

    /// Start over from a new position, with the tastes of the seats.
    pub fn reset(&mut self, st: State, tastes: [Tilt; MAXP], eager: [f32; MAXP]) {
        self.tastes = tastes.iter().flatten().any(|&x| x != 0.0).then_some(tastes);
        self.eager = eager;
        self.alive.clear();
        self.more.clear();
        self.hope.clear();
        self.nodes.clear();
        self.places.clear();
        self.nodes.push(Node::new(copy(&st), self.p.tidy, NONE, &mut self.legal));
    }
}

/// In the 2-player game the searcher must not know the face-down area tile.
pub fn hide(st: &mut State, rng: &mut Rng) {
    if st.n() == 2 && st.round < 6 {
        st.area_tile = 12 + rng.below(4) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{half, NPOLICY};

    /// A stand-in for the network: flat policy, and predicted points that
    /// follow the points on the board.
    fn answer(st: &State, out: &mut [u16]) {
        out.fill(0);
        let slot = slots(st);
        for k in 0..st.n() {
            let vp = st.p[slot[k]].vp as f32;
            out[NPOLICY + k] = half(vp / 20.0);
            out[NPOLICY + 5 + k] = half(vp / 40.0);
            // cancel the per-round offset, so the points on the board count
            out[NPOLICY + 10 + k] = half(-VP_LEFT[st.round as usize] / VP_SCALE);
        }
    }

    fn run(s: &mut Search, rng: &mut Rng) -> usize {
        let mut out = vec![0u16; NOUT];
        let mut evals = 0;
        while let Next::Eval(i) = s.next(rng) {
            answer(&s.nodes[i].st, &mut out);
            s.supply(i, &out);
            evals += 1;
        }
        evals
    }

    /// A position with a real choice after at least `steps` random actions, or
    /// the last such position of the game.
    fn midgame(seed: u64, steps: usize) -> State {
        let mut rng = Rng::new(seed);
        let mut st = State::new(Config { players: 4, draft: 3, map: 0, exp: 0 }, &mut rng);
        let mut legal = Vec::new();
        let mut last = st.clone();
        for i in 0.. {
            if st.over() {
                break;
            }
            st.legal(&mut legal);
            if legal.len() >= 12 {
                last = st.clone();
                if i >= steps {
                    break;
                }
            }
            st.apply(legal[rng.below(legal.len())] as usize);
        }
        last
    }

    #[test]
    fn quick_exp_is_close() {
        for i in -8600..500 {
            let x = i as f32 * 0.01;
            assert!((exp(x) / x.exp() - 1.0).abs() < 3e-7, "{x}: {} {}", exp(x), x.exp());
        }
        assert_eq!(exp(0.0), 1.0);
        assert!(exp(-1000.0) < 1e-37);
    }

    #[test]
    fn budget_is_spent_and_halved() {
        let mut rng = Rng::new(1);
        for (sims, top) in [(16, 6), (64, 16), (200, 32)] {
            let p = Params { sims, top, noise: 1.0, ..Params::default() };
            let mut s = Search::new(midgame(3, 60), p);
            s.begin(p);
            run(&mut s, &mut rng);
            let visits: Vec<u32> = s.root().edges.iter().map(|e| e.visits).collect();
            assert_eq!(visits.iter().sum::<u32>() as usize, sims);
            assert_eq!(s.root().visits as usize, sims + 1);
            let tried = visits.iter().filter(|&&v| v > 0).count();
            assert_eq!(tried, top.min(visits.len()), "{visits:?}");
            let e = s.choose();
            assert_eq!(visits[e], *visits.iter().max().unwrap());
            let t: f32 = s.target().iter().sum();
            assert!((t - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn subtree_survives_a_move() {
        let mut rng = Rng::new(2);
        let p = Params { sims: 64, top: 8, noise: 0.0, ..Params::default() };
        let mut s = Search::new(midgame(9, 80), p);
        s.begin(p);
        run(&mut s, &mut rng);
        let e = s.choose();
        let c = s.root().edges[e].child as usize;
        let (visits, sum) = (s.nodes[c].visits, s.nodes[c].sum);
        let mut st = s.root().st.clone();
        st.apply(s.root().edges[e].act as usize);
        s.advance(e);
        assert_eq!(s.root().visits, visits);
        assert_eq!(s.root().sum, sum);
        assert_eq!(s.root().st.to_move(), st.to_move());
        // every node is still reachable, and the search goes on from here
        let kids: usize = s.nodes.iter().map(|n| n.edges.iter().filter(|e| e.child != NOCHILD).count()).sum();
        assert_eq!(kids + 1, s.nodes.len());
        s.begin(p);
        run(&mut s, &mut rng);
        assert_eq!(s.root().visits as usize, visits as usize + 64);
    }

    /// A stand-in whose answer depends on every number the network is shown.
    fn answer_to(st: &State, out: &mut [u16]) {
        let mut x = vec![0u16; crate::acts::NFULL];
        let (mut legal, mut some) = (Vec::new(), Vec::new());
        st.legal(&mut legal);
        st.sensible(&mut some);
        encode_full(st, &legal, some.into_iter(), &mut x);
        let hash = x.iter().fold(1u64, |a, &w| (a ^ w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23));
        for (k, o) in out.iter_mut().enumerate() {
            let h = (hash ^ k as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 48;
            *o = half(h as f32 / 65536.0 - 0.5);
        }
    }

    #[test]
    fn a_position_met_twice_is_asked_about_once() {
        crate::acts::tell_all(5);
        let mut rng = Rng::new(9);
        let p = Params { sims: 300, top: 12, noise: 0.0, ..Params::default() };
        let (mut out, mut legal) = (vec![0u16; NOUT], Vec::new());
        let (mut asked, mut spared) = (0, 0);
        for seed in 0..16u64 {
            let cfg = Config { players: 2 + (seed % 4) as u8, draft: (seed % 5) as u8, map: (seed % 4 == 0) as u8, exp: (seed % 3) as u8 };
            let mut st = State::new(cfg, &mut Rng::new(seed));
            for _ in 0..60 + 10 * seed {
                if !st.over() {
                    st.sensible(&mut legal);
                    st.apply(legal[rng.below(legal.len())] as usize);
                }
            }
            if st.over() {
                continue;
            }
            let mut s = Search::new(st, p);
            for _ in 0..3 {
                s.begin(p);
                while let Next::Eval(i) = s.next(&mut rng) {
                    answer_to(&s.nodes[i].st, &mut out);
                    s.supply(i, &out);
                    asked += 1;
                }
                // whatever is known about a position is what the network would have said
                for i in (0..s.nodes.len()).filter(|&i| s.nodes[i].ready && !s.nodes[i].over) {
                    let nd = &s.nodes[i];
                    answer_to(&nd.st, &mut out);
                    let mut new = Node::new(copy(&nd.st), p.tidy, NONE, &mut legal);
                    new.read(&out, 0.0, 0.0);
                    assert_eq!((new.value, new.top), (nd.value, nd.top));
                    let sorted = |n: &Node| {
                        let mut v: Vec<(u16, u32)> = n.edges.iter().map(|e| (e.act, e.logit.to_bits())).collect();
                        v.sort();
                        v
                    };
                    assert_eq!(sorted(&new), sorted(nd));
                }
                let e = s.choose();
                s.advance(e);
                if s.root().over {
                    break;
                }
            }
            spared += s.spared;
        }
        assert!(spared > 20, "asked {asked} times, spared {spared}");
    }

    #[test]
    fn eager_rivals_take_shared_actions_sooner() {
        let mut rng = Rng::new(6);
        let p = Params { sims: 3000, top: 16, ..Params::default() };
        // share of the visits to the rivals' positions that go to shared
        // actions where there are any, and the same for the one who searches
        let mut share = [[(0u32, 0u32); 2]; 2];
        for seed in 0..12 {
            let st = midgame(300 + seed, 90);
            let me = st.to_move();
            for (k, points) in [0.0, 3.0].into_iter().enumerate() {
                let mut s = Search::new(st.clone(), p);
                s.eager = std::array::from_fn(|q| if q == me { 0.0 } else { points });
                s.begin(p);
                run(&mut s, &mut rng);
                for nd in s.nodes.iter().filter(|n| !n.over && n.edges.iter().any(|e| shared(e.act))) {
                    let x = &mut share[k][(nd.who as usize == me) as usize];
                    x.0 += nd.edges.iter().filter(|e| shared(e.act)).map(|e| e.visits).sum::<u32>();
                    x.1 += nd.edges.iter().map(|e| e.visits).sum::<u32>();
                }
            }
        }
        let part = |k: usize, own: usize| share[k][own].0 as f32 / share[k][own].1 as f32;
        assert!(part(1, 0) > 2.0 * part(0, 0), "{share:?}");
        assert!((part(1, 1) - part(0, 1)).abs() < 0.1, "{share:?}");
    }

    #[test]
    fn eager_players_take_offered_power() {
        let mut rng = Rng::new(8);
        let p = Params { sims: 64, top: 2, ..Params::default() };
        let mut taken = [0.0; 3];
        let mut seen = 0;
        for seed in 0..60 {
            let mut st = midgame(700 + seed, 60);
            let mut legal = Vec::new();
            while !st.over() && !(st.top().kind == T_LEECH && st.top().a < 5) {
                st.legal(&mut legal);
                st.apply(legal[rng.below(legal.len())] as usize);
            }
            if st.over() {
                continue;
            }
            seen += 1;
            let me = st.to_move();
            // nobody eager, the one who decides, the others
            for (k, who) in [None, Some(true), Some(false)].into_iter().enumerate() {
                let mut s = Search::new(st.clone(), p);
                s.eager = std::array::from_fn(|q| if who == Some(q == me) { 1.0 } else { 0.0 });
                s.begin(p);
                run(&mut s, &mut rng);
                let yes = s.root().edges.iter().position(|e| e.act as usize == A_YES).unwrap();
                taken[k] += s.target()[yes];
            }
        }
        let share = taken.map(|x| x / seen as f32);
        assert!(seen > 20 && share[1] > share[0] + 0.1, "{seen} {share:?}");
        assert!((share[2] - share[0]).abs() < 0.1, "{share:?}");
    }

    #[test]
    fn search_finds_the_move_that_scores() {
        // the stand-in values points on the board, so the chosen action
        // must be at least as good as the one that gains most at once
        let mut rng = Rng::new(4);
        let mut found = 0;
        for seed in 0..12 {
            let st = midgame(100 + seed, 70);
            let me = st.to_move();
            let gain = |a: u16| {
                let mut t = st.clone();
                t.apply(a as usize);
                t.p[me].vp - st.p[me].vp
            };
            let mut legal = Vec::new();
            st.legal(&mut legal);
            let best = legal.iter().map(|&a| gain(a)).max().unwrap();
            if best < 2 {
                continue;
            }
            let p = Params { sims: 400, top: 200, noise: 0.0, ..Params::default() };
            let mut s = Search::new(st.clone(), p);
            s.begin(p);
            run(&mut s, &mut rng);
            let e = s.choose();
            let top = s.root().edges.iter().position(|e| gain(e.act) == best).unwrap();
            let all: Vec<f32> = s.root().edges.iter().map(|e| e.worth / e.visits as f32).collect();
            let mean = all.iter().sum::<f32>() / all.len() as f32;
            // halving judges by early averages, so allow a small loss
            assert!(all[e] >= all[top] - 0.03, "seed {seed}: {} < {}", all[e], all[top]);
            assert!(all[e] > mean, "seed {seed}: {} <= {mean}", all[e]);
            found += 1;
        }
        assert!(found > 0);
    }

    #[test]
    fn waves_do_not_change_the_search() {
        let mut rng = Rng::new(5);
        for seed in 0..24 {
            let st = midgame(seed / 2, 40 + 8 * (seed / 2) as usize);
            let p = Params { top: 12, sims: 150, ..Params::default() };
            let (mut a, mut b) = (Search::new(st.clone(), p), Search::new(st, p));
            let ahead = seed % 2 == 1;
            if ahead {
                b.look_ahead();
            }
            for turn in 0..4 {
                a.begin(p);
                b.begin(p);
                run(&mut a, &mut rng);
                let mut waves = 0;
                loop {
                    let w = b.wave(8, 1, &mut rng);
                    if w.is_empty() {
                        break;
                    }
                    waves += 1;
                    let mut outs = vec![vec![0u16; NOUT]; w.len()];
                    for (o, &n) in outs.iter_mut().zip(&w) {
                        answer(&b.nodes[n].st, o);
                    }
                    b.land(outs.iter().map(|o| o.as_slice()));
                }
                assert!(waves < if ahead { 60 } else { 75 } || a.root().edges.len() < 12, "{waves} waves");
                let visits = |s: &Search| s.root().edges.iter().map(|e| e.visits).collect::<Vec<_>>();
                assert_eq!(visits(&a), visits(&b), "seed {seed} turn {turn}");
                let e = a.choose();
                assert_eq!(e, b.choose());
                a.advance(e);
                b.advance(e);
                if a.root().st.over() {
                    break;
                }
            }
        }
    }

    #[test]
    fn what_looks_best_in_the_end_was_looked_into() {
        let mut rng = Rng::new(8);
        let (mut before, mut after, mut seen) = (0, 0, 0);
        for seed in 0..40 {
            let st = midgame(seed / 2, 40 + 8 * (seed / 2) as usize);
            for recall in [false, true] {
                let p = Params { top: 24, sims: 3000, recall, ..Params::default() };
                let mut t = Search::new(st.clone(), p);
                t.begin(p);
                if seed % 2 == 0 {
                    run(&mut t, &mut rng);
                } else {
                    loop {
                        let w = t.wave(16, 4, &mut rng);
                        if w.is_empty() {
                            break;
                        }
                        let mut outs = vec![vec![0u16; NOUT]; w.len()];
                        for (o, &n) in outs.iter_mut().zip(&w) {
                            answer(&t.nodes[n].st, o);
                        }
                        t.land(outs.iter().map(|o| o.as_slice()));
                    }
                }
                assert_eq!(t.root().edges.iter().map(|e| e.visits).sum::<u32>(), 3000);
                if t.root().edges.len() < 12 {
                    continue;
                }
                let last = t.alive.iter().map(|&e| t.root().edges[e as usize].visits).max().unwrap();
                let p = t.target().to_vec();
                let best = (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
                let few = (t.root().edges[best].visits * 2 < last) as u32;
                seen += 1;
                *(if recall { &mut after } else { &mut before }) += few;
            }
        }
        assert!(seen > 30 && before > 0 && after * 3 <= before, "{seen} searches, {before} without and {after} with");
    }

    #[test]
    fn many_simulations_at_once_leave_no_trace() {
        let mut rng = Rng::new(6);
        let mut full = 0;
        for seed in 0..8 {
            let st = midgame(seed, 60 + 30 * seed as usize);
            let p = Params { top: 12, sims: 600, ..Params::default() };
            let mut s = Search::new(st, p);
            if seed > 3 {
                s.look_ahead();
            }
            for turn in 0..3 {
                s.begin(p);
                let kept = s.root().visits;
                // up to three batches under way
                let mut sent = VecDeque::new();
                loop {
                    while sent.len() < 1 + seed as usize % 3 {
                        let w = s.wave(32, 16, &mut rng);
                        if w.is_empty() {
                            break;
                        }
                        full += (w.len() == 32) as usize;
                        sent.push_back(w);
                    }
                    let mut u: Vec<usize> = sent.iter().flatten().copied().collect();
                    let n = u.len();
                    u.sort_unstable();
                    u.dedup();
                    assert_eq!(u.len(), n, "the same leaf twice");
                    let Some(w) = sent.pop_front() else { break };
                    let mut outs = vec![vec![0u16; NOUT]; w.len()];
                    for (o, &n) in outs.iter_mut().zip(&w) {
                        answer(&s.nodes[n].st, o);
                    }
                    s.land(outs.iter().map(|o| o.as_slice()));
                }
                assert!(s.flying.is_empty() && s.aloft.iter().all(|&n| n == 0));
                assert_eq!(s.root().visits - kept, 600 + (turn == 0) as u32);
                for nd in s.nodes.iter().filter(|nd| !nd.over) {
                    assert!(nd.ready);
                    assert!(nd.visits > 0 || seed > 3 && nd.tried == 0 && nd.edges.iter().all(|e| e.visits == 0 && e.worth == 0.0));
                    if nd.visits == 0 {
                        continue;
                    }
                    let below: u32 = nd.edges.iter().map(|e| e.visits).sum();
                    assert_eq!(nd.visits, below + 1);
                    for e in nd.edges.iter().filter(|e| e.visits > 0) {
                        let kid = &s.nodes[e.child as usize];
                        assert_eq!(kid.visits, e.visits);
                        let mean = s.p.util.of(&kid.mean(), nd.n as usize)[nd.who as usize];
                        assert!((e.worth / e.visits as f32 - mean).abs() < 1e-3, "{} {mean}", e.worth / e.visits as f32);
                    }
                }
                let e = s.choose();
                s.advance(e);
                if s.root().st.over() {
                    break;
                }
            }
        }
        assert!(full > 80, "{full} full batches");
    }
}
