//! A planner for the last round.
//!
//! In the last round nothing is left but to turn what a player owns into
//! points, with an exact score at the end: a puzzle of some twenty decisions
//! whose order matters. A search over all players sees only a few of them
//! ahead. If the others are taken to act as the network expects, though, one
//! player's line can be improved as a whole, by thousands of tries that need
//! no network: nested rollout policy adaptation (Rosin 2011). It draws lines
//! from a table of weights, and moves the weights towards the best line so
//! far; every level does that with the best lines of the level below.

use crate::mcts::exp;
use crate::rng::Rng;
use crate::state::*;

/// Tells whether to make do with what has been found.
pub type Enough<'a> = &'a (dyn Fn() -> bool + Sync);

/// Kind of a decision and the action chosen.
pub type Step = (u8, u16);

/// The own decisions of a line are told apart by turn, up to this many.
const TURNS: usize = 24;

/// Something to do, and its place among the weights for a single turn.
#[derive(Clone, Copy)]
struct Act {
    a: u16,
    slot: u16,
}

/// A weight for whatever fits into 16 bits, so that no number has to be
/// checked. Few are in use, the others are 0.
type Weights = Box<[f32; 1 << 16]>;

/// Weights of the actions, for all turns together and for each turn. Of the
/// latter there are only those that came up so far (see `Room::slots`): these
/// tables are copied all the time.
struct Table {
    all: Weights,
    turn: Weights,
}

impl Default for Table {
    fn default() -> Table {
        let none = || vec![0.0; 1 << 16].into_boxed_slice().try_into().unwrap();
        Table { all: none(), turn: none() }
    }
}

impl Table {
    /// `known`: how many weights for a single turn are in use.
    fn clear(&mut self, known: usize) {
        self.all[..NACT].fill(0.0);
        self.turn[..known].fill(0.0);
    }

    fn copy(&mut self, o: &Table, known: usize) {
        self.all[..NACT].copy_from_slice(&o.all[..NACT]);
        self.turn[..known].copy_from_slice(&o.turn[..known]);
    }

    /// The chances of the actions of a decision, in the first places of `out`. That has `room_for`
    /// them: whole groups of `LANES`, which are worked out at once. `bias` changes the weights.
    fn chances(&self, legal: &[Act], bias: impl Fn(&Act, f32) -> f32, out: &mut [f32]) {
        // the places left over in the last group: next to nothing in a sum of 1 or more
        if let Some(last) = out.as_chunks_mut::<LANES>().0.last_mut() {
            *last = [f32::NEG_INFINITY; LANES];
        }
        for (p, x) in out.iter_mut().zip(legal) {
            *p = bias(x, self.all[x.a as usize] + self.turn[x.slot as usize]);
        }
        let groups = out.as_chunks_mut::<LANES>().0;
        let higher = |a: f32, b: f32| if b > a { b } else { a };
        let mut tops = groups[0];
        for g in &groups[1..] {
            tops = std::array::from_fn(|i| higher(tops[i], g[i]));
        }
        let top = higher(higher(tops[0], tops[1]), higher(tops[2], tops[3]));
        let mut sum = 0.0;
        for g in &mut *groups {
            *g = g.map(|x| exp(x - top));
            // one after the other: the last digit depends on the order
            sum = g.iter().fold(sum, |a, x| a + x);
        }
        for g in groups {
            *g = g.map(|x| x / sum);
        }
    }

    /// Make the choices of a line more likely.
    fn adapt(&mut self, line: &Line, p: &mut Vec<f32>) {
        // all from the weights as they were
        let mut out = room(p, line.choices().map(|(legal, _)| room_for(legal)).sum());
        for (legal, _) in line.choices() {
            let now;
            (now, out) = out.split_at_mut(room_for(legal));
            self.chances(legal, |_, w| w, now);
        }
        let mut p = &p[..];
        for (legal, own) in line.choices() {
            for (x, p) in legal.iter().zip(p) {
                self.add(x, -p);
            }
            self.add(own, 1.0);
            p = &p[room_for(legal)..];
        }
    }

    #[inline(always)]
    fn add(&mut self, x: &Act, d: f32) {
        self.all[x.a as usize] += 0.4 * d;
        self.turn[x.slot as usize] += 0.6 * d;
    }
}

/// Chances worked out at once.
const LANES: usize = 4;

/// Places among the chances for the actions of a decision.
fn room_for(legal: &[Act]) -> usize {
    legal.len().next_multiple_of(LANES)
}

/// The first `n` places of `p`, whatever is in them.
fn room(p: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if p.len() < n {
        p.resize(n, 0.0);
    }
    &mut p[..n]
}

/// The own decisions of one line, and what they were chosen from.
#[derive(Default)]
struct Line {
    score: f32,
    steps: Vec<Step>,
    own: Vec<Act>,
    legal: Vec<Act>,
    ends: Vec<u32>,
}

impl Line {
    fn clear(&mut self) {
        self.steps.clear();
        self.own.clear();
        self.legal.clear();
        self.ends.clear();
    }

    fn copy(&mut self, o: &Line) {
        self.score = o.score;
        self.steps.clone_from(&o.steps);
        self.own.clone_from(&o.own);
        self.legal.clone_from(&o.legal);
        self.ends.clone_from(&o.ends);
    }

    /// For every decision what it was chosen from, and the choice.
    fn choices(&self) -> impl Iterator<Item = (&[Act], &Act)> {
        let mut from = 0;
        self.own.iter().zip(&self.ends).map(move |(own, &to)| {
            let legal = &self.legal[from..to as usize];
            from = to as usize;
            (legal, own)
        })
    }
}

/// One level of the search.
#[derive(Default)]
struct Level {
    table: Table,
    /// What it begins with, and the best so far.
    first: Line,
    best: Line,
    /// The latest try, on the lowest level.
    last: Line,
}

#[derive(Clone, Debug)]
pub struct Plan {
    /// What to decide, in order.
    pub steps: Vec<Step>,
    /// Final points of the line the plan started from, and of the plan, if
    /// the others act as expected.
    pub before: f32,
    pub after: f32,
}

/// The next of `steps` that is possible now; `at` is how far they were
/// followed. Turns that have become impossible are left out.
pub fn follow(steps: &[Step], at: &mut usize, kind: u8, legal: &[u16]) -> Option<u16> {
    follow_if(steps, at, kind, |a| legal.contains(&a))
}

/// The same if `can` tells what is possible.
fn follow_if(steps: &[Step], at: &mut usize, kind: u8, can: impl Fn(u16) -> bool) -> Option<u16> {
    let mut i = *at;
    if kind == T_MAIN {
        while i < steps.len() {
            let (k, a) = steps[i];
            i += 1;
            if k == T_MAIN && can(a) {
                *at = i;
                return Some(a);
            }
        }
        *at = i;
        return None;
    }
    // the decisions that belong to the turn
    while i < steps.len() && steps[i].0 != T_MAIN {
        if steps[i].0 == kind && can(steps[i].1) {
            *at = i + 1;
            return Some(steps[i].1);
        }
        i += 1;
    }
    None
}

fn passing(a: u16) -> bool {
    is_pass(a as usize)
}

/// What the weight of an action is lowered by when a line is drawn: without
/// any hint it would end early or waste its goods.
static BIAS: [f32; NACT] = {
    let mut t = [0.0; NACT];
    let mut a = 0;
    while a < NACT {
        if is_pass(a) {
            t[a] = -3.0;
        } else if is_conversion(a) {
            t[a] = -1.5;
        }
        a += 1;
    }
    t
};

struct Puzzle<'a> {
    start: &'a State,
    me: usize,
    /// What the first own decision may be (empty: anything legal).
    first: &'a [u16],
    /// What each seat does, `me` included.
    scripts: Vec<Vec<Step>>,
}

/// A position where the planner has to choose, or the end of the game. Most
/// lines begin like an earlier one, and what the others do in between depends
/// on the own choices alone: so these positions are kept, with what is
/// possible there, and lead from one to the next. What it takes to go on from
/// them is in `Room::places`: to go where others have been does not need it.
struct Spot {
    kind: u8,
    over: bool,
    score: f32,
    /// Own turns so far.
    turn: usize,
    /// Its actions, from and to in `Room::acts`.
    legal: (usize, usize),
}

/// The position of a spot.
#[derive(Clone)]
struct Place {
    st: State,
    /// How far each script was followed.
    at: [usize; MAXP],
}

const NOSPOT: u32 = u32::MAX;
/// So many are kept; then they are forgotten, and it begins anew.
const SPOTS: usize = 4096;

/// Room to work in.
#[derive(Default)]
struct Room {
    spots: Vec<Spot>,
    places: Vec<Place>,
    acts: Vec<Act>,
    /// The spot each of these actions leads to, if it was tried.
    after: Vec<u32>,
    /// Which weight belongs to an action in a turn, and how many there are.
    slots: Vec<u16>,
    known: usize,
    legal: Vec<u16>,
    p: Vec<f32>,
}

impl Room {
    /// Adds the actions in `legal`, for an own decision in this turn, to `acts`.
    fn add(&mut self, turn: usize) {
        let Room { slots, known, legal, acts, after, .. } = self;
        let slots = &mut slots[turn.min(TURNS - 1) * NACT..][..NACT];
        acts.extend(legal.iter().map(|&a| {
            let s = &mut slots[a as usize];
            if *s == u16::MAX {
                *s = *known as u16;
                *known += 1;
            }
            Act { a, slot: *s }
        }));
        after.resize(acts.len(), NOSPOT);
    }
}

thread_local! {
    /// Kept from plan to plan: getting so much memory takes longer than
    /// many a try.
    static ROOM: std::cell::RefCell<(Room, Vec<Level>)> = Default::default();
}

impl Puzzle<'_> {
    /// What another player does now: the next thing in their script that is
    /// possible, else pass or decline.
    fn other(&self, st: &State, at: &mut [usize; MAXP], legal: &mut Vec<u16>) -> u16 {
        let (q, kind) = (st.to_move(), st.top().kind);
        let (script, at) = (&self.scripts[q], &mut at[q]);
        if kind == T_MAIN && st.round == 6 && st.has_choice(q) {
            // to ask for the few actions of the script is far less work than to list all
            return follow_if(script, at, kind, |a| st.may(q, &st.p[q], a as usize)).unwrap_or(A_LAST as u16);
        }
        st.legal(legal);
        if legal.len() == 1 {
            return legal[0];
        }
        follow(script, at, kind, legal).unwrap_or_else(|| {
            let dull = |a: &u16| if kind == T_MAIN { passing(*a) } else { *a as usize == A_SKIP };
            legal.iter().copied().find(dull).unwrap_or(legal[0])
        })
    }

    /// Go on from the latest position to where `me` has a choice, or to the end, and add the spot.
    fn on(&self, mut turn: usize, w: &mut Room) {
        let from = w.acts.len();
        let Place { st, at } = w.places.last_mut().unwrap();
        let over = loop {
            if st.over() {
                break true;
            }
            let a = if st.to_move() != self.me {
                self.other(st, at, &mut w.legal)
            } else if st.sensible(&mut w.legal) == 1 {
                w.legal[0]
            } else {
                // whoever follows the plan is asked wherever something is legal
                break false;
            };
            st.apply(a as usize);
        };
        let kind = if over { 0 } else { st.top().kind };
        let score = st.p[self.me].vp as f32;
        if !over {
            turn += (kind == T_MAIN) as usize;
            w.add(turn);
        }
        w.spots.push(Spot { kind, over, score, turn, legal: (from, w.acts.len()) });
    }

    /// The first spot. Lines may only be played after this.
    fn open(&self, w: &mut Room) {
        w.spots.clear();
        w.places.clear();
        w.acts.clear();
        w.after.clear();
        w.slots.clear();
        w.slots.resize(TURNS * NACT, u16::MAX);
        w.known = 0;
        w.places.push(Place { st: self.start.clone(), at: [0; MAXP] });
        self.on(0, w);
        if !self.first.is_empty() {
            w.acts.retain(|x| self.first.contains(&x.a));
            w.after.truncate(w.acts.len());
            w.spots[0].legal.1 = w.acts.len();
        }
    }

    /// From spot `i` over the action at `k` in `Room::acts` to the next one.
    fn go(&self, i: usize, k: usize, w: &mut Room) -> usize {
        if w.after[k] != NOSPOT {
            return w.after[k] as usize;
        }
        let (turn, a) = (w.spots[i].turn, w.acts[k].a);
        let mut known = true;
        w.places.extend_from_within(i..=i);
        if w.spots.len() >= SPOTS {
            // only the first stays, and the new one
            w.places.swap_remove(1);
            w.places.truncate(2);
            w.spots.truncate(1);
            w.acts.truncate(w.spots[0].legal.1);
            w.after.truncate(w.acts.len());
            w.after.fill(NOSPOT);
            known = i == 0;
        }
        w.places.last_mut().unwrap().st.apply(a as usize);
        let new = w.spots.len();
        self.on(turn, w);
        if known {
            w.after[k] = new as u32;
        }
        new
    }

    /// Play to the end; `choose` tells which of the actions to take.
    fn play(&self, w: &mut Room, line: &mut Line, mut choose: impl FnMut(u8, &[Act], &mut Vec<f32>) -> usize) {
        line.clear();
        let mut i = 0;
        loop {
            let spot = &w.spots[i];
            if spot.over {
                line.score = spot.score;
                return;
            }
            let (from, to) = spot.legal;
            let legal = &w.acts[from..to];
            let k = choose(spot.kind, legal, &mut w.p);
            let x = legal[k];
            line.steps.push((spot.kind, x.a));
            line.own.push(x);
            line.legal.extend_from_slice(legal);
            line.ends.push(line.legal.len() as u32);
            i = self.go(i, from + k, w);
        }
    }

    /// The line of the own script.
    fn known(&self, w: &mut Room, line: &mut Line) {
        let mut at = 0;
        let mut acts = Vec::new();
        self.play(w, line, |kind, legal, _| {
            acts.clear();
            acts.extend(legal.iter().map(|x| x.a));
            let a = follow(&self.scripts[self.me], &mut at, kind, &acts);
            let find = |a| acts.iter().position(|&x| x == a);
            let end = || acts.iter().position(|&a| kind == T_MAIN && passing(a));
            a.and_then(find).or_else(end).unwrap_or(acts.len() - 1)
        })
    }

    fn drawn(&self, t: &Table, rng: &mut Rng, w: &mut Room, line: &mut Line) {
        self.play(w, line, |_, legal, p| {
            let p = room(p, room_for(legal));
            t.chances(legal, |x, w| w + BIAS[x.a as usize], p);
            let mut x = rng.unit();
            let hit = p[..legal.len()].iter().position(|p| {
                x -= p;
                x < 0.0
            });
            hit.unwrap_or(legal.len() - 1)
        })
    }

    /// Search on all `levels`, the lowest first. The highest begins with its
    /// `first` line and has the result in `best`.
    fn improve(&self, levels: &mut [Level], width: usize, enough: Option<Enough>, rng: &mut Rng, w: &mut Room) {
        let (this, below) = levels.split_last_mut().unwrap();
        this.best.copy(&this.first);
        for k in 1..=width {
            let line = if below.is_empty() {
                self.drawn(&this.table, rng, w, &mut this.last);
                &mut this.last
            } else {
                if enough.is_some_and(|f| f()) {
                    break;
                }
                let lowest = below.len() == 1;
                let next = below.last_mut().unwrap();
                next.table.copy(&this.table, w.known);
                next.first.copy(if lowest { &this.best } else { &this.first });
                self.improve(below, width, enough, rng, w);
                &mut below.last_mut().unwrap().best
            };
            if line.score >= this.best.score {
                std::mem::swap(line, &mut this.best);
            }
            // nobody reads the weights after the last try
            if k < width {
                this.table.adapt(&this.best, &mut w.p);
            }
        }
    }
}

/// Improve the rest of the game for seat `me`. `line` is how it might go on:
/// seat, kind of decision and action, for all seats. `first`: what the first
/// decision may be, if not everything legal. `width` tries on each of `levels`
/// levels make width^levels lines, or fewer if it is `enough` before.
#[allow(clippy::too_many_arguments)]
pub fn plan(
    start: &State,
    me: usize,
    first: &[u16],
    line: &[(u8, u8, u16)],
    width: usize,
    levels: usize,
    enough: Option<Enough>,
    rng: &mut Rng,
) -> Plan {
    let mut scripts = vec![Vec::new(); start.n()];
    for &(q, k, a) in line {
        scripts[q as usize].push((k, a));
    }
    let puzzle = Puzzle { start, me, first, scripts };
    ROOM.with_borrow_mut(|(w, all)| {
        all.iter_mut().for_each(|l| l.table.clear(w.known));
        all.resize_with(levels.max(all.len()), Level::default);
        let all = &mut all[..levels];
        let top = levels - 1;
        puzzle.open(w);
        puzzle.known(w, &mut all[top].first);
        for _ in 0..2 {
            let Level { table, first, .. } = &mut all[top];
            table.adapt(first, &mut w.p);
        }
        puzzle.improve(all, width, enough, rng, w);
        let Level { first, best, .. } = &all[top];
        Plan { before: first.score, after: best.score, steps: best.steps.clone() }
    })
}

/// The whole line behind a plan: all actions from `start` to the end, and at
/// which of them seat `me` followed the plan.
pub fn whole(start: &State, me: usize, line: &[(u8, u8, u16)], steps: &[Step]) -> (Vec<u16>, Vec<usize>, State) {
    let mut scripts = vec![Vec::new(); start.n()];
    for &(q, k, a) in line {
        scripts[q as usize].push((k, a));
    }
    let puzzle = Puzzle { start, me, first: &[], scripts };
    let mut st = start.clone();
    let mut at = [0; MAXP];
    let (mut acts, mut own, mut legal) = (Vec::new(), Vec::new(), Vec::new());
    while !st.over() {
        st.legal(&mut legal);
        let a = if st.to_move() != me {
            puzzle.other(&st, &mut at, &mut legal)
        } else if legal.len() == 1 {
            legal[0]
        } else {
            let (kind, a) = steps[own.len()];
            assert!(kind == st.top().kind && legal.contains(&a), "the plan does not fit");
            own.push(acts.len());
            a
        };
        acts.push(a);
        st.apply(a as usize);
    }
    (acts, own, st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heur::{Heuristic, Weights};

    /// Plans are no worse than the line they start from, and following them
    /// gives the points they promise.
    #[test]
    fn plans_keep_their_promise() {
        let mut legal = Vec::new();
        let (mut before, mut after) = (0.0, 0.0);
        for g in 0..8u64 {
            let mut rng = Rng::new(500 + g);
            let players = 2 + (g % 4) as u8;
            let mut st = State::new(Config { players, draft: (g % 5) as u8, map: (players == 2) as u8, exp: 0 }, &mut rng);
            let mut bot = Heuristic::new(Weights::default(), 60, 0.0);
            let mut start = None;
            let mut line = Vec::new();
            while !st.over() {
                st.legal(&mut legal);
                if start.is_none() && st.round == 6 && st.top().kind == T_MAIN {
                    start = Some(st.clone());
                }
                let a = if legal.len() == 1 { legal[0] as usize } else { bot.choose(&st, &legal, &mut rng) };
                if start.is_some() && legal.len() > 1 {
                    line.push((st.to_move() as u8, st.top().kind, a as u16));
                }
                st.apply(a);
            }
            let start = start.unwrap();
            let me = rng.below(start.n());
            // the script as it was gives the result as it was
            let own: Vec<Step> = line.iter().filter(|s| s.0 as usize == me).map(|s| (s.1, s.2)).collect();
            assert_eq!(whole(&start, me, &line, &own).2.p[me].vp, st.p[me].vp);
            let p = plan(&start, me, &[], &line, 6, 3, None, &mut rng);
            assert_eq!(p.before, st.p[me].vp as f32);
            assert!(p.after >= p.before);
            let (acts, own, end) = whole(&start, me, &line, &p.steps);
            assert_eq!(end.p[me].vp as f32, p.after);
            assert_eq!(own.len(), p.steps.len());
            assert!(acts.len() > own.len());
            // with some of the first actions only
            start.legal(&mut legal);
            let some: Vec<u16> = legal.iter().copied().step_by(3).collect();
            let me = start.to_move();
            let p = plan(&start, me, &some, &line, 4, 3, None, &mut rng);
            assert!(some.contains(&p.steps[0].1));
            assert_eq!(whole(&start, me, &line, &p.steps).2.p[me].vp as f32, p.after);
            before += p.before;
            after += p.after;
        }
        assert!(after > before + 8.0, "{before} {after}");
    }
}
