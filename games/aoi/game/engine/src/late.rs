//! The rest of the last round as one course.
//!
//! In the last round nothing is left but to turn what a player owns into
//! points: some fifteen decisions that hang together, with an exact score at
//! the end. A search over all players sees only the first few of them ahead.
//! Here the network plays the whole rest out for everybody; then single
//! decisions of that course are changed to what it thinks next best, and it
//! plays on from there. What comes out well is changed again. At the end the
//! best first moves are compared once more, against replies that scatter.

use crate::acts::encode_full;
use crate::encode::{encode, policy_index, unhalf, NIN};
use crate::net::NOUT;
use crate::plan::{follow, Enough, Step};
use crate::relate::{encode_all, NROW};
use crate::rng::Rng;
use crate::state::*;
use std::collections::HashSet;

/// Runs rows through the network: how many there are, what fills row i, and
/// what gets its result.
pub type Eval<'a> = &'a mut dyn FnMut(usize, &(dyn Fn(usize, &mut [u16]) + Sync), &mut dyn FnMut(usize, &[u16]));

/// How far to go.
#[derive(Clone, Copy, Debug)]
pub struct Effort {
    /// Changed courses that are played out at once, and how often.
    pub each: usize,
    pub rounds: usize,
    /// Replies tried per first move at the end (0: none).
    pub check: usize,
    /// What a change to a rare action is held back by, per unit of the logarithm
    /// of its probability, against the worth of the course it belongs to.
    pub rare: f32,
}

/// Alternatives kept per decision.
const KEPT: usize = 16;

/// First moves compared at the end, and how much worse one may look (0.6 is
/// a margin of 100 points, or 0.4 a certain win).
const FIRSTS: usize = 4;
const CLOSE: f32 = 0.08;

/// A course to the end of the game.
pub struct Course {
    /// The decisions of the one who plans.
    pub steps: Vec<Step>,
    /// All actions: seat, kind of decision and action.
    pub line: Vec<(u8, u8, u16)>,
    /// Final points of the one who plans.
    pub points: f32,
    /// The first moves compared at the end, this course's own first.
    pub ways: Vec<Way>,
}

/// What a first move leads to, on average over the replies tried.
#[derive(Clone)]
pub struct Way {
    pub act: u16,
    /// Final points of everybody.
    pub vp: Vec<f32>,
    /// Of the one who plans: points for area, science and leftover goods.
    pub parts: [f32; 3],
}

impl Way {
    fn of(act: u16, me: usize, ends: &[&State]) -> Way {
        let mean = |f: &dyn Fn(&State) -> f32| ends.iter().map(|s| f(s)).sum::<f32>() / ends.len() as f32;
        Way {
            act,
            vp: (0..ends[0].n()).map(|q| mean(&|s| s.p[q].vp as f32)).collect(),
            parts: [0, 1, 2].map(|k| mean(&|s| s.final_parts[me][k] as f32)),
        }
    }
}

/// A decision of the one who plans.
#[derive(Clone)]
struct Own {
    st: State,
    /// Actions before it, those without a choice included.
    at: usize,
    kind: u8,
    act: u16,
    /// Other actions with the logarithm of their probability, best first.
    rest: Vec<(f32, u16)>,
}

struct Line {
    st: State,
    script: Vec<Step>,
    /// How far the script was followed, and what it says at the decision the
    /// network is being asked about.
    at: usize,
    next: Option<u16>,
    own: Vec<Own>,
    all: Vec<(u8, u8, u16)>,
}

/// Input of the network for a decision between `legal`.
pub fn fill(st: &State, legal: &[u16], row: &mut [u16]) {
    match row.len() {
        NIN => encode(st, row),
        NROW => encode_all(st, legal, row),
        _ => encode_full(st, legal, legal.iter().copied(), row),
    }
}

/// The actions with their logits, best first.
pub fn sorted(legal: &[u16], out: &[u16], list: &mut Vec<(f32, u16)>) {
    list.clear();
    let more = out.get(NOUT..).unwrap_or(&[]);
    list.extend(legal.iter().enumerate().map(|(i, &a)| {
        (unhalf(out[policy_index(a as usize)]) + more.get(i).map_or(0.0, |x| unhalf(*x)), a)
    }));
    list.sort_by(|a, b| b.0.total_cmp(&a.0));
}

/// What a result is worth to `me`, as in the search: the chance to win, the
/// place and the margin, with some doubt about how the others really go on.
pub fn worth(st: &State, me: usize) -> f32 {
    let v: Vec<f32> = st.p[..st.n()].iter().map(|p| p.vp as f32).collect();
    let most = v.iter().fold(f32::MIN, |a, &x| a.max(x));
    let e = |x: f32| ((x - most) / 4.0).exp();
    let win = e(v[me]) / v.iter().map(|&x| e(x)).sum::<f32>();
    let (mut place, mut margin) = (0.0, 0.0);
    for (_, x) in v.iter().enumerate().filter(|x| x.0 != me) {
        place += 1.0 / (1.0 + ((x - v[me]) / 4.0).exp());
        margin += v[me] - x;
    }
    0.4 * win + (0.25 * place + 0.006 * margin) / (v.len() - 1) as f32
}

/// Play games to the end, all at once. `me` follows a script as far as it
/// fits; everything else is the network's first choice, or with `scatter` for
/// the others one drawn from its policy. `first`: what the very first decision
/// may be, if not everything legal. With `keep` the alternatives of each own
/// decision are noted. None: that would have taken too long.
#[allow(clippy::too_many_arguments)]
fn play_out(
    net: Eval,
    me: usize,
    first: &[u16],
    starts: Vec<(State, Vec<Step>)>,
    keep: bool,
    scatter: bool,
    enough: Enough,
    rng: &mut Rng,
) -> Option<Vec<Line>> {
    let mut lines: Vec<Line> = starts
        .into_iter()
        .map(|(st, script)| Line { st, script, at: 0, next: None, own: vec![], all: vec![] })
        .collect();
    let mut legal: Vec<Vec<u16>> = vec![vec![]; lines.len()];
    let (mut active, mut list) = (Vec::new(), Vec::new());
    loop {
        active.clear();
        for (i, l) in lines.iter_mut().enumerate() {
            while !l.st.over() {
                l.st.legal(&mut legal[i]);
                if l.all.is_empty() && !first.is_empty() {
                    legal[i].retain(|a| first.contains(a));
                }
                let (who, kind) = (l.st.to_move(), l.st.top().kind);
                let mut a = legal[i][0];
                if legal[i].len() > 1 {
                    l.next = None;
                    if who == me && l.at < l.script.len() {
                        l.next = follow(&l.script, &mut l.at, kind, &legal[i]);
                    }
                    // the network is asked all the same if the alternatives are wanted
                    match l.next {
                        Some(x) if !keep => a = x,
                        _ => {
                            active.push(i);
                            break;
                        }
                    }
                }
                l.all.push((who as u8, kind, a));
                l.st.apply(a as usize);
            }
        }
        if active.is_empty() {
            return Some(lines);
        }
        if enough() {
            return None;
        }
        let mut picks: Vec<(u16, Vec<(f32, u16)>)> = Vec::with_capacity(active.len());
        net(active.len(), &|k, row| fill(&lines[active[k]].st, &legal[active[k]], row), &mut |k, out| {
            let l = &lines[active[k]];
            sorted(&legal[active[k]], out, &mut list);
            let own = l.st.to_move() == me;
            let mut a = l.next.unwrap_or(list[0].1);
            if scatter && !own {
                a = list.iter().map(|x| (x.0 + rng.gumbel(), x.1)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
            }
            let mut rest = Vec::new();
            if keep && own {
                let sum = list.iter().map(|x| (x.0 - list[0].0).exp()).sum::<f32>().ln() + list[0].0;
                rest = list.iter().filter(|x| x.1 != a).take(KEPT).map(|x| (x.0 - sum, x.1)).collect();
            }
            picks.push((a, rest));
        });
        for (&i, (a, rest)) in active.iter().zip(picks) {
            let l = &mut lines[i];
            let (who, kind) = (l.st.to_move(), l.st.top().kind);
            if who == me && keep {
                l.own.push(Own { st: l.st.clone(), at: l.all.len(), kind, act: a, rest });
            }
            l.all.push((who as u8, kind, a));
            l.st.apply(a as usize);
        }
    }
}

struct Found {
    worth: f32,
    own: Vec<Own>,
    all: Vec<(u8, u8, u16)>,
    end: State,
}

struct Pool {
    me: usize,
    rare: f32,
    found: Vec<Found>,
    /// Changes not tried yet: their promise, course, decision and new action.
    open: Vec<(f32, usize, usize, u16)>,
    /// Ways to begin a course that were tried, and what courses came to.
    tried: HashSet<Vec<u16>>,
    ends: HashSet<Vec<u16>>,
}

impl Pool {
    /// A course that was played out; its first `from` decisions are not to be
    /// changed.
    fn add(&mut self, l: Line, from: usize) {
        let worth = worth(&l.st, self.me);
        // the same actions in another order to the same end need no second look
        let mut name: Vec<u16> = l.own.iter().map(|o| o.act).collect();
        name.sort_unstable();
        name.extend(l.st.p[..l.st.n()].iter().map(|p| p.vp as u16));
        if self.ends.insert(name) {
            for (i, o) in l.own.iter().enumerate().skip(from) {
                let better = o.rest.iter().filter(|x| x.0 > -7.6);
                self.open.extend(better.map(|&(p, a)| (worth + self.rare * p, self.found.len(), i, a)));
            }
        }
        self.found.push(Found { worth, own: l.own, all: l.all, end: l.st });
    }

    /// The most promising changes, as positions with what was planned after them.
    fn pick(&mut self, most: usize) -> Vec<(usize, usize, u16)> {
        self.open.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut at, mut list) = (0, Vec::new());
        while at < self.open.len() && list.len() < most {
            let (_, c, i, a) = self.open[at];
            at += 1;
            let mut name: Vec<u16> = self.found[c].own[..i].iter().map(|o| o.act).collect();
            name.push(a);
            if self.tried.insert(name) {
                list.push((c, i, a));
            }
        }
        self.open.drain(..at);
        list
    }
}

/// The best course through the rest of the last round for seat `me`, who is to
/// move. `first`: what the first decision may be, if not everything legal;
/// `old`: what was planned before.
pub fn course(net: Eval, st: &State, me: usize, first: &[u16], old: &[Step], how: Effort, enough: Enough, rng: &mut Rng) -> Option<Course> {
    let mut pool = Pool { me, rare: how.rare, found: vec![], open: vec![], tried: HashSet::new(), ends: HashSet::new() };
    let mut starts = vec![(st.clone(), vec![])];
    if !old.is_empty() {
        starts.push((st.clone(), old.to_vec()));
    }
    for l in play_out(net, me, first, starts, true, false, &|| false, rng)? {
        pool.add(l, 0);
    }
    for _ in 0..how.rounds {
        let list = pool.pick(how.each);
        let starts = list.iter().map(|&(c, i, a)| {
            let own = &pool.found[c].own;
            let mut st = own[i].st.clone();
            st.apply(a as usize);
            (st, own[i + 1..].iter().map(|o| (o.kind, o.act)).collect())
        });
        let starts: Vec<_> = starts.collect();
        if starts.is_empty() || enough() {
            break;
        }
        let Some(lines) = play_out(net, me, &[], starts, true, false, enough, rng) else { break };
        for (mut l, (c, i, a)) in lines.into_iter().zip(list) {
            let from = &pool.found[c];
            let o = &from.own[i];
            let mut own = from.own[..i].to_vec();
            own.push(Own { act: a, rest: vec![], ..o.clone() });
            let mut all = from.all[..o.at].to_vec();
            all.push((me as u8, o.kind, a));
            l.own.iter_mut().for_each(|x| x.at += all.len());
            own.append(&mut l.own);
            all.append(&mut l.all);
            pool.add(Line { own, all, ..l }, i + 1);
        }
    }
    let mut order: Vec<usize> = (0..pool.found.len()).collect();
    order.sort_by(|&a, &b| pool.found[b].worth.total_cmp(&pool.found[a].worth));
    let steps = |i: usize| pool.found[i].own.iter().map(|o| (o.kind, o.act)).collect::<Vec<Step>>();
    let mut best = order[0];
    // the best course of each of the best first moves
    let mut firsts: Vec<usize> = Vec::new();
    for &i in &order {
        let new = pool.found[i].own.first().is_some_and(|o| !firsts.iter().any(|&f| pool.found[f].own[0].act == o.act));
        if new && firsts.len() < FIRSTS && pool.found[i].worth > pool.found[best].worth - CLOSE {
            firsts.push(i);
        }
    }
    let act = |i: usize| pool.found[i].own[0].act;
    let mut ways: Vec<Way> = firsts.iter().map(|&i| Way::of(act(i), me, &[&pool.found[i].end])).collect();
    if how.check > 0 && firsts.len() > 1 {
        let starts = firsts.iter().flat_map(|&f| (0..how.check).map(move |_| f)).map(|f| (st.clone(), steps(f))).collect();
        if let Some(ends) = play_out(net, me, first, starts, false, true, &|| false, rng) {
            let of = |i: usize| ends[i * how.check..(i + 1) * how.check].iter().map(|l| &l.st).collect::<Vec<_>>();
            let score: Vec<f32> = (0..firsts.len()).map(|i| of(i).iter().map(|s| worth(s, me)).sum()).collect();
            let i = (0..firsts.len()).max_by(|&a, &b| score[a].total_cmp(&score[b])).unwrap();
            best = firsts[i];
            ways = (0..firsts.len()).map(|i| Way::of(act(firsts[i]), me, &of(i))).collect();
            ways.swap(0, i);
        }
    }
    let steps = steps(best);
    let f = pool.found.swap_remove(best);
    Some(Course { steps, points: f.end.p[me].vp as f32, line: f.all, ways })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::Gpu;
    use crate::think::evaluate;

    /// A course can be played as it is, comes to the points it promises, and
    /// is no worse than what the network would do; a restriction of the first
    /// decision holds.
    #[test]
    fn courses_keep_their_promise() {
        let gpu = Gpu::dummy(32, 2);
        let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| evaluate(&gpu, n, row, seen);
        let mut legal = Vec::new();
        for g in 0..6u64 {
            let mut rng = Rng::new(g);
            let players = 2 + g as usize % 4;
            let map = if players == 2 { 1 } else { 0 };
            let mut st = State::from_setup(&Setup::random(Config { players: players as u8, draft: 0, map, exp: 0 }, &mut rng));
            loop {
                st.legal(&mut legal);
                if st.round == 6 && st.top().kind == T_MAIN && legal.len() > 3 {
                    break;
                }
                st.apply(legal[rng.below(legal.len())] as usize);
            }
            let me = st.to_move();
            let only = [legal[legal.len() - 1], legal[1]];
            for first in [&[][..], &only] {
                let how = Effort { each: 16, rounds: 3, check: 2, rare: 0.02 };
                let greedy = play_out(&mut net, me, first, vec![(st.clone(), vec![])], false, false, &|| false, &mut rng).unwrap();
                let c = course(&mut net, &st, me, first, &[], how, &|| false, &mut rng).unwrap();
                assert!(first.is_empty() || first.contains(&c.line[0].2));
                let (mut s, mut at) = (st.clone(), 0);
                for &(q, kind, a) in &c.line {
                    s.legal(&mut legal);
                    assert!(legal.contains(&a) && s.to_move() == q as usize && s.top().kind == kind);
                    if at < c.steps.len() && q as usize == me && c.steps[at] == (kind, a) {
                        at += 1;
                    }
                    s.apply(a as usize);
                }
                assert!(s.over() && at == c.steps.len());
                assert_eq!(s.p[me].vp as f32, c.points);
                assert!(c.ways.len() > 1 || worth(&s, me) >= worth(&greedy[0].st, me));
                assert_eq!(c.ways[0].act, c.steps[0].1);
            }
        }
    }
}
