//! Last-round adviser matching aoi/terminal_hybrid.py, with optional width eight.
//! Only the first decision uses the Go policy. Every continuation, for all
//! players, uses the frozen base policy and the actual rule-engine transitions.
//! The line is a prediction, never an instruction to submit any game action.

use crate::encode::{encode, policy_index, NIN, NPOLICY};
use crate::net::NOUT;
use crate::state::{State, T_MAIN};

const WIDTH: usize = 4;
const MAX_STEPS: usize = 4096;

#[derive(Debug)]
pub struct Choice {
    pub id: u16,
    /// First candidate under the root policy, before simulating.
    pub greedy: u16,
    pub vp: i32,
    /// Projected terminal scores, indexed by absolute seat.
    pub scores: Vec<i32>,
    /// In policy order: root ID, all scores by seat, acting player's
    /// endgame breakdown [area, science, leftover resources].
    pub projections: Vec<(u16, Vec<i32>, [i32; 3])>,
    pub width: usize,
    /// Number of non-forced positions evaluated after the root.
    pub evals: usize,
    /// All decisions in the winning line, including forced and opposing moves.
    pub line: Vec<u16>,
    /// Just the acting seat's decisions, including the root and forced moves.
    pub steps: Vec<(u8, u16)>,
}

/// Stable masked descending argsort in policy-column order, as in training.
/// `allowed` must be explicit: an empty list never lifts a BGA restriction.
pub fn ranked(st: &State, allowed: &[u16], logits: &[f32]) -> Vec<u16> {
    let mut legal = Vec::new();
    if st.over() || allowed.is_empty() || logits.len() < NPOLICY {
        return legal;
    }
    st.legal(&mut legal);
    legal.retain(|id| allowed.contains(id));
    let column = |&a: &u16| policy_index(a as usize);
    if legal.iter().any(|a| !logits[column(a)].is_finite()) {
        return Vec::new();
    }
    legal.sort_unstable_by(|a, b| {
        let (i, j) = (column(a), column(b));
        logits[j].partial_cmp(&logits[i]).unwrap().then(i.cmp(&j))
    });
    legal.dedup();
    legal
}

fn greedy(legal: &[u16], logits: &[f32]) -> Option<u16> {
    let (mut best, mut top, mut col) = (None, f32::NEG_INFINITY, usize::MAX);
    for &id in legal {
        let j = policy_index(id as usize);
        let score = logits[j];
        if !score.is_finite() {
            return None;
        }
        if score > top || (score == top && j < col) {
            (best, top, col) = (Some(id), score, j);
        }
    }
    best
}

/// Maximize winning share, then minimize average rank, then maximize
/// margin over opponents and own VP. 60 is divisible by each possible
/// tie size. The margin's denominator is constant across branches.
fn key(scores: &[i32], actor: usize) -> (i32, i32, i32, i32) {
    let vp = scores[actor];
    let ties = scores.iter().filter(|&&p| p == vp).count() as i32;
    let higher = scores.iter().filter(|&&p| p > vp).count() as i32;
    let share = if higher == 0 { 60 / ties } else { 0 };
    let margin = scores.len() as i32 * vp - scores.iter().sum::<i32>();
    (share, -(2 * higher + ties), margin, vp)
}

struct Branch {
    state: State,
    legal: Vec<u16>,
    line: Vec<u16>,
    steps: Vec<(u8, u16)>,
}

impl Branch {
    fn play(&mut self, actor: usize, id: u16) {
        if self.state.to_move() == actor {
            self.steps.push((self.state.top().kind, id));
        }
        self.line.push(id);
        self.state.apply(id as usize);
    }
}

pub fn choose(
    st: &State,
    allowed: &[u16],
    logits: &[f32],
    eval: impl FnMut(&[u16]) -> Vec<f32>,
    stop: impl FnMut() -> bool,
) -> Option<Choice> {
    choose_width(st, allowed, logits, WIDTH, eval, stop)
}

/// `eval` receives up to eight packed FP16 input rows and returns one FP32 row of
/// NPOLICY or NOUT floats per state, in order. All branches must reach the
/// terminal state. Cancellation, bad data or a deadline returns None so the
/// caller keeps a legal preview instead of favoring the shortest rollout.
pub fn choose_width(
    st: &State,
    allowed: &[u16],
    logits: &[f32],
    max_width: usize,
    mut eval: impl FnMut(&[u16]) -> Vec<f32>,
    mut stop: impl FnMut() -> bool,
) -> Option<Choice> {
    if !matches!(max_width, 4 | 8) || st.over() || st.round != 6 || st.top().kind != T_MAIN || stop() {
        return None;
    }
    let actor = st.to_move();
    let candidates = ranked(st, allowed, logits);
    let first = *candidates.first()?;
    let mut branches = Vec::with_capacity(max_width);
    for &id in candidates.iter().take(max_width) {
        let mut b = Branch {
            state: st.clone(),
            legal: Vec::new(),
            line: Vec::new(),
            steps: Vec::new(),
        };
        b.play(actor, id);
        branches.push(b);
    }
    let width = branches.len();
    let mut input = vec![0; width * NIN];
    let mut active = Vec::with_capacity(width);
    let mut evals = 0;
    loop {
        active.clear();
        for (i, b) in branches.iter_mut().enumerate() {
            while !b.state.over() {
                if b.line.len() >= MAX_STEPS || stop() {
                    return None;
                }
                b.state.legal(&mut b.legal);
                match b.legal.len() {
                    0 => return None,
                    1 => b.play(actor, b.legal[0]),
                    _ => {
                        let start = active.len() * NIN;
                        encode(&b.state, &mut input[start..start + NIN]);
                        active.push(i);
                        break;
                    }
                }
            }
        }
        if active.is_empty() {
            break;
        }
        let rows = active.len();
        let out = eval(&input[..rows * NIN]);
        let stride = out.len() / rows;
        if stop() || !matches!(stride, NPOLICY | NOUT) || out.len() != stride * rows {
            return None;
        }
        evals += rows;
        for (&i, row) in active.iter().zip(out.chunks_exact(stride)) {
            let b = &mut branches[i];
            b.play(actor, greedy(&b.legal, row)?);
        }
    }
    if stop() {
        return None;
    }
    let projections: Vec<_> = branches
        .iter()
        .map(|b| {
            let scores: Vec<_> = b.state.p[..st.n()].iter().map(|p| p.vp as i32).collect();
            (b.line[0], scores, b.state.final_parts[actor].map(i32::from))
        })
        .collect();
    // Earlier candidate wins an exact tie.
    let winner = (0..width).max_by_key(|&i| (key(&projections[i].1, actor), std::cmp::Reverse(i)))?;
    let b = branches.swap_remove(winner);
    let scores = projections[winner].1.clone();
    Some(Choice {
        id: b.line[0],
        greedy: first,
        vp: scores[actor],
        scores,
        projections,
        width,
        evals,
        line: b.line,
        steps: b.steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heur::{Heuristic, Weights};
    use crate::rng::Rng;
    use crate::state::{Config, DRAFT_REVERSE};

    fn last_round(players: u8) -> State {
        let mut rng = Rng::new(500 + players as u64);
        let cfg = Config {
            players,
            draft: DRAFT_REVERSE,
            map: (players == 2) as u8,
            exp: 0,
        };
        let mut st = State::new(cfg, &mut rng);
        let mut bot = Heuristic::new(Weights::default(), 60, 0.);
        let mut legal = Vec::new();
        while !st.over() {
            st.legal(&mut legal);
            if st.round == 6 && st.top().kind == T_MAIN && legal.len() > WIDTH {
                return st;
            }
            let id = if legal.len() == 1 {
                legal[0] as usize
            } else {
                bot.choose(&st, &legal, &mut rng)
            };
            st.apply(id);
        }
        panic!("fixture had no last-round choice");
    }

    #[test]
    fn share_rank_margin_then_own_points() {
        assert!(key(&[90, 89, 80], 0) > key(&[120, 120, 60], 0));
        assert!(key(&[90, 90, 80], 0) > key(&[120, 120, 120], 0));
        assert!(key(&[76, 77, 75], 0) > key(&[99, 100, 99], 0));
        assert!(key(&[110, 80], 0) > key(&[151, 140], 0));
        assert!(key(&[120, 130], 1) > key(&[90, 100], 1));
    }

    #[test]
    fn restrictions_cancellation_and_invalid_output() {
        let st = last_round(2);
        let mut legal = Vec::new();
        st.legal(&mut legal);
        let mut pi = vec![0.; NPOLICY];
        pi[policy_index(legal[0] as usize)] = 4.;
        let subset = [legal[2], legal[1], u16::MAX, legal[1]];
        let mut expected = vec![legal[1], legal[2]];
        expected.sort_by_key(|&id| policy_index(id as usize));
        assert_eq!(ranked(&st, &subset, &pi), expected);
        assert!(ranked(&st, &[], &pi).is_empty());
        assert!(choose(&st, &legal, &pi, |_| panic!(), || true).is_none());
        assert!(choose(&st, &legal, &pi, |_| vec![], || false).is_none());
        assert!(choose(&st, &legal, &pi, |x| vec![f32::NAN; x.len() / NIN * NOUT], || false).is_none());
        let called = std::cell::Cell::new(false);
        assert!(choose(
            &st,
            &legal,
            &pi,
            |x| {
                called.set(true);
                vec![0.; x.len() / NIN * NOUT]
            },
            || called.get()
        )
        .is_none());
        assert!(called.get());
        let mut early = st.clone();
        early.round = 5;
        assert!(choose(&early, &legal, &pi, |_| panic!(), || false).is_none());
        pi[policy_index(legal[1] as usize)] = f32::NAN;
        assert!(ranked(&st, &subset, &pi).is_empty());
    }

    #[test]
    fn batched_choices_match_independent_serial_play_for_every_seat_count() {
        // Different continuation logits per row expose row-order mistakes as
        // the shortest branches disappear and the active batch contracts.
        fn policy(x: &[u16]) -> Vec<f32> {
            let hash = x.iter().fold(7u32, |h, &v| h.rotate_left(5) ^ u32::from(v));
            (0..NOUT).map(|i| ((i as u32 ^ hash) % 137) as f32).collect()
        }
        for players in 2..=5 {
            let root = last_round(players);
            let actor = root.to_move();
            let mut legal = Vec::new();
            root.legal(&mut legal);
            let pi: Vec<f32> = (0..NPOLICY).map(|i| (i % 11) as f32).collect();
            let mut allowed = legal[1..].to_vec();
            allowed.sort_by_key(|&a| {
                let j = policy_index(a as usize);
                (-(pi[j] as i32), j)
            });
            let count = if players == 2 { 1 } else { WIDTH };
            allowed.truncate(if count == 1 { 1 } else { allowed.len() });
            let got = choose(
                &root,
                &allowed,
                &pi,
                |x| {
                    assert_eq!(x.len() % NIN, 0);
                    assert!((1..=WIDTH).contains(&(x.len() / NIN)));
                    x.chunks_exact(NIN).flat_map(policy).collect()
                },
                || false,
            )
            .unwrap();
            assert_eq!(got.width, count);
            assert_eq!(got.greedy, allowed[0]);
            let mut best = None;
            let mut evals = 0;
            let mut x = vec![0; NIN];
            assert_eq!(got.projections.len(), count);
            for (i, &id) in allowed.iter().take(WIDTH).enumerate() {
                let mut st = root.clone();
                st.apply(id as usize);
                let mut line = vec![id];
                let mut steps = vec![(T_MAIN, id)];
                while !st.over() {
                    st.legal(&mut legal);
                    if legal.len() > 1 {
                        encode(&st, &mut x);
                        let scores = policy(&x);
                        legal.sort_by_key(|&a| {
                            let j = policy_index(a as usize);
                            (-(scores[j] as i32), j)
                        });
                        evals += 1;
                    }
                    let a = legal[0];
                    line.push(a);
                    if st.to_move() == actor {
                        steps.push((st.top().kind, a));
                    }
                    st.apply(a as usize);
                }
                let scores: Vec<_> = st.p[..st.n()].iter().map(|p| p.vp as i32).collect();
                assert_eq!(
                    got.projections[i],
                    (id, scores.clone(), st.final_parts[actor].map(i32::from))
                );
                let k = key(&scores, actor);
                if best.as_ref().is_none_or(|(prev, _, _, _)| k > *prev) {
                    best = Some((k, line, steps, scores));
                }
            }
            let (_, line, steps, scores) = best.unwrap();
            assert_eq!(got.line, line);
            assert_eq!(got.steps, steps);
            assert_eq!(got.id, line[0]);
            assert_eq!(got.scores, scores);
            assert_eq!(got.vp, scores[actor]);
            assert_eq!(got.evals, evals);
        }
    }
}
