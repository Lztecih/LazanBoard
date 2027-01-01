//! One search with a time limit, for real play: how long to think, and how to
//! keep the network busy with a single tree.

use crate::mcts::Search;
use crate::net::Gpu;
use crate::play::Gate;
use crate::rng::Rng;
use std::collections::VecDeque;
use std::time::Instant;

/// Run `n` rows through the network, see `late::Eval`.
pub fn evaluate(gpu: &Gpu, n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])) {
    let mut sent: VecDeque<(usize, usize, usize)> = VecDeque::new();
    let (mut from, mut lane) = (0, 0);
    loop {
        while from < n && sent.len() < gpu.lanes {
            let rows = (n - from).min(gpu.batch);
            gpu.fill(lane, rows, &|i, x| row(from + i, x));
            gpu.submit(lane, rows);
            sent.push_back((lane, from, rows));
            from += rows;
            lane = (lane + 1) % gpu.lanes;
        }
        let Some((l, first, rows)) = sent.pop_front() else { return };
        gpu.wait(l);
        for i in 0..rows {
            seen(first + i, gpu.output(l, i));
        }
    }
}

/// Positions a search may hold (about 2 KB each) before it stops early.
pub const MOST: usize = 1_000_000;

/// An action that leads by so many points after a fifth of the time is played
/// without further thought, if so many simulations have been done by then: after
/// 4,000 of 20,000 nothing was lost by it in 144 positions of the draft, the
/// first buildings and the rounds, after 2,000 .2 points in the draft
/// (examples/early.rs).
const CLEAR: f32 = 3.0;
const SURELY: usize = 6_000;

/// A choice is close while the best two are less than this many points apart.
const CLOSE: f32 = 0.7;

/// Simulations through the same candidate that may wait for the network at any
/// time. The next one has to choose its way without knowing what they find: a
/// search of 20,000 with up to 128 at once chose moves 0.1 points worse than one
/// of 14,000 with 4. What is left of a batch is filled by looking ahead.
const EACH: usize = 8;

/// Rows per batch: smaller ones are back sooner.
const ROWS: usize = 64;

/// Run the simulations of the search that `tree` has begun, or as many as
/// `more` allows: it is told the number started so far, and may change the
/// total with `stretch`. As soon as the network has the leaves of one batch
/// the next ones are collected, so neither side waits for the other.
fn run(gpu: &Gpu, tree: &mut Search, rng: &mut Rng, mut more: impl FnMut(&mut Search)) {
    let mut sent: VecDeque<(usize, usize)> = VecDeque::new();
    let mut lane = 0;
    loop {
        while sent.len() < gpu.lanes {
            let leaves = tree.wave(gpu.batch.min(ROWS), EACH, rng);
            if leaves.is_empty() {
                break;
            }
            gpu.fill(lane, leaves.len(), &|i, x| tree.write_input(leaves[i], x));
            gpu.submit(lane, leaves.len());
            sent.push_back((lane, leaves.len()));
            lane = (lane + 1) % gpu.lanes;
        }
        let Some((l, rows)) = sent.pop_front() else { break };
        gpu.wait(l);
        tree.land((0..rows).map(|i| gpu.output(l, i)));
        more(tree);
    }
}

/// Search for up to `limit` seconds, and up to `patience` times as long while the
/// choice is close: by then only the best two are left, so all of the additional
/// time goes into telling them apart. `rate` is the number of simulations per
/// second to expect at first, and what was reached in the end. `seen` is called
/// after every batch, may have a look at what has been found so far, and says
/// whether to go on.
pub fn search_for(
    gpu: &Gpu,
    gate: &Option<Gate>,
    tree: &mut Search,
    limit: f32,
    patience: f32,
    rate: &mut f32,
    rng: &mut Rng,
    mut seen: impl FnMut(&mut Search) -> bool,
) {
    let begun = Instant::now();
    // few options need less, and so does a position the last search has seen
    let limit = limit * (tree.root().edges.len() as f32 / 8.0).clamp(0.3, 1.0);
    let kept = tree.root().visits as f32 / (*rate * limit);
    let limit = limit * (1.0 - kept).max(0.3);
    let mut until = limit;
    tree.stretch((*rate * limit) as usize);
    if let Some(g) = gate {
        g.hold(150);
    }
    tree.look_ahead();
    run(gpu, tree, rng, |tree| {
        if let Some(g) = gate {
            g.hold(150);
        }
        let (t, done) = (begun.elapsed().as_secs_f32(), tree.done());
        if t > 0.1 * limit {
            *rate = (done as f32 / t).max(100.0);
        }
        let lead = tree.lead();
        if t >= limit && lead < CLOSE {
            until = until.max(patience * limit);
        }
        // what a plan promises is no reason to stop thinking about the others
        let clear = if t < limit { t > 0.2 * limit && lead > CLEAR && done > SURELY && tree.p.wish.is_none() } else { lead >= CLOSE };
        let end = !seen(tree) || t >= until || clear || tree.nodes.len() > MOST;
        let more = if end { 0.0 } else { *rate * (until - t) };
        tree.stretch(done + more as usize);
    });
}
