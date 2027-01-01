//! The network of aoi/model3.py behind the hex tower: a row of numbers for each
//! player, the same layers for all of them. The order in which weights are
//! taken is that of `Net3.folded` and of `rows` in gpu.m.
use super::wide::{add, share};
use super::{add_channels, matmul, relu, Layers};
use crate::acts::{MOVES, SHOWN};
use crate::encode::{CELLS, GW, NGLOBAL, VALUE_OUT};
use crate::hex::ROWS;
use crate::net::{Arch, MASKS, PER_SEAT, PER_SEAT_X};
use crate::relate::FIRST;
use crate::state::{MAXP, PLANES};

// Planes that a player sees the map by: empty home land of the one who decides,
// land one spade away from it, the same two for each of the others, buildings,
// neutral ones, hexes in reach. And the rounds left among the shared numbers.
const HOME: usize = 4;
const NEAR: usize = 5;
const OTHERS: usize = 8;
const BUILT: usize = 16;
const NEUTRAL: usize = 28;
const REACH: usize = 31;
const LEFT: usize = 23;
const OWN: usize = PER_SEAT + PER_SEAT_X;
const TOLD: usize = VALUE_OUT / MAXP;

/// The map as each player sees it, a row for each of them: sums of the planes,
/// of what the tower found and of what is beside a hex, over four parts of the
/// map. As `View` in aoi/model3.py.
fn view(p: &[f32], h: &[f32], out: &mut Vec<f32>) {
    let plane = |i: usize| &p[i * CELLS..][..CELLS];
    let (planes, channels) = (p.len() / CELLS, h.len() / CELLS);
    let all = planes + channels;
    let mut taken = plane(NEUTRAL).to_vec();
    let mut reached = vec![0.; CELLS];
    let mut beside = vec![0.; MAXP * CELLS];
    for i in 0..MAXP {
        add(&mut taken, plane(BUILT + i));
        add(&mut reached, plane(REACH + i));
        for r in 0..ROWS {
            for x in 0..GW {
                for (dr, dx) in [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)] {
                    let (a, b) = (r as i32 + dr, x as i32 + dx);
                    if (0..ROWS as i32).contains(&a) && (0..GW as i32).contains(&b) {
                        beside[(i * ROWS + r) * GW + x] += plane(BUILT + i)[a as usize * GW + b as usize];
                    }
                }
            }
        }
    }
    // the planes and the tower, turned: a row for each hex
    let mut turned = vec![0.; all * CELLS];
    for (n, x) in p.chunks_exact(CELLS).chain(h.chunks_exact(CELLS)).enumerate() {
        for (cell, v) in x.iter().enumerate() {
            turned[cell * all + n] = *v;
        }
    }
    let mut sums = vec![0.; MASKS * all];
    for i in 0..MAXP {
        let mut masks = vec![0.; MASKS * CELLS];
        let (mut his, mut count) = ([0f32; 3 * MASKS], [0f32; MASKS]);
        for c in 0..CELLS {
            let free = 1. - taken[c].min(1.);
            let (home, near) = match i {
                0 => (plane(HOME)[c] * free, plane(NEAR)[c] * free),
                _ => (plane(OTHERS + 2 * i - 2)[c], plane(OTHERS + 2 * i - 1)[c]),
            };
            let (built, reach) = (plane(BUILT + i)[c], plane(REACH + i)[c]);
            let rivals = reached[c] - reach;
            let also = rivals.min(1.);
            let own = beside[i * CELLS + c];
            let others = (0..MAXP).map(|k| beside[k * CELLS + c]).sum::<f32>() - own;
            for (k, m) in [built * 0.2, reach * 0.1, reach * home * 0.3, home * also * 0.3].into_iter().enumerate() {
                masks[k * CELLS + c] = m;
                for (j, x) in [own, others, rivals].into_iter().enumerate() {
                    his[k * 3 + j] += m * x;
                }
            }
            for (k, x) in [reach * home, reach * near, reach * home * also, reach * near * also].into_iter().enumerate() {
                count[k] += 0.2 * x;
            }
        }
        matmul(&masks, &turned, &mut sums, CELLS);
        out.extend_from_slice(&sums);
        out.extend_from_slice(&his);
        out.extend_from_slice(&count);
    }
}

impl Layers<'_> {
    /// The answers. `tower`: what the hex tower found, `cells`: a few channels
    /// of it as numbers, `moves`: the legal actions side by side.
    pub(super) fn rows(&mut self, arch: Arch, board: &[f32], flat: &[f32], moves: &[f32], mut tower: Vec<f32>, cells: &[f32]) -> Vec<f32> {
        let (d, w, c) = (arch.acts as usize, arch.width as usize, arch.channels as usize);
        let (shared, legal_at) = (FIRST - MAXP * PER_SEAT, FIRST + MAXP * PER_SEAT_X);
        let legal = arch.flat as usize - legal_at;
        let (mut own, mut table, mut now) = (Vec::new(), Vec::new(), Vec::new());
        for (row, cells) in flat.chunks_exact(arch.flat as usize).zip(cells.chunks_exact(arch.squeeze as usize * CELLS)) {
            for seat in 0..MAXP {
                own.extend_from_slice(&row[seat * PER_SEAT..][..PER_SEAT]);
                own.extend_from_slice(&row[FIRST + seat * PER_SEAT_X..][..PER_SEAT_X]);
            }
            table.extend_from_slice(&row[MAXP * PER_SEAT..FIRST]);
            now.extend_from_slice(&row[legal_at..]);
            now.extend_from_slice(cells);
        }
        let there: Vec<f32> = own.chunks_exact(OWN).map(|x| x[0]).collect();
        let empty = |t: &mut [f32]| {
            for (row, x) in t.chunks_exact_mut(w).zip(&there) {
                row.iter_mut().for_each(|v| *v = v.max(0.) * x);
            }
        };
        // the actions, and what the player who decides gets from them
        let e = self.conv_moves(moves, SHOWN, d, false);
        let mut found = vec![0.; self.rows * 2 * d];
        for (row, out) in e.chunks_exact(d * MOVES).zip(found.chunks_exact_mut(2 * d)) {
            for (i, plane) in row.chunks_exact(MOVES).enumerate() {
                out[i] = plane.iter().copied().fold(0., f32::max);
                out[d + i] = 0.05 * plane.iter().map(|a| a.max(0.)).sum::<f32>();
            }
        }
        let mut decider = self.linear(&found, 2 * d, w, false);
        add(&mut decider, &self.linear(&now, legal + arch.squeeze as usize * CELLS, w, false));
        // the players
        let mut t = self.linear(&own, OWN, w, false);
        share(&mut t, &self.linear(&table, shared, w, false), w);
        for (group, x) in t.chunks_exact_mut(MAXP * w).zip(decider.chunks_exact(w)) {
            add(&mut group[..w], x);
        }
        let seen = MASKS * (arch.planes as usize + 3 + c + 1);
        let mut map = Vec::with_capacity(self.rows * MAXP * seen);
        for (p, h) in board.chunks_exact(arch.planes as usize * CELLS).zip(tower.chunks_exact(c * CELLS)) {
            view(p, h, &mut map);
        }
        let mut eye = self.linear(&map, seen, arch.seats as usize, true);
        relu(&mut eye);
        add(&mut t, &self.linear(&eye, arch.seats as usize, w, false));
        let seat = self.take(MAXP * w);
        for group in t.chunks_exact_mut(MAXP * w) {
            add(group, seat);
        }
        empty(&mut t);
        for _ in 0..arch.layers {
            let mut y = self.linear(&t, w, w, false);
            let mut over = vec![0.; self.rows * 2 * w];
            for (group, out) in t.chunks_exact(MAXP * w).zip(over.chunks_exact_mut(2 * w)) {
                let (sum, most) = out.split_at_mut(w);
                most.copy_from_slice(&group[..w]);
                for row in group.chunks_exact(w) {
                    add(sum, row);
                    for (m, x) in most.iter_mut().zip(row) {
                        *m = m.max(*x);
                    }
                }
            }
            share(&mut y, &self.dense(&over, w), w);
            empty(&mut y);
            add(&mut t, &y);
        }
        // moves from the row of the player who decides, the forecast of a player from his own
        let me: Vec<f32> = t.chunks_exact(MAXP * w).flat_map(|x| &x[..w]).copied().collect();
        add_channels(&mut tower, &self.dense(&me, c), true);
        let hexes = self.conv(&tower, PLANES, 1);
        let global = self.dense(&me, NGLOBAL);
        let mut far = self.linear(&t, w, arch.seat_layers as usize, true);
        relu(&mut far);
        let mut fate = self.linear(&far, arch.seat_layers as usize, TOLD, true);
        let mut plain = Vec::with_capacity(2 * own.len());
        for (i, x) in own.chunks_exact(OWN).enumerate() {
            let left = table[i / MAXP * shared + LEFT];
            plain.extend_from_slice(x);
            plain.extend(x.iter().map(|v| v * left));
        }
        add(&mut fate, &self.linear(&plain, 2 * OWN, TOLD, true));
        let scores = self.score_moves(arch, e, &me);
        let mut out = Vec::with_capacity(self.rows * arch.out());
        for i in 0..self.rows {
            out.extend_from_slice(&hexes[i * PLANES * CELLS..][..PLANES * CELLS]);
            out.extend_from_slice(&global[i * NGLOBAL..][..NGLOBAL]);
            // the search reads win[all players], place[all players], points[all players]
            out.extend((0..VALUE_OUT).map(|k| fate[(i * MAXP + k % MAXP) * TOLD + k / MAXP]));
            out.extend_from_slice(&scores[i * MOVES..][..MOVES]);
        }
        out
    }
}
