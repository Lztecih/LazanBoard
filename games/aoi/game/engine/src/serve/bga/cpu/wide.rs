//! AOI 2 layers. The order of calls consuming weights matches gpu.m and
//! Net2.folded. Action tensors are channel-major; player tensors are row-major.
use super::{matmul, relu, Layers};
use crate::acts::{MOVES, SHOWN};
use crate::encode::VALUE_OUT;
use crate::net::{Arch, PER_SEAT, PER_SEAT_X};
use crate::relate::FIRST;
use crate::state::MAXP;

pub(super) fn add(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Add the shared context of a position to all its players.
pub(super) fn share(players: &mut [f32], context: &[f32], width: usize) {
    for (group, bias) in players.chunks_exact_mut(MAXP * width).zip(context.chunks_exact(width)) {
        for row in group.chunks_exact_mut(width) {
            add(row, bias);
        }
    }
}

impl Layers<'_> {
    /// A linear map over any number of rows, including a row for each player.
    pub(super) fn linear(&mut self, x: &[f32], k: usize, n: usize, bias: bool) -> Vec<f32> {
        let mut y = vec![0.; x.len() / k * n];
        matmul(x, self.take(k * n), &mut y, k);
        if bias {
            let b = self.take(n);
            for row in y.chunks_exact_mut(n) {
                add(row, b);
            }
        }
        y
    }

    // 1x1 convolution on a row of actions. The two training indices at the
    // end of an input row are excluded before the first convolution.
    pub(super) fn conv_moves(&mut self, x: &[f32], k: usize, n: usize, bias: bool) -> Vec<f32> {
        let w = self.take(k * n);
        let b = bias.then(|| self.take(n));
        let mut y = vec![0.; self.rows * n * MOVES];
        for (row, dst) in x.chunks_exact(k * MOVES).zip(y.chunks_exact_mut(n * MOVES)) {
            matmul(w, row, dst, k);
            if let Some(bias) = b {
                for (plane, offset) in dst.chunks_exact_mut(MOVES).zip(bias) {
                    for a in plane {
                        *a += offset;
                    }
                }
            }
        }
        y
    }

    pub(super) fn actions(&mut self, arch: Arch, x: &[f32], trunk: &mut [f32]) -> Vec<f32> {
        let d = arch.acts as usize;
        let actions = self.conv_moves(x, SHOWN, d, false);
        if arch.pool > 0 {
            let mut pooled = vec![0.; self.rows * 2 * d];
            for (row, out) in actions.chunks_exact(d * MOVES).zip(pooled.chunks_exact_mut(2 * d)) {
                for (i, plane) in row.chunks_exact(MOVES).enumerate() {
                    out[i] = plane.iter().copied().fold(0., f32::max);
                    out[d + i] = 0.05 * plane.iter().map(|a| a.max(0.)).sum::<f32>();
                }
            }
            add(trunk, &self.linear(&pooled, 2 * d, arch.width as usize, false));
        }
        actions
    }

    pub(super) fn score_moves(&mut self, arch: Arch, mut h: Vec<f32>, trunk: &[f32]) -> Vec<f32> {
        let d = arch.acts as usize;
        let ctx = self.dense(trunk, d);
        let gate = (arch.gate > 0).then(|| self.dense(trunk, d));
        for (i, plane) in h.chunks_exact_mut(MOVES).enumerate() {
            let scale = gate.as_ref().map_or(1., |g| g[i]);
            for x in plane {
                *x = (*x + ctx[i]).max(0.) * scale;
            }
        }
        let mut mid = self.conv_moves(&h, d, d, true);
        relu(&mut mid);
        add(&mut h, &mid);
        self.conv_moves(&h, d, 1, true)
    }

    pub(super) fn players(&mut self, arch: Arch, flat: &[f32], trunk: &mut [f32]) -> Vec<f32> {
        let d = arch.seats as usize;
        let shared = FIRST - MAXP * PER_SEAT;
        let mut own = Vec::with_capacity(self.rows * MAXP * (PER_SEAT + PER_SEAT_X));
        let mut common = Vec::with_capacity(self.rows * shared);
        for row in flat.chunks_exact(arch.flat as usize) {
            for seat in 0..MAXP {
                own.extend_from_slice(&row[seat * PER_SEAT..][..PER_SEAT]);
                own.extend_from_slice(&row[FIRST + seat * PER_SEAT_X..][..PER_SEAT_X]);
            }
            common.extend_from_slice(&row[MAXP * PER_SEAT..FIRST]);
        }
        let mut enter = self.linear(&own, PER_SEAT + PER_SEAT_X, 2 * d, false);
        share(&mut enter, &self.linear(&common, shared, 2 * d, false), 2 * d);
        let place = self.take(MAXP * 2 * d);
        for group in enter.chunks_exact_mut(MAXP * 2 * d) {
            add(group, place);
        }
        relu(&mut enter);
        let mut each = self.linear(&enter, 2 * d, d, true);
        relu(&mut each);
        for _ in 0..arch.seat_layers {
            let mut y = self.linear(&each, d, 2 * d, false);
            let mut sums = vec![0.; self.rows * d];
            for (group, sum) in each.chunks_exact(MAXP * d).zip(sums.chunks_exact_mut(d)) {
                for seat in group.chunks_exact(d) {
                    add(sum, seat);
                }
            }
            share(&mut y, &self.dense(&sums, 2 * d), 2 * d);
            relu(&mut y);
            add(&mut each, &self.linear(&y, 2 * d, d, true));
        }
        add(trunk, &self.linear(&each, MAXP * d, arch.width as usize, false));
        each
    }

    pub(super) fn player_values(&mut self, arch: Arch, each: &[f32], trunk: &[f32], value: &mut [f32]) {
        const OWN: usize = 128;
        const TARGETS: usize = VALUE_OUT / MAXP;
        let context = self.dense(trunk, OWN);
        let mut h = self.linear(each, arch.seats as usize, OWN, true);
        share(&mut h, &context, OWN);
        relu(&mut h);
        let extra = self.linear(&h, OWN, TARGETS, true);
        for (row, dst) in extra.chunks_exact(VALUE_OUT).zip(value.chunks_exact_mut(VALUE_OUT)) {
            // The search reads win[all seats], place[all seats], points[all seats].
            for (i, x) in row.iter().enumerate() {
                dst[i % TARGETS * MAXP + i / TARGETS] += x;
            }
        }
    }
}
