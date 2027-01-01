//! Local fallback for processes without a Metal device. Same exported network
//! as gpu.m, FP32 via Accelerate, rounded to the existing FP16 search I/O.
mod rows;
mod wide;
use crate::acts::{MOVES, SHOWN};
use crate::encode::{half, unhalf, CELLS, GW, NGLOBAL, NIN};
use crate::hex::ROWS;
use crate::mcts::Search;
use crate::net::{Weights, NOUT, VALUE_OUT};
use crate::rng::Rng;
use crate::state::PLANES;

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

pub(crate) fn matmul(a: &[f32], b: &[f32], out: &mut [f32], k: usize) {
    let (m, n) = (a.len() / k, b.len() / k);
    assert_eq!((m * k, k * n, m * n), (a.len(), b.len(), out.len()));
    let (m, n, k) = (
        i32::try_from(m).unwrap(),
        i32::try_from(n).unwrap(),
        i32::try_from(k).unwrap(),
    );
    // CblasRowMajor, CblasNoTrans on two contiguous, shape-checked matrices.
    unsafe {
        cblas_sgemm(
            101,
            111,
            111,
            m,
            n,
            k,
            1.,
            a.as_ptr(),
            k,
            b.as_ptr(),
            n,
            0.,
            out.as_mut_ptr(),
            n,
        );
    }
}

struct Layers<'a> {
    weights: &'a [f32],
    rows: usize,
}

impl<'a> Layers<'a> {
    fn take(&mut self, len: usize) -> &'a [f32] {
        let (layer, rest) = self.weights.split_at(len);
        self.weights = rest;
        layer
    }

    fn dense(&mut self, x: &[f32], n: usize) -> Vec<f32> {
        let k = x.len() / self.rows;
        let w = self.take(k * n);
        let bias = self.take(n);
        let mut out = vec![0.; n * self.rows];
        matmul(x, w, &mut out, k);
        for row in out.chunks_exact_mut(n) {
            for (v, b) in row.iter_mut().zip(bias) {
                *v += b;
            }
        }
        out
    }

    // Kernels are OIHW. Im2col uses zero padding on all four grid edges.
    fn conv(&mut self, x: &[f32], out_channels: usize, size: usize) -> Vec<f32> {
        let cols = x.len() / self.rows;
        let inner = cols / CELLS * size * size;
        let w = self.take(inner * out_channels);
        let bias = self.take(out_channels);
        let mut out = vec![0.; self.rows * out_channels * CELLS];
        let mut scratch = vec![0.; if size == 3 { inner * CELLS } else { 0 }];
        for (sample, dst) in x.chunks_exact(cols).zip(out.chunks_exact_mut(out_channels * CELLS)) {
            if size == 3 {
                for (plane, patches) in sample.chunks_exact(CELLS).zip(scratch.chunks_exact_mut(9 * CELLS)) {
                    for (kernel, patch) in patches.chunks_exact_mut(CELLS).enumerate() {
                        let (dy, dx) = (kernel / 3, kernel % 3);
                        let src = dy.saturating_sub(1) * GW + dx.saturating_sub(1);
                        let dest = 1usize.saturating_sub(dy) * GW + 1usize.saturating_sub(dx);
                        let len = GW - dx.abs_diff(1);
                        for r in 0..ROWS - dy.abs_diff(1) {
                            let (i, j) = (src + r * GW, dest + r * GW);
                            patch[j..j + len].copy_from_slice(&plane[i..i + len]);
                        }
                    }
                }
                matmul(w, &scratch, dst, inner);
            } else {
                matmul(w, sample, dst, inner);
            }
            add_channels(dst, bias, false);
        }
        out
    }
}

fn add_channels(x: &mut [f32], offsets: &[f32], activate: bool) {
    for (plane, b) in x.chunks_exact_mut(CELLS).zip(offsets) {
        for a in plane {
            let v = *a + b;
            *a = if activate { v.max(0.) } else { v };
        }
    }
}

fn relu(x: &mut [f32]) {
    for v in x {
        *v = v.max(0.);
    }
}

pub(crate) fn forward(net: &Weights, input: &[u16]) -> Vec<u16> {
    forward_precise(net, input, false).into_iter().map(half).collect()
}

/// Cheap compatibility guard for the native host. Full SHA-256 checks run at
/// export. This only guards accidental pairing with another trained network.
pub(crate) fn supports_go(net: &Weights) -> bool {
    let a = net.arch;
    (a.channels, a.blocks, a.squeeze, a.width, a.layers) == (32, 2, 4, 1024, 4)
        && net.w.len() == 7_363_178
        && [
            (0, 0xbdae3d77), (1465460, 0x3d1885be), (2930920, 0xbd7dd0a5),
            (4396381, 0x3d71dcee), (5861841, 0xbd18f47e), (7363177, 0xbd3fb7bf),
        ].iter().all(|&(i, expected)| net.w[i].to_bits() == expected)
}

/// FP32 for the policy shortlist and all terminal rollouts. Only roots need
/// the additional transformer, which consumes the unmodified spatial tower.
pub(crate) fn forward_precise(net: &Weights, input: &[u16], go: bool) -> Vec<f32> {
    let arch = net.arch;
    let row_size = arch.row();
    assert_eq!(input.len() % row_size, 0);
    if input.is_empty() {
        return vec![];
    }
    let go = go && supports_go(net);
    let rows = input.len() / row_size;
    let mut layers = Layers { weights: &net.w, rows };
    let (planes, features) = (arch.planes as usize, arch.flat as usize);
    let (c, width, sq) = (arch.channels as usize, arch.width as usize, arch.squeeze as usize);
    let mut board = Vec::with_capacity(rows * planes * CELLS);
    let mut flat = Vec::with_capacity(rows * features);
    let mut moves = Vec::new();
    for row in input.chunks_exact(row_size) {
        let (h, rest) = row.split_at(planes * CELLS);
        let (f, actions) = rest.split_at(features);
        if arch.acts > 0 {
            moves.extend(actions[..SHOWN * MOVES].iter().copied().map(unhalf));
        }
        board.extend(h.iter().copied().map(unhalf));
        flat.extend(f.iter().copied().map(unhalf));
    }
    let mut h = layers.conv(&board, c, 3);
    add_channels(&mut h, &layers.dense(&flat, c), true);
    for _ in 0..arch.blocks {
        let mut a = layers.conv(&h, c, 3);
        relu(&mut a);
        let b = layers.conv(&a, c, 3);
        for (v, z) in h.iter_mut().zip(b) {
            *v = (*v + z).max(0.);
        }
    }
    let mut squeezed = layers.conv(&h, sq, 1);
    relu(&mut squeezed);
    if arch.rows > 0 {
        let out = layers.rows(arch, &board, &flat, &moves, h, &squeezed);
        assert!(layers.weights.is_empty());
        return out;
    }
    let mut trunk = Vec::with_capacity(rows * (features + sq * CELLS));
    for (f, hidden) in flat.chunks_exact(features).zip(squeezed.chunks_exact(sq * CELLS)) {
        trunk.extend_from_slice(f);
        trunk.extend_from_slice(hidden);
    }
    let mut t = layers.dense(&trunk, width);
    let actions = (arch.acts > 0).then(|| layers.actions(arch, &moves, &mut t));
    let players = (arch.seats > 0).then(|| layers.players(arch, &flat, &mut t));
    relu(&mut t);
    for _ in 0..arch.layers {
        let y = layers.dense(&t, width);
        for (v, z) in t.iter_mut().zip(y) {
            *v += z.max(0.);
        }
    }
    let tower = go.then(|| h.clone());
    add_channels(&mut h, &layers.dense(&t, c), true);
    let ph = layers.conv(&h, PLANES, 1);
    let pg = layers.dense(&t, NGLOBAL);
    let mut v = layers.dense(&t, 256);
    relu(&mut v);
    let mut value = layers.dense(&v, VALUE_OUT);
    let scores = actions.map(|a| layers.score_moves(arch, a, &t));
    if let Some(each) = players {
        layers.player_values(arch, &each, &t, &mut value);
    }
    assert!(layers.weights.is_empty());
    let mut out = Vec::with_capacity(rows * arch.out());
    for (i, ((h, g), v)) in ph
        .chunks_exact(PLANES * CELLS)
        .zip(pg.chunks_exact(NGLOBAL))
        .zip(value.chunks_exact(VALUE_OUT))
        .enumerate()
    {
        out.extend(h.iter().chain(g).chain(v).copied());
        if let Some(scores) = &scores {
            out.extend_from_slice(&scores[i * MOVES..][..MOVES]);
        }
    }
    if let Some(tower) = tower {
        let model = crate::go_prior::GoPrior::embedded();
        for (i, row) in out.chunks_exact_mut(NOUT).enumerate() {
            model.apply(
                &input[i * NIN..][..NIN],
                &tower[i * c * CELLS..][..c * CELLS],
                &t[i * width..][..width],
                row,
            );
        }
    }
    out
}

pub(super) fn step(net: &Weights, tree: &mut Search, rng: &mut Rng, limit: usize) -> bool {
    let leaves = tree.wave(24.min(limit), 4, rng);
    if leaves.is_empty() {
        return false;
    }
    let row_size = net.arch.row();
    let mut x = vec![0u16; leaves.len() * row_size];
    for (&id, row) in leaves.iter().zip(x.chunks_exact_mut(row_size)) {
        tree.write_input(id, row);
    }
    let out = forward(net, &x);
    tree.land(out.chunks_exact(net.arch.out()));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::Arch;

    #[test]
    fn three_rows_match_independent_pytorch_forward() {
        let arch = Arch {
            channels: 3,
            blocks: 1,
            squeeze: 2,
            width: 5,
            layers: 2,
            ..Arch::default()
        };
        let w = (0..arch.count())
            .map(|i| (((i + 7) * 29 % 101) as f32 - 50.) / 1024.)
            .collect();
        let x: Vec<u16> = (0..3 * NIN)
            .map(|i| half((((i + 13) * 17 % 71) as f32 - 35.) / 128.))
            .collect();
        // Hex head (including grid edges), global head and value head from
        // PyTorch with the above deterministic tensors: aoi/cpu_reference.py.
        let want = [
            [
                -0.024695, -0.024665, 0.002707, 0.021844, 0.057310, 0.009357, 0.014010, 0.002200,
            ],
            [
                -0.025296, -0.026909, 0.005162, 0.021310, 0.057665, 0.009415, 0.014253, 0.001554,
            ],
            [
                -0.027278, -0.026810, 0.002909, 0.021805, 0.065353, 0.010670, 0.014722, 0.002653,
            ],
        ];
        let out = forward(&Weights { arch, w }, &x);
        assert_eq!(out.len(), 3 * NOUT);
        for (row, expected) in out.chunks_exact(NOUT).zip(want) {
            for (index, value) in [0, 17, 253, 1988, 1989, 2005, NOUT - 15, NOUT - 1]
                .into_iter()
                .zip(expected)
            {
                assert!((unhalf(row[index]) - value).abs() < 0.00004);
            }
        }
    }
}
