//! FP32 inference for go_final on top of the frozen 110M trunk. The only
//! omitted heads (ownership, margin, endgame) are auxiliary training losses.
//! Tensor order and little-endian format are defined by aoi/export_go_prior.py.
use crate::encode::{unhalf, CELLS, GW, NFLAT, NGLOBAL_BASE, NIN, NPLANE, NPOLICY};
use crate::net::{NOUT, VALUE_OUT};
use crate::serve::bga::cpu::matmul;
use crate::state::PLANES;
use std::sync::OnceLock;

const W: usize = 64;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const DIM: usize = W / HEADS;
const C: usize = 24;
const TOKENS: usize = 26;
const PATCHES: usize = 18;
const CHANNELS: usize = 32;
const SEATS: usize = 5;
const PLAYER: usize = 219;
const SHARED: usize = NFLAT - SEATS * PLAYER;
const FEATURES: usize = NPLANE + CHANNELS;
const COUNT: usize = 234747;
const MODEL: &[u8; 28 + 4 * COUNT] = include_bytes!("../../../ai/models/go_prior.bin");

extern "C" {
    // Darwin libSystem. The PyTorch model uses exact GELU, not its tanh variant.
    fn erff(x: f32) -> f32;
}

pub(crate) struct GoPrior(Vec<f32>);

struct Cursor<'a>(&'a [f32]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> &'a [f32] {
        let (part, rest) = self.0.split_at(n);
        self.0 = rest;
        part
    }

    fn linear(&mut self, x: &[f32], inputs: usize, outputs: usize) -> Vec<f32> {
        let mut result = vec![0.; (x.len() / inputs) * outputs];
        matmul(x, self.take(inputs * outputs), &mut result, inputs);
        let bias = self.take(outputs);
        for row in result.chunks_exact_mut(outputs) {
            add(row, bias);
        }
        result
    }

    fn norm(&mut self, x: &[f32], width: usize) -> Vec<f32> {
        let weight = self.take(width);
        let bias = self.take(width);
        let mut result = x.to_vec();
        for row in result.chunks_exact_mut(width) {
            let mean = row.iter().sum::<f32>() / width as f32;
            let variance = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / width as f32;
            let scale = (variance + 1e-5).sqrt().recip();
            for i in 0..width {
                row[i] = (row[i] - mean) * scale * weight[i] + bias[i];
            }
        }
        result
    }

    fn attention(&mut self, z: &mut [f32], valid: &[bool; TOKENS]) {
        let norm = self.norm(z, W);
        let qkv = self.linear(&norm, W, 3 * W);
        let mut mixed = vec![0.; TOKENS * W];
        for query in 0..TOKENS {
            for head in 0..HEADS {
                let offset = 3 * W * query + head * DIM;
                let q = &qkv[offset..offset + DIM];
                let mut scores = [f32::NEG_INFINITY; TOKENS];
                let mut max = f32::NEG_INFINITY;
                for k in 0..TOKENS {
                    // Absent player slots are masked only as keys and values.
                    if valid[k] {
                        let off = 3 * W * k + W + head * DIM;
                        scores[k] = (0..DIM).map(|d| q[d] * qkv[off + d]).sum::<f32>() * 0.25;
                        max = max.max(scores[k]);
                    }
                }
                for v in &mut scores {
                    *v = (*v - max).exp();
                }
                let sum = scores.iter().sum::<f32>();
                let dst = query * W + head * DIM;
                for k in 0..TOKENS {
                    let scale = scores[k] / sum;
                    let off = 3 * W * k + 2 * W + head * DIM;
                    for d in 0..DIM {
                        mixed[dst + d] += qkv[off + d] * scale;
                    }
                }
            }
        }
        add(z, &self.linear(&mixed, W, W));
        let norm = self.norm(z, W);
        let mut ff = self.linear(&norm, W, 2 * W);
        for v in &mut ff {
            *v *= 0.5 * (1.0 + unsafe { erff(*v * std::f32::consts::FRAC_1_SQRT_2) });
        }
        add(z, &self.linear(&ff, 2 * W, W));
    }
}

fn add(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

fn residual(x: f32) -> f32 {
    2. * (x * 0.5).tanh()
}

impl GoPrior {
    pub(crate) fn embedded() -> &'static Self {
        static NET: OnceLock<GoPrior> = OnceLock::new();
        NET.get_or_init(|| {
            assert_eq!(&MODEL[..8], b"AOGOPR01");
            for (raw, expected) in MODEL[8..28]
                .chunks_exact(4)
                .zip([W, LAYERS, HEADS, C, COUNT])
            {
                assert_eq!(
                    u32::from_le_bytes(raw.try_into().unwrap()) as usize,
                    expected
                );
            }
            let weights: Vec<_> = MODEL[28..]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert!(weights.iter().all(|w| w.is_finite()));
            GoPrior(weights)
        })
    }

    /// One encoded row and *unconditioned* 110M tower/trunk states. 'out'
    /// already holds the base policy and 15 value logits, all in FP32.
    pub(crate) fn apply(&self, input: &[u16], h: &[f32], t: &[f32], out: &mut [f32]) {
        assert_eq!(
            (input.len(), h.len(), t.len(), out.len()),
            (NIN, CHANNELS * CELLS, 1024, NOUT)
        );
        let mut layers = Cursor(&self.0);
        let pos = layers.take(TOKENS * W);
        let mut features = vec![0.; CELLS * FEATURES];
        let (board, flat) = input.split_at(NPLANE * CELLS);
        let flat: Vec<_> = flat.iter().copied().map(unhalf).collect();
        for (i, dst) in features.chunks_exact_mut(FEATURES).enumerate() {
            for j in 0..NPLANE {
                dst[j] = unhalf(board[j * CELLS + i]);
            }
            for j in 0..CHANNELS {
                dst[NPLANE + j] = h[j * CELLS + i];
            }
        }
        let mut cells = layers.linear(&features, FEATURES, C);
        let mut pool = [0.; 2 * C];
        pool[C..].fill(-1e4);
        let mut land_count = 0f32;
        // Six 3x3 patches per band. Column 17 is a zero pad, including after
        // the biased projection. In-board water cells still enter patches.
        let mut patches = vec![0.; PATCHES * 9 * C];
        for (i, cell) in cells.chunks_exact_mut(C).enumerate() {
            let (r, c) = (i / GW, i % GW);
            let patch = r / 3 * 6 + c / 3;
            let dst = (patch * 9 + r % 3 * 3 + c % 3) * C;
            let land = features[i * FEATURES];
            land_count += land;
            for j in 0..C {
                cell[j] = silu(cell[j]);
                patches[dst + j] = cell[j];
                if land != 0. {
                    pool[j] += cell[j] * land;
                    pool[C + j] = pool[C + j].max(cell[j]);
                }
            }
        }
        for v in &mut pool[..C] {
            *v /= land_count.max(1.);
        }
        let patches = layers.linear(&patches, 9 * C, W);
        let pooled = layers.linear(&pool, 2 * C, W);
        let players = layers.linear(&flat[..SEATS * PLAYER], PLAYER, W);
        let shared = layers.linear(&flat[SEATS * PLAYER..], SHARED, W);
        let summary = layers.norm(t, 1024);
        let mut z = layers.linear(&summary, 1024, W);
        z.reserve((TOKENS - 1) * W);
        z.extend(shared);
        z.extend(pooled);
        z.extend(players);
        z.extend(patches);
        add(&mut z, pos);
        let mut valid = [true; TOKENS];
        for i in 0..SEATS {
            valid[3 + i] = flat[i * PLAYER] > 0.5;
        }
        for _ in 0..LAYERS {
            layers.attention(&mut z, &valid);
        }
        let z = layers.norm(&z, W);
        let decision = &z[..W];
        let region = layers.linear(&z[8 * W..], W, C);
        let all = layers.linear(decision, W, C);
        for (i, cell) in cells.chunks_exact_mut(C).enumerate() {
            let patch = i / GW / 3 * 6 + i % GW / 3;
            for j in 0..C {
                cell[j] = silu(cell[j] + region[patch * C + j] + all[j]);
            }
        }
        let local = layers.linear(&cells, C, PLANES);
        for (i, row) in local.chunks_exact(PLANES).enumerate() {
            for j in 0..PLANES {
                out[j * CELLS + i] += residual(row[j]);
            }
        }
        let global = layers.linear(decision, W, NGLOBAL_BASE);
        for (dst, delta) in out[CELLS * PLANES..NPOLICY].iter_mut().zip(global) {
            *dst += residual(delta);
        }
        add(&mut out[NPOLICY..], &layers.linear(decision, W, VALUE_OUT));
        assert!(layers.0.is_empty());
    }
}
