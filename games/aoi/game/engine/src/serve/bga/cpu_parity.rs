//! CPU AOI 2 regression against aoi.model2.Net2 and aoi.model3.Net3 in PyTorch
//! (FP64 reference, aoi/cpu_reference.py).
use super::cpu::forward_precise;
use crate::acts::{KINDS_AT, KINDS_OF, MOVES, SHOWN};
use crate::encode::{half, NOUT, NPLANE, NPOLICY};
use crate::net::{Arch, Weights, PER_SEAT, PER_SEAT_X};
use crate::relate::{FIRST, NROW, XFLAT, XPLANE};
use crate::state::MAXP;

/// Made-up weights, 0 in the places `none`, and three rows of made-up inputs.
fn check(arch: Arch, none: &[std::ops::Range<usize>], want: [[f32; 25]; 3]) {
    let mut w: Vec<f32> = (0..arch.count())
        .map(|i| (((i + 7) * (i + 29) * 13 % 251) as f32 - 125.) / 1024.)
        .collect();
    none.iter().for_each(|r| w[r.clone()].fill(0.));
    let mut x: Vec<u16> = (0..3 * arch.row())
        .map(|i| half((((i + 17) * (i + 31) * 19 % 257) as f32 - 128.) / 512.))
        .collect();
    let counts = [3, 17, MOVES];
    for (r, (row, k)) in x.chunks_exact_mut(arch.row()).zip(counts).enumerate() {
        let a = &mut row[NROW..];
        for feature in a.chunks_exact_mut(MOVES) {
            feature[k..].fill(0);
        }
        a[KINDS_AT * MOVES..(KINDS_AT + KINDS_OF) * MOVES].fill(0);
        a[SHOWN * MOVES..].fill(0);
        for j in 0..k {
            a[(KINDS_AT + (3 * r + j) % KINDS_OF) * MOVES + j] = half(1.);
            a[SHOWN * MOVES + j] = half((1 + j / 64) as f32);
            a[(SHOWN + 1) * MOVES + j] = half((j % 64) as f32);
        }
    }
    let out = forward_precise(&Weights { arch, w }, &x, false);
    assert_eq!(out.len(), 3 * arch.out());
    for (r, row) in out.chunks_exact(arch.out()).enumerate() {
        let indices = [0, 17, 253, 1988, 1989, 2005, NPOLICY - 1]
            .into_iter()
            .chain(NPOLICY..NOUT)
            .chain([NOUT, NOUT + 1, NOUT + counts[r] - 1]);
        assert!(row.iter().all(|y| y.is_finite()));
        for (index, expected) in indices.zip(want[r]) {
            let actual = row[index];
            assert!(
                (actual - expected).abs() < 1e-5,
                "row {r} index {index}: got {actual}, expected {expected}"
            );
        }
    }
}

/// The stem's part for the flat numbers ends with a bias that `folded` leaves 0.
const FLAT_AT: usize = 3 * (NPLANE + XPLANE) * 9 + 3;
const BIAS_AT: usize = FLAT_AT + 3 * (FIRST + XFLAT);

#[test]
fn a_row_for_each_player_matches_pytorch() {
    let arch = Arch {
        channels: 3,
        blocks: 1,
        squeeze: 2,
        width: 11,
        layers: 2,
        planes: (NPLANE + XPLANE) as i32,
        flat: (FIRST + XFLAT) as i32,
        acts: 7,
        pool: 1,
        gate: 0,
        seats: 6,
        seat_layers: 5,
        told: 4,
        exp: 1,
        rows: 1,
    };
    // the map is only told the numbers of the player who decides
    let others = |at: usize, size: usize| FLAT_AT + 3 * (at + size)..FLAT_AT + 3 * (at + MAXP * size);
    let none = [BIAS_AT..BIAS_AT + 3, others(0, PER_SEAT), others(FIRST, PER_SEAT_X)];
    let want = [
        [
            0.1517212, 0.1616017, 0.0744424, 0.0199974, -0.0668387, -0.0872341, -0.0940165,
            -0.1736155, 0.3937878, 0.3363709, 0.2268625, -0.1462853, -0.1073746, 0.0283756,
            0.1103600, 0.0262860, -0.1340025, 0.0624834, 0.1304932, 0.0448995, 0.0014769,
            -0.1120627, -0.0779623, -0.0750603, -0.0594319,
        ],
        [
            0.0148802, 0.0808151, 0.0131760, 0.0190198, -0.0551893, -0.0886884, -0.1211798,
            0.2782296, -0.4973874, 0.4088670, -0.1570447, 0.2086353, 0.1745446, -0.0637293,
            0.0650412, -0.2397128, 0.0146361, -0.2355365, -0.5258328, -0.2647844, -0.0279629,
            -0.2090187, -0.0757917, -0.0627748, -0.0733597,
        ],
        [
            0.1009808, 0.0529646, 0.0352307, 0.0112678, -0.0477259, -0.0873784, -0.1082431,
            0.0898355, 0.3718045, -0.2183776, 0.1094656, -0.0878272, -0.0952882, -0.1503224,
            -0.0884955, 0.1189269, -0.0518343, -0.2741279, 0.2473790, 0.2347886, -0.3419279,
            0.1141421, -0.0806019, -0.0710727, -0.0661051,
        ],
    ];
    check(arch, &none, want);
}

#[test]
fn aoi2_three_rows_match_pytorch() {
    let arch = Arch {
        channels: 3,
        blocks: 1,
        squeeze: 2,
        width: 11,
        layers: 2,
        planes: (NPLANE + XPLANE) as i32,
        flat: (FIRST + XFLAT) as i32,
        acts: 7,
        pool: 1,
        gate: 0,
        seats: 6,
        seat_layers: 2,
        told: 0,
        exp: 1,
        rows: 0,
    };
    // Net.heads policy before scatter, all Net2.heads values in seat order,
    // then moves.score for the first, second and last legal actions.
    let want = [
        [
            0.1576944, 0.1826560, 0.0637019, 0.1385811, 0.1229808, 0.0335987, -0.0685109,
            -0.0255384, -0.1466883, 0.0663318, -0.1029437, -0.1674071, -0.1867922, 0.0172633,
            0.0421403, -0.1542421, -0.3114471, -0.1381285, -0.2744201, -0.1438315, -0.3189488,
            0.0220562, 0.0478608, 0.0783577, 0.0809650,
        ],
        [
            0.0904177, 0.1156776, 0.0609213, -0.0745050, -0.0890517, 0.0180790, -0.3753784,
            -0.2854762, -0.3005745, -0.0485395, -0.0728988, -0.2718548, -0.1285946, 0.0293008,
            0.0734151, -0.0377509, -0.1832921, -0.1989480, -0.1741407, 0.1607707, -0.4536778,
            0.0573902, 0.0663498, 0.0632499, 0.0674128,
        ],
        [
            0.1528639, 0.1291004, 0.0005281, 0.0608161, 0.0563733, 0.0209578, -0.0438386,
            -0.0738953, -0.0969491, 0.0445521, -0.1237445, -0.1545927, -0.1415691, 0.0200966,
            0.0345327, -0.1739639, -0.2725984, -0.1105931, -0.2191258, -0.1394359, -0.2701580,
            0.0429130, 0.0775920, 0.0691976, 0.0400124,
        ],
    ];
    check(arch, &[BIAS_AT..BIAS_AT + 3], want);
}
