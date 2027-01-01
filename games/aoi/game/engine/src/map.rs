//! The two printed board sides and the masks derived from them.

use crate::data::{RIVER, VOID};
use crate::hex::*;
use std::sync::OnceLock;

pub const MAP_BIG: u8 = 0; // side for 3-5 players
pub const MAP_SMALL: u8 = 1; // side for 1-3 players
pub const MAP_NAMES: [&str; 2] = ["3-5", "1-3"];

/// One string per row A..I, one character per hex: the terrain initial
/// (Desert, Plains, Swamp, Lake, Forest, Mountain, Wasteland), `~` river, `x` no hex.
const ROWS_BIG: [&str; ROWS] = [
    "F~LSPWM~LSPD~",
    "M~~FLFD~FML~S",
    "WLS~MPS~~W~~W",
    "DMW~DW~S~~PMF",
    "PFPD~~~FMLWDP",
    "S~~~LM~DP~SLW",
    "L~PS~FP~~~~~~",
    "~DL~WSDWSLFS~",
    "FMW~DMPLFMWDP",
];

const ROWS_SMALL: [&str; ROWS] = [
    "xFMDP~LFMW~xx",
    "~SLSW~SPL~Fxx",
    "x~PMF~~D~~Dxx",
    "x~WD~F~~MPSxx",
    "xx~~~SPLDWMxx",
    "x~LP~WM~FLDxx",
    "xx~SM~~~~~~xx",
    "x~DFWDFLSF~xx",
    "x~WPMLSPDWMxx",
];

pub struct Map {
    pub terrain: [u8; N],
    /// Land hexes by printed terrain.
    pub terr: [Mask; 7],
    pub land: Mask,
    pub river: Mask,
    /// Land hexes on the edge of the board.
    pub border: Mask,
    /// Land hexes that touch a river hex.
    pub near_river: Mask,
    /// Printed bridge spots: start hexes per direction.
    pub bridge_river: [Mask; BRIDGE_DIRS],
    /// Pairs of land hexes the Moles can join: the printed spots and every
    /// other pair at bridge distance with two hexes of the board beside it.
    pub bridge_any: [Mask; BRIDGE_DIRS],
}

/// The two hexes beside the edge a bridge runs along (None = off the grid).
fn flanks(i: usize, d: usize) -> [Option<usize>; 2] {
    let j = bridge_target(i, d).unwrap();
    let mut out = [None; 2];
    for (k, x) in Bits(expand(bit(i)) & expand(bit(j))).enumerate() {
        out[k] = Some(x);
    }
    out
}

fn build(rows: &[&str; ROWS]) -> Map {
    let mut m = Map {
        terrain: [VOID; N],
        terr: [0; 7],
        land: 0,
        river: 0,
        border: 0,
        near_river: 0,
        bridge_river: [0; BRIDGE_DIRS],
        bridge_any: [0; BRIDGE_DIRS],
    };
    for (r, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), COLS);
        for (c, ch) in row.chars().enumerate() {
            let i = idx(r, c);
            m.terrain[i] = match ch {
                '~' => RIVER,
                'x' => VOID,
                _ => "DPSLFMW".find(ch).expect("bad terrain letter") as u8,
            };
            match m.terrain[i] {
                RIVER => m.river |= bit(i),
                VOID => {}
                t => {
                    m.terr[t as usize] |= bit(i);
                    m.land |= bit(i);
                }
            }
        }
    }
    m.near_river = expand(m.river) & m.land;
    let on_board = m.land | m.river;
    for i in Bits(m.land) {
        let sides = expand(bit(i)) & on_board;
        if sides.count_ones() < 6 {
            m.border |= bit(i);
        }
        for d in 0..BRIDGE_DIRS {
            let Some(j) = bridge_target(i, d) else { continue };
            if m.land >> j & 1 == 0 {
                continue;
            }
            let f = flanks(i, d);
            let on = |x: Option<usize>| x.map_or(false, |x| on_board >> x & 1 == 1);
            let open = |x: Option<usize>| x.map_or(true, |x| m.land >> x & 1 == 0);
            let wet = |x: Option<usize>| x.map_or(false, |x| m.river >> x & 1 == 1);
            let river = open(f[0]) && open(f[1]) && (wet(f[0]) || wet(f[1]));
            if river {
                m.bridge_river[d] |= bit(i);
            }
            // along the edge of the board only the printed spots count
            if river || on(f[0]) && on(f[1]) {
                m.bridge_any[d] |= bit(i);
            }
        }
    }
    m
}

/// Static data of a board side (0: 3-5 players, 1: 1-3 players).
pub fn map(side: u8) -> &'static Map {
    static MAPS: OnceLock<[Map; 2]> = OnceLock::new();
    &MAPS.get_or_init(|| [build(&ROWS_BIG), build(&ROWS_SMALL)])[side as usize]
}

/// Printed bridge spots as (from, to).
pub fn bridge_list(side: u8) -> Vec<(usize, usize)> {
    let m = map(side);
    let mut v = Vec::new();
    for d in 0..BRIDGE_DIRS {
        for i in Bits(m.bridge_river[d]) {
            v.push((i, bridge_target(i, d).unwrap()));
        }
    }
    v.sort_unstable();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hexes(s: &str) -> Mask {
        s.split_whitespace().map(|h| bit(parse(h).unwrap())).sum()
    }

    fn bridges(s: &str) -> Vec<(usize, usize)> {
        let mut v: Vec<_> = s
            .split_whitespace()
            .map(|b| {
                let (x, y) = b.split_once('-').unwrap();
                let (x, y) = (parse(x).unwrap(), parse(y).unwrap());
                (x.min(y), x.max(y))
            })
            .collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn big_side() {
        let m = map(MAP_BIG);
        assert_eq!(m.land.count_ones(), 81);
        let per: Vec<u32> = m.terr.iter().map(|t| t.count_ones()).collect();
        assert_eq!(per, [11, 12, 12, 12, 11, 11, 12]);
        assert_eq!(
            m.border,
            hexes(
                "A0 A2 A3 A4 A5 A6 A8 A9 A10 A11 B0 B12 C0 C12 D0 D12 E0 E12 F0 F12 G0 \
                 I0 I1 I2 I4 I5 I6 I7 I8 I9 I10 I11 I12"
            )
        );
        assert_eq!(
            m.near_river,
            hexes(
                "A0 A2 A3 A6 A8 A11 B0 B3 B6 B8 B9 B10 B12 C1 C2 C4 C6 C9 C12 D2 D4 D5 D7 D10 D11 E1 E2 E3 E7 \
                 E8 E9 E10 F0 F4 F5 F7 F8 F10 F11 F12 G0 G2 G3 G5 G6 H1 H2 H4 H6 H7 H8 H9 H10 H11 I0 I1 I2 I4 I12"
            )
        );
        assert_eq!(
            bridge_list(MAP_BIG),
            bridges(
                "A2-C2 A2-B0 A8-B6 A11-B12 B3-C2 B10-C12 B10-D10 C4-D2 C6-D7 C9-D10 C9-E9 C9-D7 D4-F4 D4-E3 D5-E7 \
                 D5-F5 E2-G2 E3-F4 E3-G3 E7-F5 F0-G2 F4-G3 F7-H7 F7-G6 F8-H8 F10-H10 F11-H11 G0-H1 G0-I0 G3-H4 H2-I4"
            )
        );
    }

    #[test]
    fn land_bridges() {
        for (side, river, land) in [(MAP_BIG, 31, 79), (MAP_SMALL, 17, 61)] {
            let m = map(side);
            let count = |v: &[Mask; BRIDGE_DIRS]| v.iter().map(|x| x.count_ones()).sum::<u32>();
            assert_eq!(count(&m.bridge_river), river);
            assert_eq!(count(&m.bridge_any), river + land);
        }
        let any = |a: &str, b: &str| {
            let (i, j) = (parse(a).unwrap(), parse(b).unwrap());
            (0..BRIDGE_DIRS).any(|d| {
                map(MAP_BIG).bridge_any[d] >> i & 1 == 1 && bridge_target(i, d) == Some(j)
                    || map(MAP_BIG).bridge_any[d] >> j & 1 == 1 && bridge_target(j, d) == Some(i)
            })
        };
        assert!(any("G0", "I0"));
        for (a, b) in [("A0", "C0"), ("B12", "D12"), ("C0", "E0"), ("D12", "F12"), ("E0", "G0")] {
            assert!(!any(a, b), "{a}-{b}");
        }
    }

    #[test]
    fn small_side() {
        let m = map(MAP_SMALL);
        assert_eq!(m.land.count_ones(), 59);
        let per: Vec<u32> = m.terr.iter().map(|t| t.count_ones()).collect();
        assert_eq!(per, [9, 8, 8, 8, 9, 9, 8]);
        assert_eq!(
            m.border,
            hexes("A1 A2 A3 A4 A6 A7 A8 A9 B10 C10 D10 E10 F10 I2 I3 I4 I5 I6 I7 I8 I9 I10")
        );
        assert_eq!(
            m.near_river,
            hexes(
                "A1 A4 A6 A9 B1 B4 B6 B7 B8 B10 C2 C4 C7 C10 D2 D3 D5 D8 D9 E5 E6 E7 E8 F2 F3 F5 F6 F8 F9 F10 G3 G4 H2 H4 H5 H6 H7 H8 H9 I2 I10"
            )
        );
        assert_eq!(
            bridge_list(MAP_SMALL),
            bridges("A6-B4 A9-B10 B8-C10 B8-D8 C4-D5 C7-D5 C7-D8 C7-E7 D2-F2 D3-E5 D3-F3 E5-F3 F5-G4 F5-H5 F6-H6 F8-H8 F9-H9")
        );
    }
}
