//! Hex-grid geometry on 128-bit bitboards.
//!
//! The board is 9 rows (A..I) by 13 columns. Odd rows (B, D, F, H) are shifted
//! right by half a hex. A cell index is `row * 13 + col`, so the 117 cells fit
//! in one `u128` and neighbourhood expansion is a handful of shifts.

pub const ROWS: usize = 9;
pub const COLS: usize = 13;
pub const N: usize = ROWS * COLS;
pub const FULL: u128 = (1u128 << N) - 1;

pub type Mask = u128;

const fn column_mask(c: usize) -> Mask {
    let mut m = 0u128;
    let mut r = 0;
    while r < ROWS {
        m |= 1u128 << (r * COLS + c);
        r += 1;
    }
    m
}

const fn even_rows() -> Mask {
    let mut m = 0u128;
    let mut r = 0;
    while r < ROWS {
        m |= ((1u128 << COLS) - 1) << (r * COLS);
        r += 2;
    }
    m
}

const COL_FIRST: Mask = column_mask(0);
const COL_LAST: Mask = column_mask(COLS - 1);
const EVEN: Mask = even_rows();
const ODD: Mask = FULL & !EVEN;

#[inline(always)]
pub const fn bit(i: usize) -> Mask {
    1u128 << i
}

#[inline(always)]
pub const fn idx(r: usize, c: usize) -> usize {
    r * COLS + c
}

#[inline(always)]
pub const fn rc(i: usize) -> (usize, usize) {
    (i / COLS, i % COLS)
}

/// All cells that share a hex side with at least one cell of `m`.
/// The result may include cells of `m` itself.
#[inline(always)]
pub const fn expand(m: Mask) -> Mask {
    debug_assert!(m & !FULL == 0);
    // the cells above and below; of the rows above and below the one beside it touches as well,
    // to the west of a cell in an even row and to the east of one in an odd row
    let v = (m << 13) | (m >> 13);
    let west = ((m | v & ODD) & !COL_FIRST) >> 1;
    let east = ((m | v & EVEN) & !COL_LAST) << 1;
    (v | west | east) & FULL
}

/// `expand` of every single cell.
pub static NEXT_TO: [Mask; N] = {
    let mut t = [0; N];
    let mut i = 0;
    while i < N {
        t[i] = expand(bit(i));
        i += 1;
    }
    t
};

/// Iterate over the set bits of a mask.
pub struct Bits(pub Mask);

impl Iterator for Bits {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            None
        } else {
            let i = self.0.trailing_zeros() as usize;
            self.0 &= self.0 - 1;
            Some(i)
        }
    }
}

/// Call `f` for every set bit, lowest first: `Bits` for hot code, where the two
/// halves of the mask fit registers.
#[inline(always)]
pub fn each(m: Mask, mut f: impl FnMut(usize)) {
    let (mut lo, mut hi) = (m as u64, (m >> 64) as u64);
    while lo != 0 {
        f(lo.trailing_zeros() as usize);
        lo &= lo - 1;
    }
    while hi != 0 {
        f(64 + hi.trailing_zeros() as usize);
        hi &= hi - 1;
    }
}

/// The three canonical bridge directions. A bridge joins two hexes that do not
/// touch but have two common neighbours:
///   0: straight down two rows,
///   1: down one row, one and a half hexes to the right,
///   2: down one row, one and a half hexes to the left.
pub const BRIDGE_DIRS: usize = 3;

/// The other end of a bridge that starts at `i` in direction `d`, if on the grid.
pub const fn bridge_target(i: usize, d: usize) -> Option<usize> {
    let (r, c) = rc(i);
    let odd = r % 2 == 1;
    let (nr, nc) = match d {
        0 => (r + 2, c as isize),
        1 => (r + 1, c as isize + if odd { 2 } else { 1 }),
        _ => (r + 1, c as isize - if odd { 1 } else { 2 }),
    };
    if nr >= ROWS || nc < 0 || nc >= COLS as isize {
        None
    } else {
        Some(idx(nr, nc as usize))
    }
}

/// Cells whose bridge in direction `d` would end in `to`. Cells without such a
/// bridge can be among them.
#[inline]
pub const fn bridge_from(to: Mask, d: usize) -> Mask {
    match d {
        0 => to >> 26,
        1 => (to >> 15) & ODD | (to >> 14) & EVEN,
        _ => (to >> 12) & ODD | (to >> 11) & EVEN,
    }
}

/// Direction of a bridge from its canonical start `a` to `b`.
#[inline]
pub const fn bridge_dir(a: u8, b: u8) -> usize {
    match b - a {
        26 => 0,
        14 | 15 => 1,
        _ => 2,
    }
}

/// Canonical (start, direction) for a bridge between two cells.
pub fn bridge_between(a: usize, b: usize) -> Option<(usize, usize)> {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (0..BRIDGE_DIRS).find(|&d| bridge_target(lo, d) == Some(hi)).map(|d| (lo, d))
}

/// "A0".."I12"
pub fn name(i: usize) -> String {
    let (r, c) = rc(i);
    format!("{}{}", (b'A' + r as u8) as char, c)
}

pub fn parse(s: &str) -> Option<usize> {
    let r = s.as_bytes().first()?.wrapping_sub(b'A') as usize;
    let c: usize = s[1..].parse().ok()?;
    if r < ROWS && c < COLS {
        Some(idx(r, c))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pixel-style centre of a hex, to check the bit tricks against real geometry.
    fn centre(i: usize) -> (f64, f64) {
        let (r, c) = rc(i);
        (c as f64 + if r % 2 == 1 { 0.5 } else { 0.0 }, r as f64 * 3f64.sqrt() / 2.0)
    }

    fn dist(a: usize, b: usize) -> f64 {
        let (p, q) = (centre(a), centre(b));
        ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt()
    }

    #[test]
    fn expand_matches_distance_one() {
        for i in 0..N {
            let want: Mask = (0..N).filter(|&j| (dist(i, j) - 1.0).abs() < 1e-6).map(bit).sum();
            assert_eq!(expand(bit(i)), want, "{}", name(i));
        }
    }

    #[test]
    fn bridge_shifts_match_the_targets() {
        for d in 0..BRIDGE_DIRS {
            for i in 0..N {
                let Some(j) = bridge_target(i, d) else { continue };
                assert_eq!(bridge_dir(i as u8, j as u8), d);
                assert_eq!(bridge_from(bit(j), d) >> i & 1, 1, "{} {d}", name(i));
                for k in (0..N).filter(|&k| k != i && bridge_target(k, d).is_some()) {
                    assert_eq!(bridge_from(bit(j), d) >> k & 1, 0, "{} {} {d}", name(i), name(k));
                }
            }
        }
    }

    #[test]
    fn bridges_join_hexes_with_two_common_neighbours() {
        for i in 0..N {
            for j in i + 1..N {
                let is_bridge = (dist(i, j) - 3f64.sqrt()).abs() < 1e-6;
                assert_eq!(bridge_between(i, j).is_some(), is_bridge, "{} {}", name(i), name(j));
            }
        }
    }

    #[test]
    fn names_round_trip() {
        for i in 0..N {
            assert_eq!(parse(&name(i)), Some(i));
        }
    }
}
