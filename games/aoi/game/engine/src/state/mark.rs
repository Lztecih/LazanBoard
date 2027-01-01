//! One number for a whole position. The same position can be reached in more than
//! one order of actions, and a search need not ask the network about it again.

use super::*;

/// Mixes numbers into one, in two ways that have nothing to do with each other.
pub(super) struct Marker(u64, u64);

impl Marker {
    #[inline(always)]
    pub(super) fn add(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        self.1 = (self.1.rotate_left(11) ^ x).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    }

    #[inline(always)]
    fn mask(&mut self, x: Mask) {
        self.add(x as u64);
        self.add((x >> 64) as u64);
    }

    #[inline(always)]
    pub(super) fn bytes(&mut self, x: &[u8]) {
        for c in x.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(w));
        }
    }
}

impl State {
    /// Two positions of a game with the same mark are the same in everything that
    /// decides what can be done and what comes of it. Only what is for statistics
    /// is left out (`did`, `final_parts`), and what is no longer in use of the lists.
    pub fn mark(&self) -> u64 {
        let State { terr, kinds, neutral, annex, city, p, bridge, bridge_owner, n_bridge, white, fresh, cfg, phase, round, order, next_order, n_passed, round_tiles, .. } = self;
        let State { final_tile, book_actions, used_power, used_book, innov_at, comp_at, comp_left, palaces, colors, factions, bonus, bonus_coins, set_faction, set_bonus, .. } = self;
        let State { city_left, slots, top12, ghost, area_tile, conv_min, bill, late, n_late, stack, sp, leech, leech_head, leech_len, final_parts: _, did: _, .. } = self;
        let mut m = Marker(1, 2);
        terr.iter().chain(kinds).chain([neutral, annex, city, fresh]).for_each(|&x| m.mask(x));
        for q in &p[..cfg.players as usize] {
            let Player { occ, vp, coins, tools, books, scholars, deployed, bowl, sail, tf, sci, keys, cities, cnt, faction, home, palace, palace_on, bonus, comps, innov, .. } = q;
            let Player { n_innov, annex, bridges, used, locks, chrono, libella, future, profit, passed, start_tower, start_ws, start_spades, old, start_bowl, converted, gained, new_tokens, .. } = q;
            m.mask(*occ);
            m.mask(*chrono);
            m.add(*vp as u16 as u64 | (*coins as u16 as u64) << 16 | (*tools as u16 as u64) << 32 | (*scholars as u64) << 48 | (*deployed as u64) << 56);
            m.add(*comps as u64 | (*innov as u64) << 32);
            m.add(*used as u64 | (*locks as u64) << 32 | (*libella as u64) << 40 | (*keys as u64) << 48 | (*new_tokens as u64) << 56);
            m.bytes(&[books[0], books[1], books[2], books[3], sci[0], sci[1], sci[2], sci[3]]);
            m.bytes(&[bowl[0], bowl[1], bowl[2], *sail, *tf, *faction, *home, *palace]);
            m.bytes(cities);
            m.bytes(&[cnt[0], cnt[1], cnt[2], cnt[3], cnt[4], *bonus, *n_innov, *annex]);
            m.bytes(&[future[0], future[1], future[2], profit[0], profit[1], *bridges, *start_ws, *start_spades]);
            m.bytes(&[old[0], old[1], old[2], start_bowl[0], start_bowl[1], start_bowl[2], *converted, *gained]);
            m.add(*palace_on as u64 | (*passed as u64) << 1 | (*start_tower as u64) << 2);
        }
        for (b, o) in bridge.iter().zip(bridge_owner).take(*n_bridge as usize) {
            m.add(b.0 as u64 | (b.1 as u64) << 8 | (*o as u64) << 16);
        }
        m.bytes(&[*n_bridge, *white, *phase, *round, *n_passed, *final_tile, *used_power, *colors]);
        m.bytes(&[cfg.players, cfg.draft, cfg.map, cfg.exp, *area_tile, *conv_min, *n_late, *sp]);
        m.bytes(order);
        m.bytes(next_order);
        m.bytes(round_tiles);
        m.bytes(book_actions);
        m.add(*used_book as u64 | (*bonus as u64) << 16 | (*palaces as u64) << 32);
        m.add(*factions as u64 | (*leech_len as u64) << 32);
        [&innov_at[..], comp_at, comp_left, bonus_coins, set_faction, set_bonus, city_left, slots, top12, ghost].into_iter().for_each(|x| m.bytes(x));
        bill.mark(&mut m);
        for t in &stack[..*sp as usize] {
            m.bytes(&[t.kind, t.who, t.a, t.b, t.c, t.d]);
        }
        for i in 0..*leech_len {
            let x = leech[(leech_head + i) as usize % LEECH];
            m.add(x.0 as u64 | (x.1 as u64) << 8);
        }
        late[..*n_late as usize].iter().for_each(|&x| m.add(x as u64));
        m.0 ^ m.1.rotate_left(32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acts::{encode_full, tell_all, NFULL};
    use std::collections::HashMap;

    /// Positions with the same mark show the network the same and allow the same.
    #[test]
    fn a_mark_says_all_that_counts() {
        tell_all(5);
        let mut twins = 0;
        for seed in 0..60 {
            let mut rng = Rng::new(seed);
            let cfg = Config { players: 2 + (seed % 4) as u8, draft: (seed % 5) as u8, map: (seed % 4 == 0) as u8, exp: (seed % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            let (mut some, mut other) = (Vec::new(), Vec::new());
            let (mut x, mut y) = (vec![0u16; NFULL], vec![0u16; NFULL]);
            while !st.over() {
                // short games from here on in all directions, and what they meet twice
                let mut met: HashMap<u64, State> = HashMap::new();
                for _ in 0..12 {
                    let mut b = st.clone();
                    for _ in 0..4 {
                        if b.over() {
                            break;
                        }
                        b.sensible(&mut some);
                        b.apply(some[rng.below(some.len().min(6))] as usize);
                        if b.over() {
                            break;
                        }
                        let Some(old) = met.insert(b.mark(), b.clone()) else { continue };
                        b.sensible(&mut some);
                        old.sensible(&mut other);
                        assert_eq!(some, other);
                        encode_full(&b, &{ let mut v = Vec::new(); b.legal(&mut v); v }, some.iter().copied(), &mut x);
                        encode_full(&old, &{ let mut v = Vec::new(); old.legal(&mut v); v }, some.iter().copied(), &mut y);
                        assert!(x == y, "same mark, other numbers");
                        twins += 1;
                    }
                }
                for _ in 0..7 {
                    if !st.over() {
                        st.sensible(&mut some);
                        st.apply(some[rng.below(some.len())] as usize);
                    }
                }
            }
        }
        assert!(twins > 5_000, "only {twins} positions met twice");
    }
}
