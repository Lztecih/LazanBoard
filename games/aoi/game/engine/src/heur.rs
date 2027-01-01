//! Hand-written player: tries every way to finish the current turn and keeps
//! the position with the best static value. It is the fixed yardstick for the
//! trained network and the teacher for its first training data.

use crate::data::*;
use crate::hex::*;
use crate::rng::Rng;
use crate::state::*;

pub const NW: usize = 34;

/// Evaluation weights, in victory points. Found by hill climbing (`aoi tune`).
#[derive(Clone, Debug)]
pub struct Weights(pub [f32; NW]);

pub const W_NAMES: [&str; NW] = [
    "coin", "coin/r", "tool", "tool/r", "scholar", "scholar/r", "book", "book/r", "pw3", "pw3/r", "pw2", "income",
    "tf", "sail", "level", "level_majority", "lvl9", "key", "area", "area_majority", "city_progress", "city_power",
    "expand", "special", "passvp", "annex", "innov_books", "palace", "workshop", "guild", "school", "univ", "leech",
    "bonus",
];

impl Default for Weights {
    fn default() -> Self {
        Weights([
            0.148, 0.096, 0.463, 0.255, 1.765, 0.839, 0.586, 0.448, 0.352, 0.174, 0.448, 1.077, 0.462, 0.707,
            1.346, 0.613, -0.438, 0.947, 1.35, 0.255, 7.412, 9.714, 1.785, 0.636, 1.505, 1.202, -0.75, 2.57,
            0.109, 3.583, 2.273, 0.609, 0.635, 0.516,
        ])
    }
}

struct Values {
    coin: f32,
    tool: f32,
    scholar: f32,
    book: f32,
    power: f32,
}

impl Weights {
    fn values(&self, rounds: f32) -> Values {
        let w = &self.0;
        Values {
            coin: w[0] + w[1] * rounds,
            tool: w[2] + w[3] * rounds,
            scholar: w[4] + w[5] * rounds,
            book: w[6] + w[7] * rounds,
            power: 0.5 * (w[8] + w[9] * rounds),
        }
    }

    /// Static value of the position for player `q`, in victory points.
    pub fn eval(&self, st: &State, q: usize) -> f32 {
        let w = &self.0;
        let p = &st.p[q];
        if st.over() {
            return p.vp as f32;
        }
        let round = st.round.max(1);
        let rounds = (6 - round) as f32; // rounds still to come after this one
        let now = self.values(rounds + if p.passed { -0.5 } else { 0.0 });
        let next = self.values((rounds - 1.0).max(0.0));
        let mut v = p.vp as f32;
        v += now.coin * p.coins as f32
            + now.tool * p.tools as f32
            + now.scholar * p.scholars as f32
            + now.book * p.books_total() as f32
            + (w[8] + w[9] * rounds) * p.bowl[2] as f32
            + w[10] * p.bowl[1] as f32;

        // income of the rounds to come
        if rounds > 0.0 {
            let (mut c, mut t, mut s, mut pw, mut b, vp) = st.income_of(q);
            let mut bonus = 0.0;
            if p.bonus != NONE {
                let (bc, bt, bs, bw, bb) = BONUS_INCOME[p.bonus as usize];
                c -= bc;
                t -= bt;
                s -= bs;
                pw -= bw;
                b -= bb;
                if p.passed || st.phase != PH_ACTION {
                    bonus = next.coin * bc as f32
                        + next.tool * bt as f32
                        + next.scholar * bs as f32
                        + next.power * bw as f32
                        + next.book * bb as f32
                        + match p.bonus {
                            RB_SPADE => 2.5,
                            RB_BRIDGE => 0.7,
                            RB_LEVEL => 1.0,
                            RB_GUILD => 1.5,
                            RB_SEND => 2.0,
                            RB_RIVER => 2.5,
                            RB_BIG => 4.0 * (st.count_kind(q, PALACE) + st.count_kind(q, UNIVERSITY)) as f32 + 1.0,
                            RB_SCHOOL => st.count_kind(q, SCHOOL) as f32,
                            _ => 0.0,
                        };
                }
            }
            let s = (s as f32).min(p.scholars_left() as f32 / rounds + 1.0);
            let one = next.coin * c as f32
                + next.tool * t as f32
                + next.scholar * s
                + next.power * (pw as f32).min(14.0)
                + next.book * b as f32
                + vp as f32;
            v += w[11] * rounds * one + w[33] * bonus;
        }

        // tracks
        let turns = rounds + 0.7;
        v += w[12] * p.tf as f32 * turns + w[13] * p.sail as f32 * turns;

        // science
        for d in 0..4 {
            let l = p.sci[d];
            v += w[14] * l as f32;
            if l >= 9 {
                v += w[16];
            }
            let above = (0..st.n()).filter(|&o| o != q && st.p[o].sci[d] > l).count();
            let same = (0..st.n()).filter(|&o| o != q && st.p[o].sci[d] == l).count();
            if l > 0 {
                v += w[15] * [8.0, 4.0, 2.0, 0.0, 0.0][above] / (1.0 + 0.4 * same as f32);
            }
        }
        v += w[17] * p.keys as f32;

        // area
        let area = st.area(q) as f32;
        v += w[18] * area;
        let above = (0..st.n()).filter(|&o| o != q && st.p[o].occ.count_ones() as f32 > area).count();
        v += w[19] * [18.0, 12.0, 6.0, 0.0, 0.0][above] * 0.5;

        // cities in the making
        if rounds >= 0.0 {
            let mut best = [0f32; 2];
            for &g in st.groups(q).iter() {
                if g & st.city != 0 {
                    continue;
                }
                let n = (g.count_ones() + (g & st.annex).count_ones()) as f32;
                let pw = st.power_sum(g) as f32;
                let need = if g & st.kinds[MONUMENT] != 0 {
                    2.0
                } else if g & st.kinds[UNIVERSITY] != 0 {
                    3.0
                } else {
                    4.0
                };
                let a = (n / need).min(1.0) * w[20] + (pw / 7.0).min(1.0) * w[21];
                if a > best[0] {
                    best = [a, best[0]];
                } else if a > best[1] {
                    best[1] = a;
                }
            }
            v += (best[0] + 0.5 * best[1]) * if rounds > 0.0 { 1.0 } else { 0.3 };
        }

        // room to grow
        let empty = st.targets(q, MODE_NORMAL);
        let easy = (empty & st.terr[(p.home % 7) as usize]).count_ones() as f32;
        let mut near = 0.0;
        for t in 0..7u8 {
            if spades_between(t, p.home % 7) == 1 {
                near += (empty & st.terr[t as usize]).count_ones() as f32;
            }
        }
        v += w[22] * (easy + 0.4 * near).min(4.0) * (turns / 6.0);

        // repeating actions
        let mut act = 0.0;
        let used = |s: usize| p.used >> s & 1 == 1;
        let mut add = |s: usize, own: bool, x: f32| {
            if own {
                act += x * (rounds + if used(s) || p.passed { 0.0 } else { 0.8 });
            }
        };
        add(S_PAL_TOOLS, p.palace_is(1), 2.0 * now.tool);
        add(S_PAL_SPADES, p.palace_is(2), 5.0);
        add(S_PAL_DOWN, p.palace_is(3), 4.0);
        add(S_PAL_GUILD, p.palace_is(4), 5.0);
        add(S_PAL_LEVELS, p.palace_is(6), 2.0);
        add(S_PAL_BOOK, p.palace_is(13), now.book + 3.0 * now.coin + 1.0);
        add(S_DEUS, p.has_innov(IN_DEUS), 2.5);
        add(S_PROF, p.has_innov(IN_PROF), now.scholar + 3.0);
        add(S_COMP_POWER, p.has_comp(CP_POWER), 4.0 * now.power);
        add(S_PHILO, p.faction == PHILOSOPHERS, now.book);
        add(S_PSYCH, p.faction == PSYCHICS, 5.0 * now.power);
        v += w[23] * act;

        // points when passing
        let passes = rounds + if p.passed { 0.0 } else { 0.9 };
        let mut pv = 0.0;
        if p.palace_is(7) {
            pv += 3.0 * st.count_kind(q, SCHOOL) as f32;
        }
        if p.has_innov(IN_TRADE) {
            pv += 2.0 * st.count_kind(q, GUILD) as f32;
        }
        if p.has_comp(CP_CITY) {
            pv += 2.0 * p.city_count() as f32 + 1.0;
        }
        if p.has_comp(CP_LOWEST) {
            pv += *p.sci.iter().min().unwrap() as f32 + 0.5;
        }
        v += w[24] * passes * pv;
        if p.bonus == RB_BIG && !p.passed && st.phase == PH_ACTION {
            v += 3.6 * (st.count_kind(q, PALACE) + st.count_kind(q, UNIVERSITY)) as f32;
        }
        v += w[25] * p.annex as f32;

        // books towards the next innovation
        if p.n_innov < 3 && rounds >= 0.0 {
            v += w[26] * (p.books_total() as f32 / 5.0).min(1.0) * 2.0;
        }
        v += w[27] * (p.palace_on as u8 as f32) * turns.min(3.0);
        v += w[28] * p.cnt[WORKSHOP] as f32
            + w[29] * p.cnt[GUILD] as f32
            + w[30] * p.cnt[SCHOOL] as f32
            + w[31] * p.cnt[UNIVERSITY] as f32;

        // neighbours give power
        let mut others: Mask = 0;
        for o in 0..st.n() {
            if o != q {
                others |= st.p[o].occ;
            }
        }
        v += w[32] * (p.occ & st.adjacent(others)).count_ones() as f32 * (turns / 6.0);
        v
    }
}

pub struct Heuristic {
    pub w: Weights,
    /// Positions one decision may look at.
    pub budget: usize,
    /// Temperature in points for choosing among the first actions (0 = best).
    pub temp: f32,
    left: usize,
    buf: Vec<Vec<u16>>,
}

impl Heuristic {
    pub fn new(w: Weights, budget: usize, temp: f32) -> Self {
        Heuristic { w, budget, temp, left: 0, buf: Vec::new() }
    }

    fn skip(&self, st: &State, a: usize, depth: usize) -> bool {
        // conversions other than power into scholars and books only pay off through auto-payment
        let conv = is_conversion(a);
        conv && (depth > 1 || a > A_CONV + 4 || st.round >= 6 && a != A_CONV + C_PW_SCHOLAR && depth > 0)
    }

    /// Best value player `q` can reach with the decisions still open this turn.
    fn best(&mut self, st: &State, q: usize, depth: usize) -> f32 {
        if st.over() || st.to_move() != q || st.top().kind == T_ENDTURN || depth > 7 || self.left == 0 {
            return self.w.eval(st, q);
        }
        let t = st.top();
        if t.kind == T_MAIN && t.a == 0 && depth > 0 && st.conv_min == 0 {
            return self.w.eval(st, q); // a new turn
        }
        if self.buf.len() <= depth {
            self.buf.resize(depth + 1, Vec::new());
        }
        let mut legal = std::mem::take(&mut self.buf[depth]);
        st.legal(&mut legal);
        let mut best = f32::NEG_INFINITY;
        for &a in &legal {
            if self.skip(st, a as usize, depth) {
                continue;
            }
            let mut c = st.clone();
            c.apply(a as usize);
            self.left = self.left.saturating_sub(1);
            best = best.max(self.best(&c, q, depth + 1));
        }
        if best == f32::NEG_INFINITY {
            best = self.w.eval(st, q);
        }
        self.buf[depth] = legal;
        best
    }

    /// Value of every legal action for the player to move.
    pub fn values(&mut self, st: &State, legal: &[u16]) -> Vec<f32> {
        let q = st.to_move();
        legal
            .iter()
            .map(|&a| {
                if self.skip(st, a as usize, 0) {
                    return f32::NEG_INFINITY;
                }
                self.left = (self.budget / legal.len()).max(4);
                let mut c = st.clone();
                c.apply(a as usize);
                self.best(&c, q, 1)
            })
            .collect()
    }

    pub fn choose(&mut self, st: &State, legal: &[u16], rng: &mut Rng) -> usize {
        if legal.len() == 1 {
            return legal[0] as usize;
        }
        let v = self.values(st, legal);
        let mut best = (0, f32::NEG_INFINITY);
        for (i, x) in v.into_iter().enumerate() {
            let x = if self.temp > 0.0 { x + self.temp * rng.gumbel() } else { x + 1e-4 * rng.unit() };
            if x > best.1 {
                best = (i, x);
            }
        }
        legal[best.0] as usize
    }
}
