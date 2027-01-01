//! Playing on from the best actions of a search.
//!
//! A search looks a few turns ahead and believes what the network says about the positions it
//! finds there. Where the network is wrong a longer search is wrong as well: 1,600 simulations
//! take away only a fifth of its own mistakes. So the best few actions are played on by the
//! network alone, without any search, for two more rounds: far enough for many of its mistakes
//! to show, and often enough for luck to even out.
//!
//! Measured on 2026-12-29 (`examples/rollout.rs`, `examples/onward.rs`):
//! - 160 positions of rounds 3 to 5, the best two actions of a search of 8,192 simulations, what
//!   really comes of them taken from 48 games each played on by small searches. Two rounds of 256
//!   such games choose another action in 40 % of them and gain .74±.19 points of margin per
//!   position; a search eight times as long gains .43±.19. 32 games bring three quarters of it.
//! - Whole games, 512 simulations and 16 games for each of two actions in rounds 3 to 5 against a
//!   search with as many evaluations (3,966): with 3 to 5 players +3.2±1.0 points, 1.16 times the
//!   wins (90 games), with two players -6.6±1.8, .60 times (30 games). In rounds 1 and 2
//!   with 3 to 5 players nothing was gained: -1.6±1.2 points, 1.05±.09 times the wins (120
//!   games). Not compared at the length of the helper's searches (about 100,000).
//!
//! In the draft and at the first buildings nothing helps as much (2026-12-30), but there the games
//! have to go on for longer:
//! - 177 decisions in which people chose otherwise than the network (`examples/versus.rs known=`);
//!   games between searches tell what came of both. How much better one was than the other goes
//!   with a search of 4,096 simulations by .54, with playing on for two rounds by .64, three .68,
//!   four .70, five .69 and to the end .70. Of 19 choices of people that were surely better the
//!   search finds 6 and playing on for four rounds or more 10 or 11.
//! - Whole games, playing on to the end there against a search with as many evaluations: +1.9±1.1
//!   points and 1.12±.07 times the wins in 200 games, two players +4.6±2.5, three +.8±2.4, four
//!   +3.2±1.8, five -1.2±2.1.
//!
//! Measured again on 2027-01-01 with a network that had learnt from 285 million samples (448M),
//! 1,024 simulations and 32 games for each of two actions:
//! - Whole games against a search with as many evaluations, 3 to 5 players. Rounds 3 to 5, two
//!   rounds on: -.7±.8 points, .96±.07 times the wins (128 games). What it gained in December is
//!   gone; it does no harm, and a longer search brings nothing there either. Rounds 1 and 2, four
//!   rounds on: -1.5±1.3 points, .88±.09 times the wins (112 games), so they stay without.
//! - 960 positions, what really comes of two actions taken from games between small searches: with
//!   it go a search of 8,192 simulations by .63, playing on to the end by .60, both together .69;
//!   in the draft and at the first buildings .65, .60 and .69.
use crate::late::{self, fill, sorted, Eval};
use crate::mcts::{decode, hide, Utility, PER_POINT};
use crate::plan::Enough;
use crate::rng::Rng;
use crate::state::*;
use std::ops::Range;

/// How actions are played on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct How {
    /// After how many more rounds the network is asked what the position is worth. A game has six.
    pub rounds: u8,
    /// How much of a difference between two actions is taken from the search, and how much from
    /// playing on.
    pub searched: f32,
    pub played: f32,
}

/// At the beginning of a turn. What really came of the actions says .54±.18 of the search and
/// .96±.12 of playing on with three and more players and a search of 65,000, but that was play
/// much like the network's own. Every mixture from .5 to 1.7 parts of the search to one gained
/// the same, so both count alike.
pub const TURN: How = How { rounds: 2, searched: 0.7, played: 0.7 };
/// In the draft, up to round 4: .71±.19 and .67±.10.
pub const DRAFT: How = How { rounds: 4, searched: 0.7, played: 0.7 };
/// At the first buildings the search tells little: .22±.48 and .92±.15.
pub const FIRST: How = How { rounds: 4, searched: 0.3, played: 1.0 };

struct Line {
    act: usize,
    /// Its place among the games of its action.
    game: usize,
    st: State,
    /// The same for all actions: they meet the same luck as long as they do the same.
    rng: Rng,
    legal: Vec<u16>,
    worth: Option<f32>,
}

fn spread<T: Send>(v: &mut [T], threads: usize, f: impl Fn(&mut T) + Sync) {
    if threads < 2 || v.len() < 48 {
        return v.iter_mut().for_each(f);
    }
    let each = v.len().div_ceil(threads);
    std::thread::scope(|s| {
        for part in v.chunks_mut(each) {
            let f = &f;
            s.spawn(move || part.iter_mut().for_each(f));
        }
    });
}

/// The position in which game number so and so begins: the same for all of them, unless the
/// player to move does not know all of it.
pub type Start<'a> = &'a (dyn Fn(usize) -> State + Sync);

/// What each of the actions is worth to the player to move, in points, in every one of the
/// games numbered `games`; those of the same number meet the same luck. They end when so many
/// more `rounds` have begun, or with the last one. Once `late` says so they end where they are,
/// all of them as many choices on. None: called off by `enough`.
#[allow(clippy::too_many_arguments)]
pub fn play_on(net: Eval, start: Start, acts: &[u16], games: Range<usize>, rounds: u8, threads: usize, enough: Enough, late: Enough, seed: u64) -> Option<Vec<Vec<f32>>> {
    let (me, n, until) = {
        let st = start(games.start);
        (st.to_move(), st.n(), st.round + rounds)
    };
    let main = |st: &State| st.phase == PH_ACTION && st.top().kind == T_MAIN;
    let mut open = Vec::with_capacity(acts.len() * games.len());
    for act in 0..acts.len() {
        for (game, k) in games.clone().enumerate() {
            let mut rng = Rng::new(seed ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut st = start(k);
            hide(&mut st, &mut rng);
            st.apply(acts[act] as usize);
            open.push(Line { act, game, st, rng, legal: vec![], worth: None });
        }
    }
    let mut worths = vec![vec![0.0; games.len()]; acts.len()];
    loop {
        // what is forced, up to the next choice or the end
        spread(&mut open, threads, |l| {
            while !l.st.over() {
                l.st.sensible(&mut l.legal);
                if l.legal.len() > 1 || l.st.round >= until && main(&l.st) {
                    return;
                }
                l.st.apply(l.legal[0] as usize);
            }
            l.worth = Some(late::worth(&l.st, me) / PER_POINT);
        });
        open.retain(|l| {
            l.worth.inspect(|&w| worths[l.act][l.game] = w);
            l.worth.is_none()
        });
        if open.is_empty() {
            return Some(worths);
        }
        if enough() {
            return None;
        }
        let stop = late();
        let mut said: Vec<Vec<u16>> = Vec::with_capacity(open.len());
        net(open.len(), &|k, row| fill(&open[k].st, &open[k].legal, row), &mut |_, out| said.push(out.to_vec()));
        let mut both: Vec<(&mut Line, Vec<u16>)> = open.iter_mut().zip(said).collect();
        spread(&mut both, threads, |(l, out)| {
            if stop || l.st.round >= until && main(&l.st) {
                l.worth = Some(Utility::default().of(&decode(&l.st, out), n)[me] / PER_POINT);
                return;
            }
            let mut list = Vec::new();
            sorted(&l.legal, out, &mut list);
            // the others scatter a little less than their policy, the player hardly at all
            let sharp = if l.st.to_move() == me { 4.0 } else { 1.5 };
            let mut best = (f32::MIN, 0);
            for x in &list {
                let v = sharp * x.0 + l.rng.gumbel();
                if v > best.0 {
                    best = (v, x.1);
                }
            }
            l.st.apply(best.1 as usize);
        });
        drop(both);
        open.retain(|l| {
            l.worth.inspect(|&w| worths[l.act][l.game] = w);
            l.worth.is_none()
        });
    }
}

/// How much better one is than the other, and the error of that, game by game, so that the luck
/// they share counts for nothing. One may have fewer games than the other.
fn between(one: &[f32], other: &[f32]) -> (f32, f32) {
    let n = one.len().min(other.len()).max(1) as f32;
    let m = one.iter().zip(other).map(|(a, b)| a - b).sum::<f32>() / n;
    let v = one.iter().zip(other).map(|(a, b)| (a - b - m).powi(2)).sum::<f32>() / (n - 1.0).max(1.0);
    (m, (v / n).sqrt())
}

/// An action that was played on.
#[derive(Clone, Debug)]
pub struct Tried {
    pub act: u16,
    /// Points better than the first action, by the search and by playing on together, and the
    /// error of that from the luck of the games.
    pub better: f32,
    pub err: f32,
    pub games: usize,
}

/// So many games at once: two rounds take about 110 answers of the network one after the other,
/// four from the draft on 200, so a few games take hardly less time than this.
const GAMES: usize = 192;
/// More games than this for one action tell nothing new: what is wrong then is wrong with the
/// network's play.
const ENOUGH: usize = 256;

/// Play the actions of a search on, `list` with what the search thinks of them, in points, the
/// one it would take first, in the way `how`. Those that fall behind are dropped and the rest
/// have the next games among themselves, until one is left, they have had enough, or time is up:
/// `hurry` tells whether to stop at once, `left` how many seconds there are.
#[allow(clippy::too_many_arguments)]
pub fn weigh(net: Eval, start: Start, list: &[(u16, f32)], how: How, threads: usize, hurry: Enough, left: &(dyn Fn() -> f32 + Sync), seed: u64) -> Vec<Tried> {
    let mut worths: Vec<Vec<f32>> = vec![vec![]; list.len()];
    let mut alive: Vec<usize> = (0..list.len()).collect();
    // by the search and by the games together, how much better is one than the other?
    let compare = |worths: &[Vec<f32>], a: usize, b: usize| {
        let (m, e) = between(&worths[a], &worths[b]);
        (how.searched * (list[a].1 - list[b].1) + how.played * m, how.played * e)
    };
    let (mut games, mut pace) = (0, 0.0);
    while alive.len() > 1 && games < ENOUGH && left() > 0.0 {
        // the same number for each, no more than there is time for
        let mut wave = (GAMES / alive.len()).min(ENOUGH - games);
        if pace > 0.0 && left() < pace {
            wave = (wave as f32 * left() / pace) as usize;
        }
        if wave < 8 {
            break;
        }
        let begun = std::time::Instant::now();
        let acts: Vec<u16> = alive.iter().map(|&k| list[k].0).collect();
        // games that take too long say what they are worth where they have come to
        let late = || left() <= 0.0;
        let Some(more) = play_on(net, start, &acts, games..games + wave, how.rounds, threads, hurry, &late, seed) else { break };
        pace = begun.elapsed().as_secs_f32();
        alive.iter().zip(more).for_each(|(&k, w)| worths[k].extend(w));
        games += wave;
        let lead = *alive.iter().max_by(|&&a, &&b| compare(&worths, a, b).0.total_cmp(&0.0)).unwrap();
        alive.retain(|&k| {
            let (behind, err) = compare(&worths, lead, k);
            k == lead || behind < 2.0 * err
        });
    }
    if games == 0 {
        return vec![];
    }
    // the best of those left, the others behind it as far as they were seen
    let lead = *alive.iter().max_by(|&&a, &&b| compare(&worths, a, b).0.total_cmp(&0.0)).unwrap();
    let first = compare(&worths, lead, 0).0;
    let mut tried: Vec<Tried> = (0..list.len())
        .map(|k| {
            let (behind, err) = compare(&worths, lead, k);
            Tried { act: list[k].0, better: first - behind.max(0.0), err, games: worths[k].len() }
        })
        .collect();
    tried.sort_by(|a, b| b.better.total_cmp(&a.better));
    // of equals the one that was found to be best comes first
    let i = tried.iter().position(|t| t.act == list[lead].0).unwrap();
    tried[..=i].rotate_right(1);
    tried
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::Gpu;
    use crate::think::evaluate;

    fn position(seed: u64, round: u8) -> State {
        let mut rng = Rng::new(seed);
        let players = 2 + (seed % 4) as u8;
        let mut st = State::from_setup(&Setup::random(Config { players, draft: 3, map: (players == 2) as u8, exp: (seed % 2) as u8 }, &mut rng));
        let mut legal = vec![];
        loop {
            st.legal(&mut legal);
            if st.round == round && st.phase == PH_ACTION && st.top().kind == T_MAIN && legal.len() > 3 {
                return st;
            }
            st.apply(legal[rng.below(legal.len())] as usize);
        }
    }

    /// The same games whether they are played in one go or in parts, by one thread or by many,
    /// and the same luck for all actions; the last round ends with the result.
    #[test]
    fn games_do_not_depend_on_company() {
        let gpu = Gpu::dummy(32, 2);
        let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| evaluate(&gpu, n, row, seen);
        for seed in 0..4 {
            let st = position(seed, 3 + (seed % 3) as u8);
            let mut legal = vec![];
            st.legal(&mut legal);
            let acts = [legal[1], legal[2], legal[1]];
            let all = play_on(&mut net, &|_| st.clone(), &acts, 0..20, 2, 4, &|| false, &|| false, 9).unwrap();
            assert!(all.iter().all(|w| w.len() == 20 && w.iter().all(|x| x.is_finite())));
            assert_eq!(all[0], all[2]);
            assert_ne!(all[0], all[1]);
            let one = play_on(&mut net, &|_| st.clone(), &acts[1..2], 0..12, 2, 1, &|| false, &|| false, 9).unwrap();
            let two = play_on(&mut net, &|_| st.clone(), &acts[1..2], 12..20, 2, 1, &|| false, &|| false, 9).unwrap();
            assert_eq!(all[1], [&one[0][..], &two[0]].concat());
            assert!(play_on(&mut net, &|_| st.clone(), &acts, 0..4, 2, 1, &|| true, &|| false, 9).is_none());
            // out of time at once: what the network says about where the actions lead
            let calls = std::cell::Cell::new(0);
            let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| {
                calls.set(calls.get() + 1);
                evaluate(&gpu, n, row, seen)
            };
            let cut = play_on(&mut net, &|_| st.clone(), &acts, 0..4, 2, 1, &|| false, &|| true, 9).unwrap();
            assert!(calls.get() == 1 && cut.iter().flatten().all(|x| x.is_finite()));
        }
    }

    /// Every game may begin in a position of its own.
    #[test]
    fn games_begin_where_they_are_told() {
        let gpu = Gpu::dummy(32, 2);
        let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| evaluate(&gpu, n, row, seen);
        let st = position(2, 4);
        let mut legal = vec![];
        st.legal(&mut legal);
        let me = st.to_move();
        let rich = |k: usize| {
            let mut s = st.clone();
            s.p[me].vp += 50 * (k % 2) as i16;
            s
        };
        let plain = play_on(&mut net, &|_| st.clone(), &legal[1..2], 0..6, 2, 1, &|| false, &|| false, 9).unwrap();
        let mixed = play_on(&mut net, &rich, &legal[1..2], 0..6, 2, 1, &|| false, &|| false, 9).unwrap();
        for k in 0..6 {
            assert_eq!(plain[0][k] == mixed[0][k], k % 2 == 0, "game {k}");
        }
    }

    /// All actions come back, the best first, measured from the first of the list; an action the
    /// search is sure about stays, and without time there is nothing to say.
    #[test]
    fn weighing_keeps_the_order() {
        let gpu = Gpu::dummy(32, 2);
        let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| evaluate(&gpu, n, row, seen);
        let st = position(1, 4);
        let mut legal = vec![];
        st.legal(&mut legal);
        let list = [(legal[1], 3.0), (legal[2], 2.9), (legal[3], 2.5)];
        let tried = weigh(&mut net, &|_| st.clone(), &list, TURN, 2, &|| false, &|| 60.0, 5);
        assert_eq!(tried.len(), 3);
        assert!(tried.windows(2).all(|w| w[0].better >= w[1].better) && tried[0].better >= 0.0);
        assert_eq!(tried.iter().find(|t| t.act == legal[1]).unwrap().better, 0.0);
        assert!(tried.iter().all(|t| (GAMES / 3..=ENOUGH).contains(&t.games)));
        let sure = weigh(&mut net, &|_| st.clone(), &[(legal[1], 900.0), (legal[2], 0.0)], TURN, 2, &|| false, &|| 60.0, 5);
        assert!(sure[0].act == legal[1] && sure[0].games == GAMES / 2);
        assert!(weigh(&mut net, &|_| st.clone(), &list, TURN, 2, &|| true, &|| 60.0, 5).is_empty());
        assert!(weigh(&mut net, &|_| st.clone(), &list, TURN, 2, &|| false, &|| 0.0, 5).is_empty());
    }
}
