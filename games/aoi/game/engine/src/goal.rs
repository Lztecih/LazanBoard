//! Saving up, seen as a choice of its own.
//!
//! A search looks a few actions ahead. That the goods kept now pay for a tile
//! or a Palace in the next round lies beyond that, so it only knows of it what
//! the network guesses. Here every such purchase is a plan. The network plays
//! the rest of this round and all of the next one out for everybody: as it
//! likes, and once more for each plan, in which the one who plans leaves alone
//! what the purchase still needs and makes it when it can be paid. If the
//! positions after that look better than those without a plan, saving up is
//! the better choice, and one that can be shown.
//!
//! It has to be compared every time. In 3000 positions of rounds 1 to 3 players
//! who always saved up for their Palace ended 8.6 points worse than those who
//! did as they liked. Where the plan looked better than no plan (one position
//! in eight) they ended 2.6±0.9 points better and won 0.97 instead of 0.70 of a
//! fair share (2026-12-29). Plans for innovation tiles, Schools, Universities
//! and tracks that looked better were not, so only the Palace is asked about.

use crate::acts::settle;
use crate::after;
use crate::data::*;
use crate::late::{fill, sorted, Eval};
use crate::mcts::{decode, exact, Utility, PER_POINT};
use crate::plan::Enough;
use crate::rng::Rng;
use crate::state::*;

/// What a purchase takes.
struct Price {
    tools: i16,
    coins: i16,
    scholars: i16,
    fixed: [u8; 4],
    any: u8,
}

/// The price of a purchase, a class of actions of `after`, with the Guild or
/// School that has to come first. None: it cannot be had (any more), or is
/// nothing to save for.
fn price(st: &State, me: usize, class: usize) -> Option<Price> {
    let p = &st.p[me];
    let goods = |tools, coins, scholars| Some(Price { tools, coins, scholars, fixed: [0; 4], any: 0 });
    if let Some(i) = after::tile_of(class) {
        if st.innov_at[i] == NONE || p.n_innov >= 3 {
            return None;
        }
        let (fixed, any, coins) = st.innovation_cost(me, i)?;
        return Some(Price { tools: 0, coins, scholars: 0, fixed, any });
    }
    let has = |k| st.own_kind(me, k);
    // a Workshop that has to become a Guild first
    let guild = || {
        let near = st.guild_is_cheap(me);
        (has(WORKSHOP) && p.cnt[GUILD] < SUPPLY[GUILD]).then_some(if near { 3 } else { 6 })
    };
    match after::name_of(class) {
        "palace" if p.palace_on || p.cnt[PALACE] >= SUPPLY[PALACE] => None,
        "palace" if has(GUILD) => goods(4, 6, 0),
        "palace" => guild().and_then(|c| goods(6, 6 + c, 0)),
        "school" if p.cnt[SCHOOL] >= SUPPLY[SCHOOL] => None,
        "school" if has(GUILD) => goods(3, 5, 0),
        "school" => guild().and_then(|c| goods(5, 5 + c, 0)),
        "university" if p.cnt[UNIVERSITY] >= SUPPLY[UNIVERSITY] || !has(SCHOOL) => None,
        "university" => goods(5, 8, 0),
        "sail" if p.sail < 3 => goods(0, 4, 1),
        "terra" if p.tf < 2 => goods(1, st.terra_coins(me), 1),
        _ => None,
    }
}

/// Tools and coins for the own Palace, with the Guild that has to come first.
pub fn palace_price(st: &State, me: usize) -> Option<(i16, i16)> {
    price(st, me, after::class_of("palace")).map(|p| (p.tools, p.coins))
}

/// What these goods lack for a price, in power: five for a book or a scholar,
/// three for a tool and one for a coin; `books` more of any kind are coming.
fn lack(price: &Price, p: &Player, books: u8) -> i16 {
    let short: u8 = (0..4).map(|d| price.fixed[d].saturating_sub(p.books[d])).sum();
    let spare: u8 = (0..4).map(|d| p.books[d].saturating_sub(price.fixed[d])).sum();
    let missing = (short + price.any.saturating_sub(spare)).saturating_sub(books);
    5 * (missing as i16 + (price.scholars - p.scholars as i16).max(0))
        + 3 * (price.tools - p.tools).max(0)
        + (price.coins - p.coins).max(0)
}

/// What a player will still lack for a purchase when the next round begins if
/// nothing is spent on other things, less the power at hand. None: it cannot
/// be had.
pub fn short(st: &State, me: usize, class: usize) -> Option<f32> {
    let price = price(st, me, class)?;
    let mut p = st.p[me].clone();
    let mut books = 0;
    if st.round < 6 {
        let (mut coins, mut tools, mut scholars, mut power, mut b, _) = st.income_of(me);
        if !p.passed && p.bonus != NONE {
            // that tile is given back before the next income
            let (c, t, s, w, k) = BONUS_INCOME[p.bonus as usize];
            coins -= c;
            tools -= t;
            scholars -= s;
            power -= w;
            b -= k;
        }
        p.coins += coins;
        p.tools += tools;
        p.scholars += scholars.min(p.scholars_left());
        p.gain_power(power);
        books = b;
    }
    Some((lack(&price, &p, books) - p.power_cap()).max(0) as f32)
}

/// Can it be paid right now, if need be after conversions?
pub fn ready(st: &State, me: usize, class: usize) -> bool {
    price(st, me, class).is_some_and(|x| lack(&x, &st.p[me], 0) <= st.p[me].power_cap())
}

/// Is this a conversion the purchase needs before it can be made?
fn toward(st: &State, me: usize, class: usize, act: u16) -> bool {
    if !is_conversion(act as usize) {
        return false;
    }
    let mut b = st.clone();
    b.apply(act as usize);
    match (price(st, me, class), price(&b, me, class)) {
        (Some(x), Some(y)) => lack(&y, &b.p[me], 0) < lack(&x, &st.p[me], 0),
        _ => false,
    }
}

/// Does this action leave alone what the purchase needs? One that ends the
/// round for the player does.
pub fn keeps(st: &State, me: usize, class: usize, act: u16, legal: &mut Vec<u16>) -> bool {
    let Some(before) = short(st, me, class) else { return true };
    let mut b = st.clone();
    b.apply(act as usize);
    if b.over() || b.round != st.round || is_pass(act as usize) {
        return true;
    }
    settle(&mut b, me, st.round, legal);
    short(&b, me, class).is_some_and(|x| x <= before + 0.01)
}

/// What saving up says about an action of the player to move: 1 for it, -1
/// against it.
pub fn fits(st: &State, act: u16, class: usize, calm: bool) -> f32 {
    let me = st.to_move();
    let Some(before) = short(st, me, class) else { return 0.0 };
    match st.top().kind {
        T_MAIN if after::class(st, act) == Some(class) => !calm as u8 as f32,
        T_MAIN if is_pass(act as usize) => -(ready(st, me, class) as u8 as f32),
        T_MAIN if keeps(st, me, class, act, &mut Vec::new()) => {
            // conversions that lead to it, if it can be paid now
            (!calm && ready(st, me, class) && toward(st, me, class, act)) as u8 as f32
        }
        T_MAIN => -1.0,
        T_GAINBOOK => {
            let mut b = st.clone();
            b.apply(act as usize);
            0.3 * short(&b, me, class).is_some_and(|x| x < before) as u8 as f32
        }
        _ => 0.0,
    }
}

/// Everything a player could save up for here, with what is missing.
pub fn goals(st: &State, me: usize) -> Vec<(usize, f32)> {
    let mut list: Vec<(usize, f32)> = (0..after::CLASSES).filter_map(|c| short(st, me, c).map(|s| (c, s))).collect();
    list.sort_by(|a, b| a.1.total_cmp(&b.1));
    list
}

/// How far to go.
#[derive(Clone, Copy, Debug)]
pub struct Effort {
    /// Games played out per plan at first, and more of them for the plans that
    /// are kept.
    pub lines: usize,
    pub keep: usize,
    pub more: usize,
    /// Goals that lack more than this, as in `short`, are left out.
    pub far: f32,
    /// Only this purchase, if any.
    pub only: Option<usize>,
    /// After the first games only plans go on that may still be better than
    /// this, in points.
    pub least: Option<f32>,
}

/// A goal that lacks more than this by the next round is too far away.
pub const FAR: f32 = 15.0;
/// So much better, in points and in errors, has a plan to look to be taken. Of
/// those that promised one or two points nothing was left when played.
const LEAST: f32 = 2.0;
const SURE: f32 = 1.5;

/// No plan counts for more points than this. Played out to the end of the game,
/// plans that promised 3, 5 and 12 points were all worth 4 to 5 (299 plans, each
/// played with and without).
const MOST: f32 = 5.0;

impl Effort {
    /// Is the own Palace worth saving up for? With `games` played out per plan,
    /// `first` of them before it is asked whether to go on.
    pub fn palace(first: usize, games: usize) -> Effort {
        let lines = first.min(games);
        Effort { lines, keep: 2, more: games - lines, far: FAR, only: Some(after::class_of("palace")), least: Some(LEAST) }
    }
}

/// Could the player to move have to decide whether to save up for the Palace?
pub fn open_question(st: &State) -> bool {
    let class = after::class_of("palace");
    (1..6).contains(&st.round) && st.top().kind == T_MAIN && short(st, st.to_move(), class).is_some_and(|x| x <= FAR)
}

/// The best plan, if it is clearly better than none, as something a search can
/// take into account: what does not go with it looks as much worse as the plan
/// promised to be better, up to `MOST`. The search may still know something better.
pub fn wish(st: &State, ways: &[Way]) -> Option<(after::Wish, Way)> {
    let best = ways.iter().max_by(|a, b| a.points.total_cmp(&b.points))?;
    let good = best.points >= LEAST && best.points >= SURE * best.err;
    let until = (st.round + 1).min(6);
    good.then(|| (after::Wish { class: best.class, points: best.points.min(MOST), save: true, until, calm: !best.eager, known: true }, best.clone()))
}

/// One plan and what comes of it.
#[derive(Clone, Debug)]
pub struct Way {
    pub class: usize,
    /// Bought at once when it can be paid, or when the network feels like it
    /// but before the round ends.
    pub eager: bool,
    /// Points better than without a plan, and the error of that.
    pub points: f32,
    pub err: f32,
    /// Share of the games in which it was bought, and how many there were.
    pub got: f32,
    pub lines: usize,
}

/// A position from which plans are made.
pub struct Spot {
    pub st: State,
    pub me: usize,
}

struct Line {
    spot: usize,
    /// Number of the plan among those of the position, 0 for none.
    plan: usize,
    st: State,
    class: usize,
    eager: bool,
    /// The same for all plans: they meet the same luck as long as they do the same.
    rng: Rng,
    until: u8,
    got: bool,
    worth: f32,
}

/// What an outcome is worth to a player, in points.
fn worth(v: &crate::mcts::Outcome, n: usize, me: usize) -> f32 {
    Utility::default().of(v, n)[me] / PER_POINT
}

/// Play all lines to the start of the round after `until`.
fn play_out(net: Eval, spots: &[Spot], lines: &mut [Line], enough: Enough) -> bool {
    let mut legal: Vec<Vec<u16>> = vec![vec![]; lines.len()];
    let mut open: Vec<usize> = (0..lines.len()).collect();
    loop {
        let threads = if open.len() > 64 { 6 } else { 1 };
        // forced moves, and purchases of those who buy at once
        let step = |l: &mut Line, legal: &mut Vec<u16>| {
            let me = spots[l.spot].me;
            while !l.st.over() {
                if l.st.round > l.until && l.st.phase == PH_ACTION && l.st.top().kind == T_MAIN {
                    l.st.legal(legal);
                    return;
                }
                l.st.sensible(legal);
                let main = l.plan > 0 && !l.got && l.st.to_move() == me && l.st.top().kind == T_MAIN;
                let buys = |a: &&u16| after::class(&l.st, **a) == Some(l.class);
                let buy = legal.iter().find(buys).copied().filter(|_| main && l.eager);
                let a = match buy {
                    Some(a) if legal.iter().filter(buys).count() == 1 => a,
                    Some(_) => {
                        // of several the network chooses one
                        let (st, class) = (&l.st, l.class);
                        legal.retain(|&a| after::class(st, a) == Some(class));
                        return;
                    }
                    None if main && l.eager && ready(&l.st, me, l.class) => {
                        match legal.iter().find(|&&a| toward(&l.st, me, l.class, a)) {
                            Some(&a) => a,
                            None if legal.len() == 1 => legal[0],
                            None => return,
                        }
                    }
                    None if legal.len() == 1 => legal[0],
                    None => return,
                };
                l.got |= main && after::class(&l.st, a) == Some(l.class);
                l.st.apply(a as usize);
            }
        };
        let mut todo: Vec<(&mut Line, &mut Vec<u16>)> = lines.iter_mut().zip(legal.iter_mut()).collect();
        // only those still open
        let mut keep = vec![false; todo.len()];
        open.iter().for_each(|&i| keep[i] = true);
        let mut k = 0;
        todo.retain(|_| {
            k += 1;
            keep[k - 1]
        });
        let each = todo.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for part in todo.chunks_mut(each) {
                let mut work = move || part.iter_mut().for_each(|(l, g)| step(l, g));
                if threads == 1 {
                    work();
                } else {
                    s.spawn(work);
                }
            }
        });
        open.retain(|&i| {
            let l = &mut lines[i];
            if l.st.over() {
                l.worth = worth(&exact(&l.st), l.st.n(), spots[l.spot].me);
            }
            !l.st.over()
        });
        if open.is_empty() {
            return true;
        }
        if enough() {
            return false;
        }
        // what the network says, then every line goes on by itself
        let mut said: Vec<Vec<u16>> = Vec::with_capacity(open.len());
        net(open.len(), &|k, row| fill(&lines[open[k]].st, &legal[open[k]], row), &mut |_, out| said.push(out.to_vec()));
        let go = |l: &mut Line, legal: &mut Vec<u16>, out: &[u16]| -> bool {
            let me = spots[l.spot].me;
            if l.st.round > l.until && l.st.phase == PH_ACTION && l.st.top().kind == T_MAIN {
                l.worth = worth(&decode(&l.st, out), l.st.n(), me);
                return true;
            }
            let mut list = Vec::new();
            sorted(legal, out, &mut list);
            let own = l.st.to_move() == me;
            // the others scatter a little less than their policy
            let sharp = if own { 4.0 } else { 1.5 };
            list.iter_mut().for_each(|x| x.0 = sharp * x.0 + l.rng.gumbel());
            list.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut a = list[0].1;
            if own && l.plan > 0 && !l.got {
                match l.st.top().kind {
                    T_MAIN => {
                        let (st, class) = (&l.st, l.class);
                        let buy = list.iter().map(|x| x.1).find(|&a| after::class(st, a) == Some(class));
                        // what leads to it, if it can be paid now
                        let on = buy.or_else(|| {
                            let now = ready(st, me, class);
                            list.iter().map(|x| x.1).find(|&a| now && toward(st, me, class, a))
                        });
                        let mut room = Vec::new();
                        for x in &list {
                            // not without it into the next round
                            let x = if is_pass(x.1 as usize) { on.unwrap_or(x.1) } else { x.1 };
                            if on == Some(x) || keeps(st, me, class, x, &mut room) {
                                a = x;
                                break;
                            }
                        }
                        l.got = buy == Some(a);
                    }
                    T_GAINBOOK => {
                        let left = |a: u16| {
                            let mut b = l.st.clone();
                            b.apply(a as usize);
                            short(&b, me, l.class).unwrap_or(0.0)
                        };
                        // the first of those that help most
                        let best = list.iter().map(|x| left(x.1)).fold(f32::MAX, f32::min);
                        a = list.iter().map(|x| x.1).find(|&a| left(a) <= best).unwrap_or(a);
                    }
                    _ => {}
                }
            }
            l.st.apply(a as usize);
            false
        };
        let mut todo: Vec<(&mut Line, &mut Vec<u16>)> = lines.iter_mut().zip(legal.iter_mut()).collect();
        let mut keep = vec![false; todo.len()];
        open.iter().for_each(|&i| keep[i] = true);
        let mut k = 0;
        todo.retain(|_| {
            k += 1;
            keep[k - 1]
        });
        let mut over = vec![false; open.len()];
        std::thread::scope(|s| {
            for ((part, said), over) in todo.chunks_mut(each).zip(said.chunks(each)).zip(over.chunks_mut(each)) {
                let work = move || {
                    for (((l, g), out), over) in part.iter_mut().zip(said).zip(over) {
                        *over = go(l, g, out);
                    }
                };
                if threads == 1 {
                    work();
                } else {
                    s.spawn(work);
                }
            }
        });
        let mut k = 0;
        open.retain(|_| {
            k += 1;
            !over[k - 1]
        });
    }
}

fn mean(v: &[f32]) -> (f32, f32) {
    let n = v.len().max(1) as f32;
    let m = v.iter().sum::<f32>() / n;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (n - 1.0).max(1.0) / n).sqrt())
}

/// Compare the plans in each of the positions, best first. Empty where there
/// is nothing to save for, or if that would have taken too long.
pub fn look(net: Eval, spots: &[Spot], how: Effort, enough: Enough, rng: &mut Rng) -> Vec<Vec<Way>> {
    let plans: Vec<Vec<(usize, bool)>> = spots
        .iter()
        .map(|s| {
            let list = goals(&s.st, s.me).into_iter().filter(|g| g.1 <= how.far && how.only.is_none_or(|c| c == g.0));
            list.flat_map(|(c, _)| [(c, true), (c, false)]).collect()
        })
        .collect();
    let seeds: Vec<u64> = spots.iter().map(|_| rng.next()).collect();
    // worth by position, plan (0: none) and game
    let mut worths: Vec<Vec<Vec<f32>>> = plans.iter().map(|p| vec![vec![]; p.len() + 1]).collect();
    let mut got: Vec<Vec<usize>> = plans.iter().map(|p| vec![0; p.len() + 1]).collect();
    let mut kept: Vec<Vec<usize>> = plans.iter().map(|p| (1..=p.len()).collect()).collect();
    // up to three times as many each time, so that something is known if it takes too long
    let mut ends = vec![how.lines];
    while ends[ends.len() - 1] < how.lines + how.more {
        let last = ends[ends.len() - 1];
        ends.push(if how.least.is_some() { (3 * last).min(how.lines + how.more) } else { how.lines + how.more });
    }
    for (k, &to) in ends.iter().enumerate() {
        let from = if k > 0 { ends[k - 1] } else { 0 };
        let mut lines = Vec::new();
        for (i, s) in spots.iter().enumerate().filter(|x| !kept[x.0].is_empty()) {
            for plan in std::iter::once(0).chain(kept[i].iter().copied()) {
                let (class, eager) = if plan > 0 { plans[i][plan - 1] } else { (0, false) };
                for k in from..to {
                    let rng = Rng::new(seeds[i] ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let until = (s.st.round + 1).min(6);
                    lines.push(Line { spot: i, plan, st: s.st.clone(), class, eager, rng, until, got: false, worth: 0.0 });
                }
            }
        }
        if lines.is_empty() || !play_out(net, spots, &mut lines, enough) {
            break;
        }
        for l in &lines {
            worths[l.spot][l.plan].push(l.worth);
            got[l.spot][l.plan] += l.got as usize;
        }
        for i in 0..spots.len() {
            let gain = |p: usize| mean(&worths[i][p]).0;
            kept[i].sort_by(|&a, &b| gain(b).total_cmp(&gain(a)));
            // the same purchase in both manners is one goal
            kept[i].truncate(how.keep);
            if let Some(least) = how.least {
                let off = |p: usize| mean(&worths[i][p].iter().zip(&worths[i][0]).map(|(a, b)| a - b).collect::<Vec<_>>());
                kept[i].retain(|&p| {
                    let (points, err) = off(p);
                    points + 1.5 * err >= least
                });
            }
        }
    }
    (0..spots.len())
        .map(|i| {
            let plain = &worths[i][0];
            let mut ways: Vec<Way> = kept[i]
                .iter()
                .filter(|&&p| worths[i][p].len() == plain.len() && !plain.is_empty())
                .map(|&p| {
                    let d: Vec<f32> = worths[i][p].iter().zip(plain).map(|(a, b)| a - b).collect();
                    let (points, err) = mean(&d);
                    let (class, eager) = plans[i][p - 1];
                    Way { class, eager, points, err, got: got[i][p] as f32 / d.len() as f32, lines: d.len() }
                })
                .collect();
            ways.sort_by(|a, b| b.points.total_cmp(&a.points));
            ways
        })
        .collect()
}
