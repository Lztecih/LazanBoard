//! The new tiles of "Future & Past", tested from the words of the rules and
//! not from the code: competencies C13 to C17, Palaces 18 to 20, innovations
//! I19 to I21, book actions B7 to B9, bonus tiles k, l, m, city tile CT8, the
//! deal, and how all of them meet the pieces of the base game.

use super::*;
use crate::hex::{bridge_between, name, parse};
use crate::trace::{ask, describe};
use std::collections::{BTreeMap, BTreeSet};

// -------------------------------------------------------------- positions ----
fn at(s: &str) -> usize {
    parse(s).unwrap_or_else(|| panic!("no hex {s}"))
}

fn hexes(s: &str) -> Mask {
    s.split_whitespace().fold(0, |m, x| m | bit(at(x)))
}

/// An empty map in round 2 with every new piece in the game. All players still
/// have a turn, the seat returned is to move: an Inventor in the Desert. The
/// others are Monks. Neither has anything special after the setup. Everybody
/// has 12 tools, 40 coins, 2 scholars, 20 points and all power in bowl I, and
/// neither the round nor a bonus tile pays for anything.
fn table(n: u8) -> (State, usize) {
    let cfg = Config { players: n, draft: DRAFT_STANDARD, map: 0, exp: 2 };
    let mut st = State::new(cfg, &mut Rng::new(11 + n as u64));
    let mut legal = Vec::new();
    while st.phase != PH_ACTION {
        st.legal(&mut legal);
        st.apply(legal[0] as usize);
    }
    let q = st.to_move();
    let n = n as usize;
    st.terr = st.m().terr;
    st.kinds = [0; KINDS];
    (st.neutral, st.annex, st.city, st.fresh) = (0, 0, 0, 0);
    (st.n_bridge, st.white, st.bridge_owner) = (0, NONE, [NONE; 16]);
    (st.city_left, st.top12, st.slots) = ([3; XCITY], [NONE; 4], if n == 2 { [2; 4] } else { [0; 4] });
    (st.used_power, st.used_book, st.round) = (0, 0, 2);
    (st.round_tiles, st.final_tile) = ([10; 6], 3);
    st.bonus_coins = [0; XBONUS];
    st.bonus = 1 << RB_BRIDGES | 1 << RB_WORKSHOPS | 1 << RB_CHRONO;
    for c in 0..XCOMP {
        st.comp_left[c] = if st.comp_at[c] == NONE { 0 } else { 4 };
    }
    for k in 0..n {
        let i = (q + k) % n;
        let mut p = Player::new();
        p.faction = if k == 0 { INVENTORS } else { MONKS };
        p.home = [DESERT, FOREST, MOUNTAIN, WASTELAND, SWAMP][k];
        p.bonus = [RB_COINS, RB_POWER, RB_BIG, RB_SEND, RB_GUILD][k];
        (p.tools, p.coins, p.scholars, p.bowl) = (12, 40, 2, [12, 0, 0]);
        st.p[i] = p;
    }
    assert!((CP_LOCK..XCOMP).all(|c| st.comp_left[c] == 4), "a new competency is missing");
    assert!((IN_PONTE..XINNOV).all(|i| st.innov_at[i] != NONE), "a new innovation is missing");
    st.check().unwrap();
    (st, q)
}

/// Puts buildings on the map without any effect, each on home terrain:
/// "E1 W, E2 Gn" is a Workshop on E1 and a neutral Guild on E2.
fn build(st: &mut State, q: usize, what: &str) {
    for w in what.split(", ") {
        let (hex, kind) = w.split_once(' ').unwrap();
        let k = "WGSUPTM".find(&kind[..1]).unwrap();
        st.set_terrain(at(hex), st.p[q].home);
        st.put(q, at(hex), k, k >= TOWER || kind.ends_with('n'));
    }
}

/// Makes empty hexes home terrain of the player.
fn native(st: &mut State, q: usize, what: &str) {
    for x in Bits(hexes(what)) {
        st.set_terrain(x, st.p[q].home);
    }
}

/// Lays bridges on printed places without any effect.
fn span(st: &mut State, q: usize, what: &str) {
    for w in what.split(", ") {
        let (a, b) = w.split_once('-').unwrap();
        let (i, d) = bridge_between(at(a), at(b)).unwrap();
        assert!(st.m().bridge_river[d] >> i & 1 == 1, "no printed place {w}");
        let k = st.n_bridge as usize;
        st.bridge[k] = (i as u8, bridge_target(i, d).unwrap() as u8);
        st.bridge_owner[k] = q as u8;
        st.n_bridge += 1;
        st.p[q].bridges += 1;
    }
}

/// The same with the White Bridge.
fn span_white(st: &mut State, q: usize, what: &str) {
    span(st, q, what);
    st.white = q as u8;
}

fn bonus(st: &mut State, q: usize, b: u8) {
    let old = st.p[q].bonus;
    if let Some(r) = (0..st.n()).find(|&r| st.p[r].bonus == b) {
        st.p[r].bonus = old;
    } else if st.bonus >> b & 1 == 1 {
        st.bonus ^= 1 << b | 1 << old;
    }
    st.p[q].bonus = b;
}

/// A competency the player has had for a while.
fn own(st: &mut State, q: usize, c: usize) {
    st.p[q].comps |= 1 << c;
    st.comp_left[c] = st.comp_left[c].saturating_sub(1);
}

/// An innovation the player has had for a while.
fn invented(st: &mut State, q: usize, i: usize) {
    st.p[q].innov |= 1 << i;
    st.p[q].n_innov += 1;
    st.innov_at[i] = NONE;
}

/// A Palace tile at work; the building itself does not matter.
fn palace(st: &mut State, q: usize, tile: u8) {
    (st.p[q].palace, st.p[q].palace_on) = (tile, true);
    st.palaces &= !(1 << tile);
}

/// City tiles with their keys.
fn city_tiles(st: &mut State, q: usize, tiles: &[usize]) {
    for &i in tiles {
        st.p[q].cities[i] += 1;
        st.p[q].keys += 1;
        st.city_left[i] -= 1;
    }
}

/// Moves competency `c` to a place of the display.
fn place(st: &mut State, c: usize, disc: usize, row: usize) {
    let to = (3 * disc + row) as u8;
    let other = st.comp_at.iter().position(|&x| x == to).unwrap();
    st.comp_at[other] = st.comp_at[c];
    st.comp_at[c] = to;
}

/// Projections of a player that lie there since an earlier turn.
fn projections(st: &mut State, q: usize, what: &str) {
    st.p[q].chrono |= hexes(what);
}

fn sum(p: &Player) -> i16 {
    p.books_total() as i16
}

// ----------------------------------------------------------------- moves ----
fn offers(st: &State) -> Vec<String> {
    let mut legal = Vec::new();
    st.legal(&mut legal);
    legal.iter().map(|&a| describe(st, a as usize)).collect()
}

fn can(st: &State, what: &str) -> bool {
    offers(st).iter().any(|x| x == what)
}

/// The offers that begin with a word, without that word.
fn named(st: &State, word: &str) -> BTreeSet<String> {
    offers(st).iter().filter_map(|x| x.strip_prefix(word)).map(|x| x.trim().to_string()).collect()
}

fn set(what: &str) -> BTreeSet<String> {
    what.split_whitespace().map(|x| x.to_string()).collect()
}

fn act(st: &mut State, what: &str) {
    let mut legal = Vec::new();
    st.legal(&mut legal);
    let a = legal.iter().find(|&&a| describe(st, a as usize) == what);
    let a = *a.unwrap_or_else(|| panic!("{what} is not possible at \"{}\": {:?}", ask(st.top()), offers(st)));
    st.apply(a as usize);
    st.check().unwrap_or_else(|e| panic!("after {what}: {e}"));
}

fn acts(st: &mut State, what: &[&str]) {
    for w in what {
        act(st, w);
    }
}

fn asked(st: &State) -> &'static str {
    ask(st.top())
}

/// Is it somebody else's turn, with nothing left to answer?
fn over(st: &State, q: usize) -> bool {
    st.tasks().len() == 1 && st.top().kind == T_MAIN && st.to_move() != q
}

/// A later turn of the player in the same round.
fn again(st: &mut State, q: usize) {
    assert!(over(st, q), "{:?}", st.tasks());
    st.sp = 0;
    (st.conv_min, st.bill) = (0, Bill::default());
    st.task(T_MAIN, q, 0, 0);
}

/// A question that comes from somewhere during the player's action.
fn question(st: &mut State, q: usize, kind: u8, a: u8, b: u8) {
    st.sp = 0;
    st.p[q].begin_action();
    st.task(T_ENDTURN, q, 0, 0);
    st.task(kind, q, a, b);
    st.settle();
}

/// Takes a competency with the action of this turn.
fn take(st: &mut State, q: usize, c: usize) {
    question(st, q, T_COMP, 0, 0);
    act(st, &format!("competency C{}", c + 1));
}

/// Takes an innovation with exactly the books it costs. The 5 coins for a
/// player without a Palace are given on top.
fn invent(st: &mut State, q: usize, i: usize) {
    if st.innov_at[i] == NONE {
        st.innov_at[i] = 0;
    }
    let (fixed, any, coins) = st.innovation_cost(q, i).unwrap();
    st.p[q].books = fixed;
    st.p[q].books[0] += any;
    st.p[q].coins += coins;
    act(st, &format!("innovation I{}", i + 1));
}

fn flow(st: &mut State, q: usize, stage: u8) {
    st.sp = 0;
    st.next_order = st.order;
    st.n_passed = st.cfg.players;
    st.push(Task { kind: T_FLOW, a: stage, ..Task::default() });
    st.settle();
    others(st, q);
}

/// Answers what the others are asked, up to a question to `q` or a turn.
fn others(st: &mut State, q: usize) {
    let mut legal = Vec::new();
    while !st.over() && st.top().kind != T_MAIN && st.to_move() != q {
        st.legal(&mut legal);
        st.apply(legal[0] as usize);
    }
}

/// The income of the next round, up to the first question to the player.
fn next_round(st: &mut State, q: usize) {
    flow(st, q, F_NEXT_ROUND);
}

/// A game after its draft with these factions and colours. Competencies in
/// `comps` lie at the places given.
fn start(seats: &[(u8, u8)], comps: &[(usize, usize)]) -> State {
    drafted(&dealt(seats, comps), seats)
}

fn dealt(seats: &[(u8, u8)], comps: &[(usize, usize)]) -> Setup {
    let cfg = Config { players: seats.len() as u8, draft: DRAFT_DRAFTING, map: 0, exp: 1 };
    let mut s = Setup::random(cfg, &mut Rng::new(7));
    s.factions = seats.iter().map(|x| x.0).collect();
    s.factions.push((0..XFACTIONS as u8).find(|f| !s.factions.contains(f)).unwrap());
    s.colors = seats.iter().map(|x| x.1).collect();
    s.colors.extend((0..7).filter(|c| seats.iter().all(|x| x.1 != *c)));
    s.colors.truncate(6);
    for &(c, to) in comps {
        match s.competencies.iter().position(|&x| x == c as u8) {
            Some(i) => s.competencies.swap(i, to),
            None => s.competencies[to] = c as u8,
        }
    }
    s
}

fn drafted(s: &Setup, seats: &[(u8, u8)]) -> State {
    let mut st = State::from_setup(s);
    let mut legal = Vec::new();
    while st.phase == PH_DRAFT {
        let who = st.to_move();
        st.legal(&mut legal);
        let a = if st.p[who].home == NONE {
            A_COLOR + seats[who].1 as usize
        } else if st.p[who].faction == NONE {
            FACTIONS.act(seats[who].0 as usize)
        } else {
            legal[0] as usize
        };
        assert!(legal.contains(&(a as u16)));
        st.apply(a);
    }
    st
}

// ------------------------------------------------------ the rules, slowly ----
/// The hexes around one, counted out on the printed grid.
fn around(x: usize) -> Vec<usize> {
    let (r, c) = ((x / COLS) as i32, (x % COLS) as i32);
    let s = if r % 2 == 1 { 1 } else { -1 };
    [(r, c - 1), (r, c + 1), (r - 1, c), (r + 1, c), (r - 1, c + s), (r + 1, c + s)]
        .into_iter()
        .filter(|&(a, b)| (0..ROWS as i32).contains(&a) && (0..COLS as i32).contains(&b))
        .map(|(a, b)| a as usize * COLS + b as usize)
        .collect()
}

fn own_bridges(st: &State, q: usize) -> Vec<(usize, usize)> {
    (0..st.n_bridge as usize)
        .filter(|&k| st.bridge_owner[k] as usize == q)
        .map(|k| (st.bridge[k].0 as usize, st.bridge[k].1 as usize))
        .collect()
}

/// Groups of own buildings, joined by sides and own bridges.
fn slow_groups(st: &State, q: usize) -> Vec<BTreeSet<usize>> {
    let mut left: BTreeSet<usize> = Bits(st.p[q].occ).collect();
    let mut out = Vec::new();
    while let Some(x) = left.pop_first() {
        let (mut g, mut todo) = (BTreeSet::from([x]), vec![x]);
        while let Some(x) = todo.pop() {
            let mut near = around(x);
            for (a, b) in own_bridges(st, q) {
                if a == x {
                    near.push(b);
                }
                if b == x {
                    near.push(a);
                }
            }
            for y in near {
                if left.remove(&y) {
                    g.insert(y);
                    todo.push(y);
                }
            }
        }
        out.push(g);
    }
    out
}

fn worth(st: &State, x: usize) -> u32 {
    [1, 2, 2, 3, 3, 2, 4][st.kind_at(x).unwrap()] + (st.annex >> x & 1) as u32
}

/// Own bridges with an end at one of these hexes.
fn slow_bridges(st: &State, q: usize, g: &BTreeSet<usize>) -> u32 {
    own_bridges(st, q).iter().filter(|(a, b)| g.contains(a) || g.contains(b)).count() as u32
}

/// Is this group enough for a city?
fn slow_city(st: &State, q: usize, g: &BTreeSet<usize>) -> bool {
    let count = g.len() as u32 + g.iter().filter(|&&x| st.annex >> x & 1 == 1).count() as u32;
    let has = |k| g.iter().any(|&x| st.kind_at(x) == Some(k));
    let need = if has(MONUMENT) {
        2
    } else if has(UNIVERSITY) {
        3
    } else {
        4
    };
    let mut value: u32 = g.iter().map(|&x| worth(st, x)).sum();
    if st.p[q].has_innov(IN_PONTE) {
        value += slow_bridges(st, q, g);
    }
    count >= need && value >= if st.p[q].palace_is(8) { 6 } else { 7 }
}

/// Land in reach from the start points with a chain of at most `s` river hexes.
fn slow_reach(st: &State, q: usize, s: u8) -> Mask {
    Bits(st.p[q].occ | st.p[q].chrono).fold(0, |m, x| m | slow_from(st, q, x, s))
}

/// The same from one of them.
fn slow_from(st: &State, q: usize, x: usize, s: u8) -> Mask {
    let m = st.m();
    let mut near = around(x);
    for (a, b) in own_bridges(st, q) {
        if a == x {
            near.push(b);
        }
        if b == x {
            near.push(a);
        }
    }
    let mut out = near.iter().fold(0, |m, &y| m | bit(y)) & m.land;
    let mut water: BTreeSet<usize> = BTreeSet::new();
    let mut edge: Vec<usize> = around(x).into_iter().filter(|&y| m.river >> y & 1 == 1).collect();
    for _ in 0..s {
        let mut next = Vec::new();
        for y in edge {
            if water.insert(y) {
                next.extend(around(y).into_iter().filter(|z| m.river >> z & 1 == 1 && !water.contains(z)));
                out |= around(y).iter().fold(0, |m, &z| m | bit(z)) & m.land;
            }
        }
        edge = next;
    }
    out
}

/// The most own buildings of which each is in reach of another one, with C16
/// but without tile a. Tunnels and flights link, and so do projections, which
/// do not count.
fn slow_area(st: &State, q: usize) -> usize {
    let p = &st.p[q];
    let board = st.m().land | st.m().river;
    let link = |x: usize| {
        let mut out = slow_from(st, q, x, p.sail + p.has_comp(CP_REACH) as u8);
        let mut edge = bit(x);
        for between in 0..3 {
            edge = Bits(edge).flat_map(around).fold(0, |m, y| m | bit(y)) & board;
            if between == 1 && p.faction == MOLES || between > 0 && p.palace_is(9) {
                out |= edge;
            }
        }
        out
    };
    let mut left = p.occ | p.chrono;
    let mut best = 0;
    while left != 0 {
        let (mut all, mut edge) = (0, left & left.wrapping_neg());
        while edge != 0 {
            (all, left) = (all | edge, left & !edge);
            edge = Bits(edge).fold(0, |m, x| m | link(x)) & left;
        }
        best = best.max((all & p.occ).count_ones() as usize);
    }
    best
}

// -------------------------------------------------------- 1. the deal (1.3) ----
fn different(v: &[u8], from: u8, below: u8) -> bool {
    v.iter().collect::<BTreeSet<_>>().len() == v.len() && v.iter().all(|x| (from..below).contains(x))
}

#[test]
fn deal_has_the_numbers_of_the_table_for_every_mode_and_every_number_of_players() {
    let mut rng = Rng::new(1);
    for i in 0..4000 {
        let (n, draft, exp) = (2 + i % 4, i / 4 % 5, 1 + i / 20 % 2);
        let cfg = Config { players: n as u8, draft: draft as u8, map: 0, exp: exp as u8 };
        let s = Setup::random(cfg, &mut rng);
        let standard = draft == 0;
        assert!(different(&s.competencies, 0, 17) && s.competencies.len() == 12);
        assert!(different(&s.innovations, 0, 21) && s.innovations.len() == 2 * n + 2);
        assert!(different(&s.book_actions, 0, 9) && s.book_actions.len() == 3);
        assert!(
            different(&s.palaces, 1, 21) && s.palaces.len() == n + 1 + standard as usize,
            "{cfg:?} {:?}",
            s.palaces
        );
        assert_eq!(s.palaces.contains(&17), standard);
        assert!(different(&s.factions, 0, 18) && s.factions.len() == if standard { 7 } else { n + 1 });
        assert!(different(&s.bonus, 0, 13) && s.bonus.len() == if standard { 10 } else { n + 3 });
        assert!(different(&s.colors, 0, 7) && s.colors.len() == if standard { 7 } else { 6 });
        let st = State::from_setup(&s);
        assert_eq!(st.city_left, [3; 8]);
        for c in 0..17 {
            let on = s.competencies.contains(&(c as u8));
            assert_eq!((st.comp_left[c], st.comp_at[c] != NONE), (4 * on as u8, on));
        }
        assert_eq!(st.innov_at.iter().filter(|&&x| x != NONE).count(), 2 * n + 2);
        assert_eq!(st.palaces.count_ones() as usize, s.palaces.len());
        assert_eq!((st.locks_left(), st.projections_left()), (9, 9));
    }
}

/// With the pieces mixed in, each one of a pile is as likely as any other.
#[test]
fn every_piece_of_a_pile_is_dealt_equally_often() {
    let games = 6000;
    let mut rng = Rng::new(2);
    for (n, draft) in [(3, DRAFT_STANDARD), (4, DRAFT_SNAKE)] {
        let cfg = Config { players: n, draft, map: 0, exp: 1 };
        let mut seen: BTreeMap<(&str, u8), u32> = BTreeMap::new();
        for _ in 0..games {
            let s = Setup::random(cfg, &mut rng);
            let piles = [
                ("competency", s.competencies.to_vec()),
                ("innovation", s.innovations.clone()),
                ("book", s.book_actions.to_vec()),
                ("palace", s.palaces.iter().copied().filter(|&t| t != 17).collect()),
                ("faction", s.factions.clone()),
                ("bonus", s.bonus.clone()),
            ];
            for (pile, tiles) in piles {
                tiles.iter().for_each(|&t| *seen.entry((pile, t)).or_default() += 1);
            }
        }
        for (pile, all, k) in [
            ("competency", 17, 12),
            ("innovation", 21, 2 * n as u32 + 2),
            ("book", 9, 3),
            ("palace", 19, n as u32 + 1),
            ("faction", 18, if draft == 0 { 7 } else { n as u32 + 1 }),
            ("bonus", 13, if draft == 0 { 10 } else { n as u32 + 3 }),
        ] {
            let counts: Vec<u32> = seen.iter().filter(|x| x.0 .0 == pile).map(|x| *x.1).collect();
            assert_eq!(counts.len(), all, "{pile}");
            let expect = games as f64 * k as f64 / all as f64;
            assert!(
                counts.iter().all(|&c| (c as f64 - expect).abs() < 0.035 * games as f64),
                "{pile} {expect} {counts:?}"
            );
        }
    }
}

/// The place of a new competency on the display is random too.
#[test]
fn new_competencies_can_lie_at_every_place() {
    let mut rng = Rng::new(3);
    let mut seen = BTreeSet::new();
    for _ in 0..3000 {
        let s = Setup::random(Config { players: 4, draft: 3, map: 0, exp: 1 }, &mut rng);
        seen.extend(s.competencies.iter().copied().enumerate().filter(|x| x.1 >= 12));
    }
    assert_eq!(seen.len(), 12 * 5);
}

#[test]
fn a_game_without_the_expansion_has_only_base_pieces() {
    let mut rng = Rng::new(4);
    for i in 0..1000u32 {
        let cfg = Config { players: 2 + (i % 4) as u8, draft: (i / 4 % 5) as u8, map: 0, exp: 0 };
        let s = Setup::random(cfg, &mut rng);
        assert!(
            different(&s.competencies, 0, 12) && different(&s.innovations, 0, 18) && different(&s.book_actions, 0, 6)
        );
        assert!(different(&s.palaces, 1, 18) && different(&s.factions, 0, 12) && different(&s.bonus, 0, 10));
        let st = State::from_setup(&s);
        assert_eq!(st.city_left, [3, 3, 3, 3, 3, 3, 3, 0]);
    }
}

/// Three bonus tiles lie open in every round, whatever the number of players.
#[test]
fn three_bonus_tiles_stay_open() {
    for n in 2..=5 {
        for draft in 0..5 {
            let mut st =
                State::new(Config { players: n, draft, map: 0, exp: 1 }, &mut Rng::new(n as u64 * 7 + draft as u64));
            let mut legal = Vec::new();
            while st.phase != PH_ACTION {
                st.legal(&mut legal);
                st.apply(legal[0] as usize);
            }
            assert_eq!(st.bonus.count_ones(), 3);
            assert!((0..13).all(|b| st.bonus_coins[b] == (st.bonus >> b & 1) as u8));
        }
    }
}

// --------------------------------------------------- 2. competencies (3.1) ----
#[test]
fn c13_gives_a_book_of_choice_and_a_lock_breaker() {
    let (mut st, q) = table(3);
    place(&mut st, CP_LOCK, LAW, 1);
    build(&mut st, q, "E1 G");
    act(&mut st, "school E1");
    assert_eq!(asked(&st), "competency");
    act(&mut st, "competency C13");
    assert_eq!((asked(&st), offers(&st).len()), ("gain book", 4));
    act(&mut st, "gain medicine");
    // the place gives 2 levels and 1 book of law
    let p = &st.p[q];
    assert_eq!((p.sci, p.books, p.locks, p.vp), ([0, 2, 0, 0], [0, 1, 0, 1], 1, 20));
    assert_eq!((p.tools, p.coins, p.scholars), (9, 35, 2));
    assert_eq!((st.locks_left(), st.comp_left[CP_LOCK]), (8, 3));
    assert!(over(&st, q));
}

#[test]
fn c13_brings_its_book_even_if_no_lock_breaker_is_left() {
    let (mut st, q) = table(3);
    st.p[(q + 1) % 3].locks = 5;
    st.p[(q + 2) % 3].locks = 4;
    take(&mut st, q, CP_LOCK);
    act(&mut st, "gain law");
    assert_eq!((st.p[q].locks, st.locks_left()), (0, 0));
    assert_eq!(sum(&st.p[q]), 1 + st.comp_at[CP_LOCK] as i16 % 3);
}

#[test]
fn the_lock_breaker_of_c13_opens_a_space_in_the_next_turn() {
    let (mut st, q) = table(3);
    st.p[q].bowl = [0, 0, 12];
    st.used_power = 0b111111;
    assert!(named(&st, "power").is_empty());
    take(&mut st, q, CP_LOCK);
    act(&mut st, "gain law");
    again(&mut st, q);
    assert_eq!(named(&st, "power"), set("P1 P2 P3 P4 P5 P6"));
    let tools = st.p[q].tools;
    act(&mut st, "power P3");
    assert_eq!((st.p[q].tools - tools, st.p[q].bowl, st.p[q].locks), (2, [4, 0, 8], 0));
    assert_eq!((st.used_power, st.locks_left()), (0b111111, 9));
}

/// Four buildings of value 6 and a fifth: 4 points and a book on top of the tile.
#[test]
fn c14_pays_for_a_city_after_its_tile() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_FOUND);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    native(&mut st, q, "D1");
    act(&mut st, "build D1");
    assert_eq!(asked(&st), "city");
    act(&mut st, "city CT4");
    assert_eq!((st.p[q].vp, st.p[q].coins), (20 + 6 + 4, 40 - 2 + 6));
    assert_eq!((asked(&st), offers(&st).len()), ("gain book", 4));
    act(&mut st, "gain engineering");
    assert_eq!(st.p[q].books, [0, 0, 1, 0]);
    assert!(over(&st, q));
}

#[test]
fn c14_pays_for_the_city_tile_of_palace_11() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_FOUND);
    st.palaces |= 1 << 11;
    build(&mut st, q, "E1 G");
    acts(&mut st, &["palace E1", "palace tile 11", "city CT1"]);
    assert_eq!((st.p[q].vp, st.p[q].tools), (20 + 4 + 4, 12 - 4 + 3));
    act(&mut st, "gain law");
    assert_eq!(st.p[q].books, [0, 1, 0, 0]);
    assert!(over(&st, q));
}

/// The river city comes before the action of the turn, and so does its reward.
#[test]
fn c14_pays_for_a_river_city_of_palace_14() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_FOUND);
    palace(&mut st, q, 14);
    build(&mut st, q, "E3 G, D2 G, D4 G, C4 W");
    acts(&mut st, &["river city D3", "city CT4", "gain law"]);
    assert_eq!((st.p[q].vp, st.p[q].coins, st.p[q].books), (30, 46, [0, 1, 0, 0]));
    assert_eq!((asked(&st), st.to_move()), ("main", q));
}

#[test]
fn c14_pays_for_each_of_two_cities_founded_at_once() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_FOUND);
    st.palaces |= 1 << 8;
    build(&mut st, q, "E1 W, E2 S, E3 S, D2 W, I4 W, I5 G, I6 G, H5 W, B9 G");
    acts(&mut st, &["palace B9", "palace tile 8"]);
    assert_eq!((asked(&st), st.p[q].keys), ("city", 0));
    // with the first tile both cities have their keys
    act(&mut st, "city CT4");
    assert_eq!((st.p[q].keys, st.p[q].city_count()), (2, 1));
    acts(&mut st, &["gain law", "city CT1", "gain banking"]);
    assert_eq!((st.p[q].vp, st.p[q].books, st.p[q].keys), (20 + 6 + 4 + 4 + 4, [1, 1, 0, 0], 2));
    assert!(over(&st, q));
}

#[test]
fn c14_pays_nothing_when_a_building_joins_a_city() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_FOUND);
    build(&mut st, q, "E1 G, E2 G, E3 G, D2 W");
    st.city = hexes("E1 E2 E3 D2");
    city_tiles(&mut st, q, &[CT_TOOLS]);
    native(&mut st, q, "D1");
    act(&mut st, "build D1");
    assert!(over(&st, q));
    assert_eq!((st.p[q].vp, sum(&st.p[q])), (20, 0));
}

#[test]
fn c14_does_not_pay_for_the_cities_of_others() {
    let (mut st, q) = table(3);
    own(&mut st, (q + 1) % 3, CP_FOUND);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    native(&mut st, q, "D1");
    acts(&mut st, &["build D1", "city CT4"]);
    assert_eq!((st.p[(q + 1) % 3].vp, sum(&st.p[(q + 1) % 3])), (20, 0));
    assert!(over(&st, q));
}

/// 6 power, 1 tool, and a projection on any free hex in reach. The scholar on
/// it is one from the supply.
#[test]
fn c15_gives_power_a_tool_and_a_projection() {
    let (mut st, q) = table(3);
    place(&mut st, CP_CHRONO, MEDICINE, 2);
    build(&mut st, q, "E1 G");
    build(&mut st, (q + 1) % 3, "D1 W");
    acts(&mut st, &["school E1", "competency C15"]);
    assert_eq!(asked(&st), "projection");
    assert_eq!(named(&st, "put"), set("E0 E2 D0 F0"));
    act(&mut st, "put D0");
    let p = &st.p[q];
    assert_eq!((p.bowl, p.tools, p.scholars, p.scholars_left()), ([6, 6, 0], 12 - 3 + 1, 2, 4));
    assert_eq!((p.sci, p.books), ([0, 0, 0, 1], [0, 0, 0, 2]));
    assert_eq!((p.chrono, p.occ, st.projections_left()), (hexes("D0"), hexes("E1"), 8));
    assert_eq!(st.terrain_at(at("D0")), DESERT);
    // the School pays the neighbour 1 power for D1, the projection nobody
    assert_eq!((p.vp, st.p[(q + 1) % 3].bowl), (20, [11, 1, 0]));
}

#[test]
fn c15_keeps_power_and_tool_if_the_projection_is_declined() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W");
    take(&mut st, q, CP_CHRONO);
    act(&mut st, "skip");
    let p = &st.p[q];
    assert_eq!((p.tools, p.chrono, p.scholars, p.scholars_left()), (13, 0, 2, 5));
    assert!(p.bowl[1] >= 6);
    assert!(over(&st, q));
}

/// No scholar in the supply, no projection left, no free hex: the rest stays.
#[test]
fn c15_loses_only_the_projection_if_it_cannot_be_placed() {
    for case in 0..3 {
        let (mut st, q) = table(3);
        let (a, b) = ((q + 1) % 3, (q + 2) % 3);
        place(&mut st, CP_CHRONO, BANKING, 2);
        match case {
            0 => {
                build(&mut st, q, "E1 W");
                (st.p[q].scholars, st.p[q].deployed) = (3, 4);
            }
            1 => {
                build(&mut st, q, "E1 W");
                projections(&mut st, a, "I5 I6 I7 I8 I9");
                projections(&mut st, b, "H5 H6 H7 H8");
            }
            _ => {
                build(&mut st, q, "G0 W");
                projections(&mut st, a, "F0");
            }
        }
        take(&mut st, q, CP_CHRONO);
        assert!(over(&st, q), "case {case}: {:?}", offers(&st));
        let p = &st.p[q];
        assert_eq!((p.tools, p.bowl, p.chrono), (13, [6, 6, 0], 0), "case {case}");
        st.check().unwrap();
    }
}

/// Reach for the projection of C15 counts C16 and tile a, and starts at
/// another projection as well.
#[test]
fn c15_reaches_across_the_river_and_from_a_projection() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E3 W");
    let near = set("E2 D2");
    let mut far = near.clone();
    far.extend(set("C4 D4 F4 G2 G3 F5 G5"));
    for (c16, a, want) in [
        (false, false, near),
        (true, false, slow(&st, q, 1)),
        (false, true, slow(&st, q, 1)),
        (true, true, slow(&st, q, 2)),
    ] {
        let mut st = st.clone();
        if c16 {
            own(&mut st, q, CP_REACH);
        }
        if a {
            bonus(&mut st, q, RB_RIVER);
        }
        take(&mut st, q, CP_CHRONO);
        assert_eq!(named(&st, "put"), want, "C16 {c16} tile a {a}");
    }
    assert!(far.is_superset(&slow(&st, q, 1)), "{:?}", slow(&st, q, 1));
    projections(&mut st, q, "D2");
    take(&mut st, q, CP_CHRONO);
    assert_eq!(named(&st, "put"), set("E2 D1 C2"));
}

/// Names of the empty hexes in reach with sailing value `s`.
fn slow(st: &State, q: usize, s: u8) -> BTreeSet<String> {
    Bits(slow_reach(st, q, s) & !st.occupied() & !st.projections()).map(name).collect()
}

#[test]
fn c16_gives_a_tool_but_no_step_on_the_track() {
    let (mut st, q) = table(3);
    // round tile RS11 pays 3 points for each step
    assert_eq!(ROUND_TILES[st.round_tiles[1] as usize].event, EV_TRACK);
    place(&mut st, CP_REACH, ENGINEERING, 2);
    take(&mut st, q, CP_REACH);
    let p = st.p[q];
    assert_eq!((p.tools, p.sail, p.vp, p.books), (13, 0, 20, [0, 0, 2, 0]));
    assert!(over(&st, q));
    // the first step on the track still costs 4 coins and a scholar, and pays
    again(&mut st, q);
    act(&mut st, "sail");
    let r = &st.p[q];
    assert_eq!((r.sail, r.vp, r.coins, r.scholars), (1, 20 + 2 + 3, p.coins - 4, p.scholars - 1));
}

/// S is the marker, +1 with C16 in every phase, +1 with tile a in Phase II.
#[test]
fn c16_adds_one_to_the_sailing_value_in_every_phase() {
    for (marker, c16, a) in (0..16).map(|i| (i % 4, i / 4 % 2, i / 8)) {
        let (mut st, q) = table(3);
        build(&mut st, q, "E3 W, F8 W");
        projections(&mut st, q, "A4");
        st.p[q].sail = marker;
        if c16 == 1 {
            own(&mut st, q, CP_REACH);
        }
        if a == 1 {
            bonus(&mut st, q, RB_RIVER);
        }
        for phase in [PH_SETUP, PH_INCOME, PH_ACTION, PH_SCIENCE] {
            st.phase = phase;
            let s = marker + c16 + if phase == PH_ACTION { a } else { 0 };
            assert_eq!(st.sailing(q), s, "marker {marker} C16 {c16} tile a {a} phase {phase}");
            assert_eq!(st.reach(q), slow_reach(&st, q, s));
        }
    }
}

/// With the marker at its end the action is gone, C16 or not.
#[test]
fn c16_does_not_add_a_fourth_step_to_the_track() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_REACH);
    st.p[q].sail = 3;
    assert!(!can(&st, "sail"));
    st.p[q].sail = 2;
    act(&mut st, "sail");
    assert_eq!((st.p[q].sail, st.p[q].vp, st.sailing(q)), (3, 20 + 4 + 3, 4));
}

#[test]
fn c16_lets_a_workshop_cross_the_river() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E3 W");
    assert!(!can(&st, "build D4"));
    own(&mut st, q, CP_REACH);
    act(&mut st, "build D4");
    assert_eq!(st.p[q].occ, hexes("E3 D4"));
}

/// Inventors who take C16 in the setup sail with the spade of the Desert.
#[test]
fn c16_counts_for_the_spade_of_the_setup() {
    for (c, far) in [(CP_REACH, true), (CP_POWER, false)] {
        let mut st =
            start(&[(INVENTORS, DESERT), (BLESSED, PLAINS), (GOBLINS, MOUNTAIN)], &[(CP_REACH, 0), (CP_POWER, 1)]);
        act(&mut st, "workshop E3");
        for _ in 0..4 {
            let x = offers(&st)[0].clone();
            act(&mut st, &x);
        }
        act(&mut st, "workshop E11");
        act(&mut st, &format!("competency C{}", c + 1));
        assert_eq!((asked(&st), st.phase, st.to_move()), ("spades", PH_SETUP, 0));
        assert_eq!((can(&st, "terraform G2"), can(&st, "partial G3")), (far, far));
        assert!(can(&st, "terraform E2"));
        assert_eq!(st.p[0].tools, 3 + far as i16);
    }
}

/// Phase III: the spade of round tile RS10 crosses the river with C16, not with
/// tile a.
#[test]
fn c16_counts_for_the_spade_of_the_science_bonus() {
    for (c16, a) in [(true, false), (false, true), (false, false)] {
        let (mut st, q) = table(3);
        build(&mut st, q, "E3 W");
        st.round_tiles[1] = 9;
        st.p[q].sci[ENGINEERING] = 4;
        if c16 {
            own(&mut st, q, CP_REACH);
        }
        if a {
            bonus(&mut st, q, RB_RIVER);
        }
        flow(&mut st, q, F_SCIENCE);
        assert_eq!((asked(&st), st.to_move()), ("spades", q));
        assert_eq!((can(&st, "terraform G2"), can(&st, "terraform E2")), (c16, true));
    }
}

#[test]
fn c16_counts_in_the_final_area() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E3 W, D4 W");
    assert_eq!(st.area(q), 1);
    bonus(&mut st, q, RB_RIVER);
    assert_eq!(st.area(q), 1);
    own(&mut st, q, CP_REACH);
    assert_eq!(st.area(q), 2);
    // and in the points: 18 for the only area larger than the others' zero
    st.round = 6;
    flow(&mut st, q, F_FINAL);
    assert!(st.over());
    assert_eq!(st.final_parts[q][0], 18);
}

#[test]
fn c17_pays_a_point_and_a_coin_for_each_guild() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_GUILDS);
    build(&mut st, q, "E1 W, E2 S");
    assert!(!can(&st, "special C17"), "without a Guild it gives nothing");
    build(&mut st, q, "E3 G, H6 G, I11 Gn");
    build(&mut st, (q + 1) % 3, "B4 G");
    act(&mut st, "special C17");
    assert_eq!((st.p[q].vp, st.p[q].coins), (23, 43));
    again(&mut st, q);
    assert!(!can(&st, "special C17"), "once in a round");
    st.p[q].locks = 1;
    act(&mut st, "special C17");
    assert_eq!((st.p[q].vp, st.p[q].coins, st.p[q].locks), (26, 46, 0));
    again(&mut st, q);
    assert!(!can(&st, "special C17"), "the space is covered again");
    next_round(&mut st, q);
    let vp = st.p[q].vp;
    again_or_main(&mut st, q);
    act(&mut st, "special C17");
    assert_eq!(st.p[q].vp, vp + 3);
}

/// The turn of the player in the action phase that has just begun.
fn again_or_main(st: &mut State, q: usize) {
    assert_eq!((st.top().kind, st.tasks().len()), (T_MAIN, 1));
    st.sp = 0;
    st.task(T_MAIN, q, 0, 0);
}

#[test]
fn new_competencies_have_no_income() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E2 G");
    let before = (st.income_of(q), st.p[q].income_levels());
    for c in CP_LOCK..XCOMP {
        own(&mut st, q, c);
        assert_eq!((st.income_of(q), st.p[q].income_levels()), before, "C{}", c + 1);
    }
}

#[test]
fn nobody_can_take_a_kind_twice_or_one_that_is_gone() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_LOCK);
    own(&mut st, q, CP_REACH);
    st.comp_left[CP_GUILDS] = 0;
    question(&mut st, q, T_COMP, 0, 0);
    let on = named(&st, "competency");
    assert_eq!(on.len(), 12 - 3);
    assert!(on.contains("C14") && on.contains("C15"));
    assert!(!on.contains("C13") && !on.contains("C16") && !on.contains("C17"));
}

// --------------------------------------------------------- 3. Palaces (4) ----
/// Case 15 of the specification.
#[test]
fn palace_18_pays_a_point_for_each_level_of_a_scholar() {
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    act(&mut st, "scholar law 3");
    assert_eq!((st.p[q].vp, st.p[q].sci), (23, [0, 3, 0, 0]));
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    city_tiles(&mut st, q, &[CT_TOOLS]);
    (st.p[q].sci[LAW], st.p[q].keys) = (10, 0);
    act(&mut st, "scholar law 3");
    assert_eq!((st.p[q].vp, st.p[q].sci[LAW], st.top12[LAW]), (22, 12, q as u8));
}

#[test]
fn palace_18_does_not_pay_for_levels_that_are_lost() {
    let with = |level: u8, keys: u8| {
        let (mut st, q) = table(3);
        palace(&mut st, q, 18);
        if level >= 8 || keys > 0 {
            city_tiles(&mut st, q, &[CT_TOOLS]);
        }
        (st.p[q].sci[LAW], st.p[q].keys) = (level, keys);
        (st, q)
    };
    // no key: 5, 6, 7 and stop
    let (mut st, q) = with(5, 0);
    act(&mut st, "scholar law 3");
    assert!(over(&st, q));
    assert_eq!((st.p[q].vp, st.p[q].sci[LAW]), (22, 7));
    // somebody else is on 12
    let (mut st, q) = with(10, 0);
    let a = (q + 1) % 3;
    city_tiles(&mut st, a, &[CT_TOOLS]);
    (st.p[a].sci[LAW], st.p[a].keys, st.top12[LAW]) = (12, 0, a as u8);
    act(&mut st, "scholar law 3");
    assert_eq!((st.p[q].vp, st.p[q].sci[LAW]), (21, 11));
    // the key is kept, or used
    for (answer, vp, level) in [("skip", 21, 7), ("yes", 23, 9)] {
        let (mut st, q) = with(6, 1);
        act(&mut st, "scholar law 3");
        assert_eq!(asked(&st), "key");
        act(&mut st, answer);
        assert_eq!((st.p[q].vp, st.p[q].sci[LAW]), (vp, level));
    }
}

/// C1 and bonus tile l bring their levels in Phase I. They pay Palace 18, not
/// round tile RS9.
#[test]
fn palace_18_pays_in_the_income_phase_and_rs9_does_not() {
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    own(&mut st, q, CP_TOOL_LEVEL);
    bonus(&mut st, q, RB_WORKSHOPS);
    st.round_tiles[2] = 8;
    next_round(&mut st, q);
    assert_eq!((asked(&st), st.p[q].vp, st.phase), ("levels", 20, PH_INCOME));
    acts(&mut st, &["level banking", "level medicine"]);
    others(&mut st, q);
    assert_eq!((st.phase, st.p[q].vp, st.p[q].sci), (PH_ACTION, 22, [1, 0, 0, 1]));
    // the same level in Phase II pays both
    again_or_main(&mut st, q);
    act(&mut st, "scholar engineering 1");
    assert_eq!(st.p[q].vp, 24);
}

#[test]
fn a_level_nine_of_tile_l_pays_its_income_in_the_same_phase() {
    let (mut st, q) = table(3);
    bonus(&mut st, q, RB_WORKSHOPS);
    city_tiles(&mut st, q, &[CT_TOOLS]);
    (st.p[q].sci[BANKING], st.p[q].keys) = (8, 0);
    next_round(&mut st, q);
    assert_eq!(st.p[q].coins, 40);
    act(&mut st, "level banking");
    assert_eq!((st.p[q].coins, st.p[q].sci[BANKING]), (43, 9));
}

/// Bonus tile h: a level for each School on passing, which is in Phase II.
#[test]
fn palace_18_pays_for_the_levels_of_tile_h_together_with_rs9() {
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    build(&mut st, q, "E1 S, H6 Sn");
    bonus(&mut st, q, RB_SCHOOL);
    st.round_tiles[1] = 8;
    acts(&mut st, &["pass k", "level law", "level law"]);
    assert_eq!((st.p[q].vp, st.p[q].sci[LAW], st.p[q].bonus), (24, 2, RB_BRIDGES));
}

#[test]
fn palace_18_pays_for_levels_from_tiles() {
    // city tile CT5
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    question(&mut st, q, T_CITY, 0, 0);
    act(&mut st, "city CT5");
    assert_eq!((st.p[q].vp, st.p[q].sci), (20 + 7 + 4, [1; 4]));
    // the Felines' levels for a city
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    st.p[q].faction = FELINES;
    question(&mut st, q, T_CITY, 0, 0);
    acts(&mut st, &["city CT4", "level law", "level law", "level law", "gain law"]);
    assert_eq!(st.p[q].vp, 20 + 6 + 3);
    // the place of a competency
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    place(&mut st, CP_GUILDS, LAW, 0);
    take(&mut st, q, CP_GUILDS);
    assert_eq!((st.p[q].vp, st.p[q].sci[LAW]), (23, 3));
    // Deus Ex Machina
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    invent(&mut st, q, IN_DEUS);
    act(&mut st, "gain law");
    assert_eq!((st.p[q].vp, st.p[q].sci), (24, [1; 4]));
    // Ponte Vecchio: two levels of choice for a bridge
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    invent(&mut st, q, IN_PONTE);
    acts(&mut st, &["bridge E2-G2", "city CT4", "level law", "level medicine"]);
    assert_eq!((st.p[q].vp, st.p[q].sci), (20 + 6 + 2, [0, 1, 0, 1]));
    assert!(over(&st, q));
}

/// A drafted tile sleeps until the own Palace stands. The neutral Palace of
/// innovation I17 does not wake it.
#[test]
fn a_drafted_new_palace_tile_sleeps_until_the_own_palace_stands() {
    for tile in [18, 19, 20] {
        let (mut st, q) = table(3);
        st.p[q].palace = tile;
        st.palaces &= !(1 << tile);
        build(&mut st, q, "E1 G");
        let plain = st.income_of(q);
        invent(&mut st, q, IN_PALACE);
        act(&mut st, "put E2");
        assert_eq!((st.p[q].palace_on, st.p[q].scholars, st.p[q].sci), (false, 2, [0; 4]));
        assert!(over(&st, q));
        // 4 power are the income of I17
        let (c, t, s, w, b, v) = plain;
        assert_eq!(st.income_of(q), (c, t, s, w + 4, b, v));
        again(&mut st, q);
        act(&mut st, "scholar law 2");
        assert_eq!(st.p[q].vp, 20);
        again(&mut st, q);
        act(&mut st, "palace E1");
        assert!(st.p[q].palace_on);
        if tile == 20 {
            assert_eq!((asked(&st), st.p[q].scholars), ("levels", 1 + 1));
            acts(&mut st, &["level law"; 4]);
        }
        again(&mut st, q);
        let vp = st.p[q].vp;
        act(&mut st, "scholar medicine 3");
        assert_eq!(st.p[q].vp - vp, if tile == 18 { 3 } else { 0 });
    }
}

/// In a draft the tile works at once, so also for the city of that build.
#[test]
fn palace_18_from_a_draft_pays_for_the_city_of_its_own_build() {
    let (mut st, q) = table(3);
    st.p[q].palace = 18;
    st.palaces &= !(1 << 18);
    build(&mut st, q, "E1 G, E2 G, E3 W, D2 W");
    acts(&mut st, &["palace E1", "city CT5"]);
    assert_eq!(st.p[q].vp, 20 + 7 + 4);
    assert!(over(&st, q));
}

#[test]
fn new_palaces_have_the_income_on_their_tiles() {
    // coins, tools, scholars, power, books, points
    for (tile, want) in [(18, (0, 0, 1, 4, 0, 0)), (19, (0, 0, 0, 2, 1, 0)), (20, (4, 0, 0, 4, 0, 0))] {
        let (mut st, q) = table(3);
        let a = st.income_of(q);
        palace(&mut st, q, tile);
        let b = st.income_of(q);
        assert_eq!((b.0 - a.0, b.1 - a.1, b.2 - a.2, b.3 - a.3, b.4 - a.4, b.5 - a.5), want, "Palace {tile}");
        let before = st.p[q];
        next_round(&mut st, q);
        if tile == 19 {
            assert_eq!((asked(&st), offers(&st).len()), ("gain book", 4));
            act(&mut st, "gain engineering");
            assert_eq!(st.p[q].books, [0, 0, 1, 0]);
        }
        others(&mut st, q);
        let p = &st.p[q];
        assert_eq!(p.bowl, [12 - want.3, want.3, 0]);
        assert_eq!((p.scholars - before.scholars, p.coins - before.coins), (want.2, want.0 + 6), "Palace {tile}");
    }
}

#[test]
fn the_scholar_of_palace_18_needs_one_in_the_supply() {
    let (mut st, q) = table(3);
    palace(&mut st, q, 18);
    (st.p[q].scholars, st.p[q].deployed) = (2, 4);
    projections(&mut st, q, "I5");
    next_round(&mut st, q);
    assert_eq!(st.p[q].scholars, 2);
    st.check().unwrap();
}

/// Case 16 of the specification, with a used key and a tile owned twice; and
/// again in the last round.
#[test]
fn palace_19_and_c9_pay_for_every_city_tile_on_passing() {
    for round in [2, 6] {
        let (mut st, q) = table(3);
        palace(&mut st, q, 19);
        own(&mut st, q, CP_CITY);
        city_tiles(&mut st, q, &[CT_TOOLS, CT_TOOLS, CT_LOCK]);
        (st.p[q].sci[LAW], st.p[q].keys, st.round) = (8, 2, round);
        act(&mut st, if round == 6 { "pass" } else { "pass k" });
        assert_eq!(st.p[q].vp, 20 + 9 + 6, "round {round}");
    }
    let (mut st, q) = table(3);
    palace(&mut st, q, 19);
    act(&mut st, "pass k");
    assert_eq!(st.p[q].vp, 20);
}

#[test]
fn palace_20_gives_a_scholar_and_four_levels_split_at_will() {
    for (levels, sci, power) in [
        (["law", "law", "law", "law"], [0, 4, 0, 0], 1),
        (["banking", "law", "engineering", "medicine"], [1; 4], 0),
        (["medicine", "law", "medicine", "medicine"], [0, 1, 0, 3], 1),
    ] {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 G");
        // every level of Phase II pays 1 point with round tile RS9
        st.round_tiles[1] = 8;
        acts(&mut st, &["palace E1", "palace tile 20"]);
        assert_eq!((st.p[q].scholars, st.p[q].tools, st.p[q].coins), (3, 8, 34));
        for d in levels {
            assert_eq!((asked(&st), offers(&st).len()), ("levels", 4));
            act(&mut st, &format!("level {d}"));
        }
        assert_eq!((st.p[q].sci, st.p[q].bowl[1], st.p[q].vp), (sci, power, 24));
        assert!(over(&st, q));
        // only once
        next_round(&mut st, q);
        assert_eq!((st.p[q].scholars, st.p[q].sci, st.phase), (3, sci, PH_ACTION));
    }
}

#[test]
fn palace_20_uses_a_key_at_level_7_and_loses_the_scholar_without_a_supply() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 G");
    city_tiles(&mut st, q, &[CT_TOOLS]);
    st.p[q].sci[LAW] = 6;
    (st.p[q].scholars, st.p[q].deployed) = (3, 4);
    acts(&mut st, &["palace E1", "palace tile 20", "level law", "level law"]);
    assert_eq!(asked(&st), "key");
    acts(&mut st, &["yes", "level law", "level law"]);
    assert_eq!((st.p[q].sci[LAW], st.p[q].keys, st.p[q].scholars), (10, 0, 3));
    assert!(over(&st, q));
}

// ----------------------------------------------------- 4. innovations (5) ----
/// Two books of the column and three of any kind, or the split price, 5 coins
/// without a Palace, one or two books more for the second and third, never a
/// fourth.
#[test]
fn new_innovations_cost_what_their_place_costs() {
    for i in [IN_PONTE, IN_METROPOLIS, IN_CONSTITUTION] {
        for class in 0..6u8 {
            for owned in 0..4 {
                let (mut st, q) = table(3);
                st.innov_at[i] = class;
                (0..owned).for_each(|k| invented(&mut st, q, IN_CENSUS + k));
                let mut books = [0; 4];
                let any = match class {
                    4 => {
                        books = [2, 2, 0, 0];
                        1
                    }
                    5 => {
                        books = [0, 0, 2, 2];
                        1
                    }
                    d => {
                        books[d as usize] = 2;
                        3
                    }
                } + owned as u8;
                // the free ones from a discipline of its own
                let d = if class == 0 || class == 4 { 3 } else { 0 };
                books[d] += any;
                (st.p[q].tools, st.p[q].coins, st.p[q].scholars) = (0, 5, 0);
                st.p[q].books = books;
                let name = format!("innovation I{}", i + 1);
                assert_eq!(can(&st, &name), owned < 3, "I{} class {class} owned {owned}", i + 1);
                if owned == 3 {
                    continue;
                }
                st.p[q].coins = 4;
                assert!(!can(&st, &name));
                build(&mut st, q, "I11 Pn");
                st.p[q].coins = 0;
                assert!(can(&st, &name), "no coins with a Palace");
                st.p[q].books[d] -= 1;
                assert!(!can(&st, &name));
                st.p[q].books[d] += 1;
                act(&mut st, &name);
                assert_eq!((sum(&st.p[q]), st.p[q].coins, st.p[q].n_innov), (0, 0, owned as u8 + 1));
                assert_eq!(st.innov_at[i], NONE);
            }
        }
    }
}

#[test]
fn rs12_pays_for_the_new_innovations() {
    for i in [IN_PONTE, IN_METROPOLIS, IN_CONSTITUTION] {
        let (mut st, q) = table(3);
        st.round_tiles[1] = 11;
        invent(&mut st, q, i);
        assert_eq!(st.p[q].vp, 25);
        assert!(over(&st, q));
    }
}

/// Cases 11 and 12: 2 Guilds and 2 Workshops with a bridge between them.
#[test]
fn i19_makes_a_city_of_value_6_and_one_bridge() {
    for with in [true, false] {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 W, E2 G, G2 G");
        span(&mut st, q, "E2-G2");
        native(&mut st, q, "G3");
        if with {
            invented(&mut st, q, IN_PONTE);
        }
        act(&mut st, "build G3");
        if !with {
            assert!(over(&st, q));
            continue;
        }
        assert_eq!(asked(&st), "city");
        act(&mut st, "city CT4");
        // both ends are in the city, and it pays once
        assert_eq!((st.p[q].vp, st.p[q].coins), (26, 40 - 2 + 6 + 2));
        // two levels, each in any discipline
        assert_eq!((asked(&st), offers(&st).len()), ("levels", 4));
        act(&mut st, "level law");
        assert_eq!(st.p[q].sci, [0, 1, 0, 0]);
        assert_eq!((asked(&st), offers(&st).len()), ("levels", 4));
        act(&mut st, "level medicine");
        assert_eq!(st.p[q].sci, [0, 1, 0, 1]);
        assert!(over(&st, q));
    }
}

/// Case 13: a bridge is no building.
#[test]
fn i19_does_not_make_a_city_of_three_buildings() {
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E1 W, E2 G, E3 G");
    span(&mut st, q, "E2-G2, E3-G3");
    act(&mut st, "guild E1");
    assert!(over(&st, q));
    // with a University three are enough: 3 + 2 + 1 + 1 bridge
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E1 U, E2 G");
    span(&mut st, q, "E2-G2");
    native(&mut st, q, "E3");
    act(&mut st, "build E3");
    assert_eq!(asked(&st), "city");
    // with the Monument two: 4 + 1 + 1 bridge is one short
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E2 Mn");
    span(&mut st, q, "E2-G2");
    native(&mut st, q, "E3");
    act(&mut st, "build E3");
    assert!(over(&st, q));
    // the Monument: 4 + 2 + 1 bridge
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E2 Mn, E3 W");
    span(&mut st, q, "E2-G2");
    act(&mut st, "guild E3");
    assert_eq!(asked(&st), "city");
}

/// Case 14: the other end of the bridge is an empty hex.
#[test]
fn i19_founds_a_city_with_a_bridge_to_an_empty_hex() {
    for with in [true, false] {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
        st.p[q].bowl = [0, 0, 12];
        if with {
            invented(&mut st, q, IN_PONTE);
        }
        acts(&mut st, &["power P1", "bridge E2-G2"]);
        assert_eq!(asked(&st), if with { "city" } else { "main" });
        if with {
            acts(&mut st, &["city CT4", "level law", "level medicine"]);
            assert_eq!((st.p[q].coins, st.p[q].vp, st.p[q].sci), (40 + 6 + 2, 26, [0, 1, 0, 1]));
        }
        assert!(over(&st, q));
    }
}

/// Each bridge pays 2 coins and 2 levels, each level in a discipline of
/// choice. With round tile RS9 the levels score.
#[test]
fn i19_pays_for_each_bridge_with_a_new_choice() {
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E2 G, E3 G, G2 W");
    span(&mut st, q, "E2-G2, E3-G3, E3-F4");
    native(&mut st, q, "G3");
    st.round_tiles[1] = 8;
    acts(&mut st, &["build G3", "city CT4"]);
    assert_eq!(st.p[q].coins, 40 - 2 + 6 + 6);
    acts(&mut st, &["level banking", "level law", "level banking", "level medicine", "level banking", "level banking"]);
    assert_eq!((st.p[q].sci, st.p[q].vp), ([4, 1, 0, 1], 20 + 6 + 6));
    assert!(over(&st, q));
}

/// The White Bridge: a printed place that is still free, with a building or a
/// projection of the player at one end. It costs nothing and may be declined.
#[test]
fn i19_white_bridge_goes_to_a_printed_place_with_a_start_point() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E3 W");
    projections(&mut st, q, "F7");
    build(&mut st, (q + 1) % 3, "G3 W");
    span(&mut st, (q + 1) % 3, "E3-G3");
    invent(&mut st, q, IN_PONTE);
    assert_eq!(asked(&st), "bridge");
    assert_eq!(named(&st, "bridge"), set("E3-F4 D4-E3 F7-H7 F7-G6"));
    assert!(can(&st, "skip"));
    let before = st.p[q];
    act(&mut st, "bridge F7-H7");
    let p = &st.p[q];
    assert_eq!((p.bridges, st.white, st.n_bridge), (1, q as u8, 2));
    assert_eq!((p.tools, p.coins, p.bowl, p.vp), (before.tools, before.coins, before.bowl, 20));
    assert!(over(&st, q));
    // it carries the reach like any other bridge
    again(&mut st, q);
    native(&mut st, q, "H7");
    assert!(can(&st, "build H7"));
}

/// The Moles may lay it over land, like each bridge of theirs. D2 and E2 lie
/// between D1 and E3. Others have to use a printed place.
#[test]
fn i19_white_bridge_of_the_moles_may_cross_land() {
    for (faction, places) in [(MOLES, "E3-F4 E3-G3 D4-E3 D1-E3"), (INVENTORS, "E3-F4 E3-G3 D4-E3")] {
        let (mut st, q) = table(3);
        st.p[q].faction = faction;
        build(&mut st, q, "E3 W, E8 W");
        invent(&mut st, q, IN_PONTE);
        assert_eq!(named(&st, "bridge"), set(places));
    }
}

#[test]
fn i19_white_bridge_is_a_fourth_bridge() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E2 W, E3 W");
    span(&mut st, q, "E2-G2, E3-G3, E3-F4");
    st.p[q].bowl = [0, 0, 12];
    acts(&mut st, &["power P1"]);
    assert!(over(&st, q), "no fourth wooden bridge");
    again(&mut st, q);
    invent(&mut st, q, IN_PONTE);
    act(&mut st, "bridge D4-E3");
    assert_eq!((st.p[q].bridges, st.white), (4, q as u8));
    // and there is no fifth
    again(&mut st, q);
    st.used_power = 0;
    act(&mut st, "power P1");
    assert!(over(&st, q));
}

#[test]
fn i19_leaves_all_three_wooden_bridges() {
    for white in [true, false] {
        let (mut st, q) = table(3);
        build(&mut st, q, "E2 W, E3 W");
        invent(&mut st, q, IN_PONTE);
        act(&mut st, if white { "bridge D4-E3" } else { "skip" });
        for w in ["bridge E2-G2", "bridge E3-G3", "bridge E3-F4"] {
            again(&mut st, q);
            (st.used_power, st.p[q].bowl) = (0, [0, 0, 12]);
            acts(&mut st, &["power P1", w]);
        }
        assert_eq!(st.p[q].bridges, 3 + white as u8);
        again(&mut st, q);
        (st.used_power, st.p[q].bowl) = (0, [0, 0, 12]);
        native(&mut st, q, "F7");
        build(&mut st, q, "F7 W");
        act(&mut st, "power P1");
        assert!(over(&st, q), "a declined White Bridge is lost");
    }
}

/// Without a place for the bridge the innovation still works.
#[test]
fn i19_can_be_taken_without_a_place_for_the_bridge() {
    let (mut st, q) = table(3);
    build(&mut st, q, "C5 W, D1 W");
    invent(&mut st, q, IN_PONTE);
    assert!(over(&st, q), "{:?}", offers(&st));
    assert_eq!((st.white, st.p[q].bridges, st.p[q].has_innov(IN_PONTE)), (NONE, 0, true));
}

/// Groups that already stand are looked at once the tile is there, also if the
/// White Bridge is declined.
#[test]
fn i19_founds_cities_of_groups_that_already_stand() {
    // one group with a wooden bridge
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    span(&mut st, q, "E2-G2");
    invent(&mut st, q, IN_PONTE);
    acts(&mut st, &["skip", "city CT4", "level law", "level law"]);
    assert_eq!((st.p[q].coins, st.p[q].sci[LAW]), (48, 2));
    assert!(over(&st, q));
    // one that needs the White Bridge
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    invent(&mut st, q, IN_PONTE);
    acts(&mut st, &["bridge E3-F4", "city CT4", "level law", "level banking"]);
    assert_eq!((st.p[q].coins, st.p[q].sci), (48, [1, 1, 0, 0]));
    assert!(over(&st, q));
    // two groups found two cities, and each pays for its own bridge
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W, F7 W, F8 G, E8 W, E9 G");
    span(&mut st, q, "E2-G2, F8-H8");
    invent(&mut st, q, IN_PONTE);
    acts(&mut st, &["skip", "city CT4"]);
    // the key of the second city is there with the first tile
    assert_eq!((st.p[q].coins, st.p[q].keys, st.p[q].city_count()), (48, 2, 1));
    acts(&mut st, &["level law", "level law", "city CT4", "level medicine", "level medicine"]);
    assert_eq!((st.p[q].coins, st.p[q].sci, st.p[q].keys), (40 + 2 * 8, [0, 2, 0, 2], 2));
    assert!(over(&st, q));
    // no bridge declined, no group enough: nothing
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    invent(&mut st, q, IN_PONTE);
    act(&mut st, "skip");
    assert!(over(&st, q));
}

/// A standing city pays nothing: not when the tile is taken, not for the White
/// Bridge, not for a later bridge, not for a group that joins it.
#[test]
fn i19_pays_nothing_for_a_city_that_stands() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 G");
    span(&mut st, q, "E2-G2");
    st.city = hexes("E1 E2 E3 D2");
    city_tiles(&mut st, q, &[CT_TOOLS]);
    invent(&mut st, q, IN_PONTE);
    act(&mut st, "bridge E3-F4");
    assert!(over(&st, q));
    again(&mut st, q);
    st.p[q].bowl = [0, 0, 12];
    acts(&mut st, &["power P1", "bridge E3-G3"]);
    assert!(over(&st, q));
    // G3 stands at the far end of a bridge and joins the city
    again(&mut st, q);
    native(&mut st, q, "G3");
    act(&mut st, "build G3");
    assert!(over(&st, q));
    assert_eq!((st.p[q].coins, st.p[q].sci, st.p[q].city_count()), (38, [0; 4], 1));
    assert_eq!(st.city & bit(at("G3")), bit(at("G3")));
}

/// A group that would do joins an own city over the bridge and is no new one.
#[test]
fn i19_bridge_to_an_own_city_founds_no_other() {
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W, G2 W, G3 W, H1 W, H2 W");
    st.city = hexes("G2 G3 H1 H2");
    city_tiles(&mut st, q, &[CT_TOOLS]);
    st.p[q].bowl = [0, 0, 12];
    acts(&mut st, &["power P1", "bridge E2-G2"]);
    assert!(over(&st, q));
    assert_eq!((st.p[q].coins, st.city), (40, st.p[q].occ));
}

#[test]
fn i19_bridge_between_two_groups_founds_one_city() {
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E1 W, E2 G, G2 G, G3 W");
    st.p[q].bowl = [0, 0, 12];
    acts(&mut st, &["power P1", "bridge E2-G2", "city CT4", "level law", "level engineering"]);
    assert!(over(&st, q));
    assert_eq!((st.p[q].coins, st.p[q].city_count(), st.p[q].sci), (48, 1, [0, 1, 1, 0]));
}

/// Palace 11: a city tile without a city, so without bridges.
#[test]
fn i19_gives_nothing_for_the_tile_of_palace_11() {
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    st.palaces |= 1 << 11;
    build(&mut st, q, "E3 G");
    span(&mut st, q, "E3-G3, E3-F4");
    acts(&mut st, &["palace E3", "palace tile 11", "city CT4"]);
    assert!(over(&st, q));
    assert_eq!((st.p[q].coins, st.p[q].sci), (40 - 6 + 6, [0; 4]));
}

/// Palace 11 from a draft, whose own build founds a city as well: two tiles,
/// two times C14, but only the city on the map has a bridge.
#[test]
fn i19_pays_only_the_city_on_the_map_when_palace_11_is_built() {
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    own(&mut st, q, CP_FOUND);
    st.p[q].palace = 11;
    st.palaces &= !(1 << 11);
    build(&mut st, q, "E1 G, E2 W, E3 W, D2 W");
    span(&mut st, q, "E2-G2");
    act(&mut st, "palace E1");
    let (mut tiles, mut levels, mut books) = (0, 0, 0);
    while !over(&st, q) {
        let x = match asked(&st) {
            "city" => {
                tiles += 1;
                "city CT4"
            }
            "levels" => {
                levels += 1;
                "level law"
            }
            _ => {
                books += 1;
                "gain law"
            }
        };
        act(&mut st, x);
    }
    // two levels for the one bridge
    assert_eq!((tiles, levels, books), (2, 2, 2));
    assert_eq!((st.p[q].coins, st.p[q].vp, st.p[q].keys), (40 - 6 + 2 * 6 + 2, 20 + 2 * (6 + 4), 2));
}

/// Palace 14: the bridges of all groups around the river hex count, for the
/// value and for the reward.
#[test]
fn i19_counts_all_bridges_of_a_river_city() {
    let (mut st, q) = table(3);
    palace(&mut st, q, 14);
    build(&mut st, q, "E3 G, D2 W, D4 G, C4 W");
    span(&mut st, q, "E3-G3, D4-F4");
    assert!(!can(&st, "river city D3"), "value 6 without the innovation");
    invented(&mut st, q, IN_PONTE);
    acts(&mut st, &["river city D3", "city CT4"]);
    assert_eq!(st.p[q].coins, 40 + 6 + 4);
    // two levels for each bridge
    acts(&mut st, &["level law", "level banking", "level law", "level banking"]);
    assert_eq!((st.p[q].sci, asked(&st), st.to_move()), ([2, 2, 0, 0], "main", q));
}

/// The power value of bridges exists for cities only.
#[test]
fn i19_bridges_give_no_power_when_somebody_builds() {
    let (mut st, q) = table(3);
    let a = (q + 1) % 3;
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E2 G, C5 W");
    span(&mut st, q, "E2-G2");
    build(&mut st, a, "E0 W, H1 W");
    native(&mut st, a, "E1 G2");
    // beside the Guild, and at the far end of the bridge
    for x in ["build E1", "build G2"] {
        let mut st = st.clone();
        st.sp = 0;
        st.task(T_MAIN, a, 0, 0);
        act(&mut st, x);
        assert_eq!((st.top().kind, st.to_move(), st.top().a), (T_LEECH, q, 2), "{x}");
    }
}

/// With Palace 8 a value of 6 is enough, bridges included.
#[test]
fn i19_and_palace_8_need_a_value_of_six() {
    for eight in [true, false] {
        let (mut st, q) = table(3);
        invented(&mut st, q, IN_PONTE);
        if eight {
            palace(&mut st, q, 8);
        }
        build(&mut st, q, "E1 W, E2 G, E3 W");
        span(&mut st, q, "E2-G2");
        native(&mut st, q, "D2");
        act(&mut st, "build D2");
        assert_eq!(asked(&st), if eight { "city" } else { "main" });
    }
}

/// An Annex counts as a building of value 1; placing it can found a city,
/// which pays C14 and I19.
#[test]
fn an_annex_founds_a_city_with_c14_and_i19() {
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    own(&mut st, q, CP_FOUND);
    st.p[q].annex = 2;
    build(&mut st, q, "E1 W, E2 G, E3 G");
    span(&mut st, q, "E2-G2");
    acts(&mut st, &["annex E1", "city CT4", "level law", "level law", "gain law"]);
    assert_eq!((st.p[q].vp, st.p[q].coins, st.p[q].sci[LAW], st.p[q].books[LAW]), (30, 48, 2, 1));
    assert!(over(&st, q));
}

/// Bridges of others that end at an own building are no own bridges, and one
/// that only touches a projection belongs to no city.
#[test]
fn i19_counts_neither_foreign_bridges_nor_those_of_a_projection() {
    let (mut st, q) = table(3);
    let a = (q + 1) % 3;
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    build(&mut st, a, "G2 W");
    span(&mut st, a, "E2-G2");
    projections(&mut st, q, "D4");
    span(&mut st, q, "D4-F4");
    invent(&mut st, q, IN_PONTE);
    act(&mut st, "skip");
    assert!(over(&st, q));
    assert_eq!(st.city, 0);
}

/// Case 9: 5, 6, 7, 8, 11 buildings in the largest group.
#[test]
fn i20_pays_for_the_largest_group() {
    let row = ["E0", "E1", "E2", "E3", "D2", "D1", "D0", "C0", "C1", "C2", "B0"];
    for (n, vp) in [(1, 0), (4, 0), (5, 0), (6, 12), (7, 18), (8, 24), (9, 24), (11, 24)] {
        let (mut st, q) = table(3);
        for (i, x) in row[..n].iter().enumerate() {
            build(&mut st, q, &format!("{x} {}", if i % 3 == 0 { "G" } else { "W" }));
        }
        // a second group does not add to it
        build(&mut st, q, "I11 S, I10 S");
        invent(&mut st, q, IN_METROPOLIS);
        assert_eq!(st.p[q].vp, 20 + vp, "{n} buildings");
        assert!(over(&st, q));
    }
}

#[test]
fn i20_groups_are_linked_by_sides_and_own_bridges_only() {
    let worth = |f: &dyn Fn(&mut State, usize)| {
        let (mut st, q) = table(3);
        f(&mut st, q);
        invent(&mut st, q, IN_METROPOLIS);
        st.p[q].vp - 20
    };
    let two = "E1 W, E2 W, E3 W, G2 W, G3 W, H1 W";
    assert_eq!(
        worth(&|st, q| {
            build(st, q, two);
            span(st, q, "E2-G2");
        }),
        12
    );
    assert_eq!(
        worth(&|st, q| {
            build(st, q, two);
            span_white(st, q, "E3-G3");
        }),
        12
    );
    // sailing does not link, nor does somebody else's bridge
    assert_eq!(
        worth(&|st, q| {
            build(st, q, two);
            st.p[q].sail = 3;
            own(st, q, CP_REACH);
            span(st, (q + 1) % 3, "E2-G2");
        }),
        0
    );
    // a projection between them neither links nor counts
    assert_eq!(
        worth(&|st, q| {
            build(st, q, "E0 W, E1 W, F0 W, D2 W, E3 W, C2 W");
            projections(st, q, "E2");
        }),
        0
    );
    assert_eq!(
        worth(&|st, q| {
            build(st, q, "E0 W, E1 W, E2 W, E3 W, D2 W");
            projections(st, q, "D1");
        }),
        0
    );
    // nor does the river hex of a Palace 14 city
    assert_eq!(
        worth(&|st, q| {
            palace(st, q, 14);
            build(st, q, "E2 W, E3 G, D2 W, D4 G, C4 W, D5 W");
            st.city = hexes("E2 E3 D2 D4 C4 D5 D3");
            city_tiles(st, q, &[CT_TOOLS]);
        }),
        0
    );
}

#[test]
fn i20_counts_cities_and_neutral_buildings_but_no_annex() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 G, D1 Tn, D0 Wn");
    st.city = hexes("E1 E2 E3 D2 D1 D0");
    city_tiles(&mut st, q, &[CT_TOOLS]);
    invent(&mut st, q, IN_METROPOLIS);
    assert_eq!(st.p[q].vp, 32);
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 G, D1 W");
    st.annex = hexes("E1 E2");
    st.city = hexes("E1 E2 E3 D2 D1");
    city_tiles(&mut st, q, &[CT_TOOLS]);
    invent(&mut st, q, IN_METROPOLIS);
    assert_eq!(st.p[q].vp, 20);
}

/// Case 10, and the kinds that are not in it.
#[test]
fn i21_adds_up_the_power_values_of_all_buildings() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E0 W, A4 W, C5 W, H6 W, E3 G, F7 G, I11 S, B10 P, D11 Tn");
    invent(&mut st, q, IN_CONSTITUTION);
    assert_eq!(st.p[q].vp, 20 + 15);
    assert!(over(&st, q));
    // University 3, Monument 4, neutral Workshop 1, two Annexes; nothing for
    // bridges or a projection
    let (mut st, q) = table(3);
    invented(&mut st, q, IN_PONTE);
    build(&mut st, q, "E3 U, H6 Mn, I11 Wn");
    build(&mut st, (q + 1) % 3, "E2 G");
    st.annex = hexes("E3 I11 E2");
    span(&mut st, q, "E3-G3, E3-F4");
    projections(&mut st, q, "D2");
    invent(&mut st, q, IN_CONSTITUTION);
    assert_eq!(st.p[q].vp, 20 + 3 + 4 + 1 + 2);
}

// ---------------------------------------------------- 5. book actions (6) ----
#[test]
fn b7_gives_a_scholar_for_one_book_of_any_discipline() {
    let (mut st, q) = table(3);
    assert!(!can(&st, "book B7"));
    st.p[q].books = [0, 1, 0, 1];
    act(&mut st, "book B7");
    assert_eq!((asked(&st), offers(&st)), ("pay book", vec!["pay law".to_string(), "pay medicine".into()]));
    act(&mut st, "pay medicine");
    assert_eq!((st.p[q].scholars, st.p[q].books, st.p[q].deployed), (3, [0, 1, 0, 0], 0));
    // once for the whole table
    let a = st.to_move();
    st.p[a].books = [3; 4];
    assert!(!can(&st, "book B7") && can(&st, "book B9"));
    st.p[a].locks = 1;
    act(&mut st, "book B7");
    assert_eq!(asked(&st), "pay book");
    act(&mut st, "pay law");
    assert_eq!((st.p[a].scholars, st.p[a].locks), (3, 0));
}

#[test]
fn b7_needs_a_scholar_in_the_supply() {
    let (mut st, q) = table(3);
    st.p[q].books = [1, 0, 0, 0];
    (st.p[q].scholars, st.p[q].deployed) = (2, 3);
    projections(&mut st, q, "I5 I6");
    assert!(!can(&st, "book B7"));
    // case 24: the Mechas may take it for their own reward
    st.p[q].faction = MECHAS;
    acts(&mut st, &["book B7", "level law"]);
    assert_eq!((st.p[q].scholars, st.p[q].vp, st.p[q].sci, sum(&st.p[q])), (2, 23, [0, 1, 0, 0], 0));
}

#[test]
fn b8_pays_a_point_for_each_workshop() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, E3 W, H6 W, I11 Wn, F7 G");
    build(&mut st, (q + 1) % 3, "E2 W");
    st.p[q].books = [1, 0, 0, 0];
    assert!(!can(&st, "book B8"));
    st.p[q].books = [1, 0, 1, 0];
    act(&mut st, "book B8");
    assert_eq!((st.p[q].vp, sum(&st.p[q])), (24, 0));
    assert!(over(&st, q));
}

/// Any empty hex of the home terrain, printed or made by somebody, without
/// reach and without cost. Not one with a projection.
#[test]
fn b9_puts_a_workshop_on_any_empty_native_hex() {
    let (mut st, q) = table(3);
    let a = (q + 1) % 3;
    build(&mut st, q, "E3 W");
    build(&mut st, a, "A11 W");
    native(&mut st, q, "G5");
    projections(&mut st, a, "D4");
    projections(&mut st, q, "H6");
    st.p[q].books = [0, 0, 1, 2];
    acts(&mut st, &["book B9", "pay engineering", "pay medicine"]);
    assert_eq!(asked(&st), "free workshop");
    assert_eq!(named(&st, "build"), set("B6 D0 E11 F7 H1 I4 I11 G5"));
    assert!(named(&st, "terraform").is_empty() && named(&st, "partial").is_empty());
    let before = st.p[q];
    act(&mut st, "build I11");
    let p = &st.p[q];
    assert_eq!((p.tools, p.coins, p.vp, p.bowl), (before.tools, before.coins, 20, before.bowl));
    assert_eq!((p.occ, p.cnt[WORKSHOP], p.books), (hexes("E3 I11"), 2, [0, 0, 0, 1]));
    assert!(over(&st, q));
}

#[test]
fn b9_needs_a_workshop_on_the_display_and_a_hex() {
    let (mut st, q) = table(3);
    st.p[q].books = [2, 0, 0, 0];
    build(&mut st, q, "A4 W, B4 W, C5 W, D1 W, E1 W, H5 W, I6 W, I8 W");
    assert!(can(&st, "book B9"));
    build(&mut st, q, "I9 W");
    assert!(!can(&st, "book B9"), "nine Workshops stand");
    let (mut st, q) = table(3);
    st.p[q].books = [2, 0, 0, 0];
    build(&mut st, q, "E3 W");
    for x in Bits(st.terr[DESERT as usize] & !hexes("E3 I4 I11")) {
        st.set_terrain(x, SWAMP);
    }
    projections(&mut st, q, "I4");
    projections(&mut st, (q + 1) % 3, "I11");
    assert!(!can(&st, "book B9"), "no hex");
}

/// The Workshop counts as built: round tile, C10, Palace 12, tile a, the
/// Navigators and the power for neighbours.
#[test]
fn b9_is_a_full_build() {
    let (mut st, q) = table(3);
    let a = (q + 1) % 3;
    st.p[q].faction = NAVIGATORS;
    st.round_tiles[1] = 0;
    own(&mut st, q, CP_BORDER);
    palace(&mut st, q, 12);
    bonus(&mut st, q, RB_RIVER);
    build(&mut st, a, "I5 G");
    st.p[q].books = [2, 0, 0, 0];
    // I4: border, beside the river
    acts(&mut st, &["book B9", "build I4"]);
    assert_eq!((st.p[q].vp, st.p[q].coins), (20 + 2 + 3 + 2 + 2 + 2, 41));
    assert_eq!((st.top().kind, st.to_move(), st.top().a), (T_LEECH, a, 2));
}

#[test]
fn b9_scores_on_the_final_round_tiles() {
    // FS1: 2 points for a Workshop, FS4: 3 on a border hex
    for (tile, vp) in [(0, 2), (2, 3), (1, 0)] {
        let (mut st, q) = table(3);
        (st.round, st.final_tile) = (6, tile);
        st.p[q].books = [2, 0, 0, 0];
        acts(&mut st, &["book B9", "build D0"]);
        assert_eq!(st.p[q].vp, 20 + vp);
        // RS2 in the last round adds to it
        let (mut st, q) = table(3);
        (st.round, st.final_tile, st.round_tiles[5]) = (6, tile, 1);
        st.p[q].books = [2, 0, 0, 0];
        acts(&mut st, &["book B9", "build D0"]);
        assert_eq!(st.p[q].vp, 22 + vp);
    }
}

#[test]
fn b9_can_found_a_city() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_FOUND);
    build(&mut st, q, "E1 G, E2 G, D2 G");
    st.p[q].books = [2, 0, 0, 0];
    acts(&mut st, &["book B9", "build E3", "city CT8", "gain law"]);
    assert_eq!((st.p[q].vp, st.p[q].locks), (30, 1));
    assert!(over(&st, q));
}

/// A Lock Breaker opens a book action that has been used; the books are paid
/// again.
#[test]
fn new_book_actions_can_be_opened_again() {
    for (b, cost) in [("book B7", 1), ("book B8", 2), ("book B9", 2)] {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 W");
        st.p[q].books = [6, 0, 0, 0];
        act(&mut st, b);
        acts(&mut st, &vec!["pay banking"; cost]);
        if b == "book B9" {
            act(&mut st, "build E3");
        }
        again(&mut st, q);
        assert!(!can(&st, b));
        st.p[q].locks = 2;
        act(&mut st, b);
        acts(&mut st, &vec!["pay banking"; cost]);
        assert_eq!((st.p[q].locks, sum(&st.p[q])), (1, 6 - 2 * cost as i16), "{b}");
        if b == "book B9" {
            act(&mut st, "build I11");
        }
        assert!(over(&st, q));
        assert_eq!(st.used_book.count_ones(), 1);
    }
}

// ------------------------------------------- 6. bonus tiles (7), CT8 (8) ----
/// Case 17: three wooden bridges and the White Bridge. What stands at their
/// ends does not matter; bridges of others do not count.
#[test]
fn tile_k_pays_three_points_for_each_own_bridge() {
    let (mut st, q) = table(3);
    bonus(&mut st, q, RB_BRIDGES);
    build(&mut st, q, "E3 W");
    projections(&mut st, q, "F7");
    span(&mut st, q, "E3-G3, E3-F4, F7-H7");
    span(&mut st, (q + 1) % 3, "E2-G2");
    let mut three = st.clone();
    act(&mut three, "pass l");
    assert_eq!((three.p[q].vp, three.p[q].bonus), (29, RB_WORKSHOPS));
    span_white(&mut st, q, "D4-E3");
    act(&mut st, "pass l");
    assert_eq!(st.p[q].vp, 32);
    // the last round
    let (mut st, q) = table(3);
    bonus(&mut st, q, RB_BRIDGES);
    st.round = 6;
    build(&mut st, q, "E3 W");
    span(&mut st, q, "E3-G3");
    act(&mut st, "pass");
    assert_eq!(st.p[q].vp, 23);
}

#[test]
fn tile_l_pays_a_point_for_each_workshop() {
    for round in [2, 6] {
        let (mut st, q) = table(3);
        bonus(&mut st, q, RB_WORKSHOPS);
        st.round = round;
        build(&mut st, q, "E1 W, E3 W, I11 Wn, F7 G");
        build(&mut st, (q + 1) % 3, "E2 W");
        act(&mut st, if round == 6 { "pass" } else { "pass k" });
        assert_eq!(st.p[q].vp, 23);
    }
}

/// k 3 coins, l one level of choice, m 4 power.
#[test]
fn new_bonus_tiles_have_the_income_on_them() {
    for (tile, coins, power, levels) in [(RB_BRIDGES, 3, 0, 0), (RB_WORKSHOPS, 0, 0, 1), (RB_CHRONO, 0, 4, 0)] {
        let (mut st, q) = table(3);
        bonus(&mut st, q, tile);
        next_round(&mut st, q);
        for _ in 0..levels {
            assert_eq!((asked(&st), st.to_move(), offers(&st).len()), ("levels", q, 4));
            act(&mut st, "level medicine");
        }
        others(&mut st, q);
        let p = &st.p[q];
        assert_eq!((p.coins, p.bowl, p.sci[MEDICINE]), (40 + coins, [12 - power, power, 0], levels), "tile {tile}");
        assert_eq!((p.tools, p.scholars, sum(p), p.vp), (13, 2, 0, 20));
    }
}

#[test]
fn tile_m_places_one_projection_once_in_a_round() {
    let (mut st, q) = table(3);
    bonus(&mut st, q, RB_CHRONO);
    build(&mut st, q, "D0 W");
    act(&mut st, "special m");
    assert_eq!((asked(&st), named(&st, "put")), ("projection", set("D1 C0 C1 E0 E1")));
    act(&mut st, "put E1");
    let p = &st.p[q];
    assert_eq!((p.chrono, p.scholars, p.scholars_left(), p.vp, p.bowl), (hexes("E1"), 2, 4, 20, [12, 0, 0]));
    assert!(over(&st, q));
    again(&mut st, q);
    assert!(!can(&st, "special m"));
    // the projection is a start point for the next one
    st.p[q].locks = 1;
    act(&mut st, "special m");
    assert_eq!(named(&st, "put"), set("D1 C0 C1 E0 E2 F0"));
    act(&mut st, "put E2");
    assert_eq!((st.p[q].chrono, st.p[q].locks), (hexes("E1 E2"), 0));
}

/// Only offered if a projection can be placed, a Lock Breaker or not.
#[test]
fn tile_m_is_only_offered_if_a_projection_can_be_placed() {
    let base = || {
        let (mut st, q) = table(3);
        bonus(&mut st, q, RB_CHRONO);
        build(&mut st, q, "G0 W");
        st.p[q].locks = 1;
        (st, q)
    };
    let (st, _) = base();
    assert!(can(&st, "special m"));
    let (mut st, q) = base();
    st.p[q].deployed = 5;
    assert!(!can(&st, "special m"), "no scholar in the supply");
    let (mut st, q) = base();
    build(&mut st, (q + 1) % 3, "F0 W");
    assert!(!can(&st, "special m"), "no empty hex in reach");
    let (mut st, q) = base();
    projections(&mut st, (q + 1) % 3, "I5 I6 I7 I8 I9");
    projections(&mut st, (q + 2) % 3, "H5 H6 H7 H8");
    assert!(!can(&st, "special m"), "all nine are on the map");
    // a scholar turned into a tool goes back to the supply
    let (mut st, q) = base();
    st.p[q].deployed = 5;
    act(&mut st, "convert scholar tool");
    assert!(can(&st, "special m"));
}

/// The tile goes back with its X-token; the next owner uses it in the next
/// round.
#[test]
fn tile_m_can_be_used_by_two_players_in_two_rounds() {
    let (mut st, q) = table(3);
    bonus(&mut st, q, RB_CHRONO);
    build(&mut st, q, "D0 W");
    let (a, b) = ((q + 1) % 3, (q + 2) % 3);
    build(&mut st, a, "E3 W");
    st.order = [q as u8, a as u8, b as u8, 3, 4];
    acts(&mut st, &["special m", "put E1"]);
    again(&mut st, q);
    act(&mut st, "pass k");
    assert_eq!(st.to_move(), a);
    act(&mut st, "pass m");
    act(&mut st, "pass l");
    others(&mut st, a);
    while st.top().kind != T_MAIN {
        let x = offers(&st)[0].clone();
        act(&mut st, &x);
    }
    assert_eq!((st.round, st.p[a].bonus), (3, RB_CHRONO));
    again_or_main(&mut st, a);
    acts(&mut st, &["special m", "put D2"]);
    assert_eq!(st.p[a].chrono, hexes("D2"));
}

#[test]
fn ct8_gives_six_points_a_key_and_a_lock_breaker() {
    let (mut st, q) = table(3);
    question(&mut st, q, T_CITY, 0, 0);
    assert_eq!(named(&st, "city"), set("CT1 CT2 CT3 CT4 CT5 CT6 CT7 CT8"));
    act(&mut st, "city CT8");
    let p = &st.p[q];
    assert_eq!((p.vp, p.keys, p.locks, st.city_left[CT_LOCK], st.locks_left()), (26, 1, 1, 2, 8));
    assert_eq!((p.tools, p.coins, p.scholars, sum(p)), (12, 40, 2, 0));
    assert!(over(&st, q));
    // round tile RS10
    let (mut st, q) = table(3);
    st.round_tiles[1] = 9;
    question(&mut st, q, T_CITY, 0, 0);
    act(&mut st, "city CT8");
    assert_eq!(st.p[q].vp, 31);
}

#[test]
fn ct8_keeps_points_and_key_if_no_lock_breaker_is_left() {
    let (mut st, q) = table(3);
    st.p[(q + 1) % 3].locks = 9;
    question(&mut st, q, T_CITY, 0, 0);
    act(&mut st, "city CT8");
    assert_eq!((st.p[q].vp, st.p[q].keys, st.p[q].locks), (26, 1, 0));
}

#[test]
fn ct8_is_there_three_times() {
    let (mut st, q) = table(3);
    for _ in 0..3 {
        question(&mut st, q, T_CITY, 0, 0);
        act(&mut st, "city CT8");
    }
    question(&mut st, q, T_CITY, 0, 0);
    assert!(!can(&st, "city CT8"));
    assert_eq!((st.p[q].locks, st.p[q].city_count()), (3, 3));
    // C9 and League of Cities count them like the others
    act(&mut st, "city CT1");
    again(&mut st, q);
    let vp = st.p[q].vp;
    invent(&mut st, q, IN_LEAGUE);
    assert_eq!(st.p[q].vp, vp + 20);
    again(&mut st, q);
    own(&mut st, q, CP_CITY);
    act(&mut st, "pass k");
    assert_eq!(st.p[q].vp, vp + 20 + 8);
}

// ------------------------------------------- 7. base pieces (11.4 - 11.7) ----
/// Palace 16: any empty native hex, but none with a projection. The Guild
/// counts for C17.
#[test]
fn the_guild_of_palace_16_goes_to_no_projection_and_counts_for_c17() {
    let (mut st, q) = table(3);
    let a = (q + 1) % 3;
    own(&mut st, q, CP_GUILDS);
    st.palaces |= 1 << 16;
    build(&mut st, q, "E3 G");
    projections(&mut st, q, "D4");
    projections(&mut st, a, "I4");
    acts(&mut st, &["palace E3", "palace tile 16"]);
    assert_eq!(named(&st, "put"), set("A11 B6 D0 E11 F7 H1 H6 I11"));
    act(&mut st, "put I11");
    again(&mut st, q);
    act(&mut st, "special C17");
    assert_eq!((st.p[q].vp, st.p[q].coins), (21, 35));
}

/// Palace 5 and the School of innovation I15 bring a competency, the new ones
/// included.
#[test]
fn palace_5_and_the_neutral_school_can_bring_the_new_competencies() {
    let (mut st, q) = table(3);
    st.palaces |= 1 << 5;
    build(&mut st, q, "E1 G");
    acts(&mut st, &["palace E1", "palace tile 5"]);
    assert!(named(&st, "competency").is_superset(&set("C13 C14 C15 C16 C17")));
    place(&mut st, CP_CHRONO, LAW, 2);
    acts(&mut st, &["competency C15", "put E2"]);
    assert_eq!((st.p[q].chrono, st.p[q].bowl, st.p[q].tools), (hexes("E2"), [6, 6, 0], 9));
    let (mut st, q) = table(3);
    place(&mut st, CP_CHRONO, LAW, 2);
    build(&mut st, q, "E1 G");
    invent(&mut st, q, IN_SCHOOL);
    // the projection may start from the School that has just been placed
    acts(&mut st, &["put D0", "competency C15"]);
    assert_eq!(named(&st, "put"), set("D1 C0 C1 E0 E2 F0"));
    act(&mut st, "put C0");
    assert!(over(&st, q));
}

/// Palace 14 moves the marker by two, with the rewards and round tile RS11;
/// C16 stays on top.
#[test]
fn palace_14_moves_the_marker_and_c16_stays_on_top() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_REACH);
    st.palaces |= 1 << 14;
    build(&mut st, q, "E1 G");
    acts(&mut st, &["palace E1", "palace tile 14", "gain law", "gain law"]);
    assert_eq!((st.p[q].sail, st.sailing(q), st.p[q].vp), (2, 3, 20 + 2 + 2 * 3));
    assert!(over(&st, q));
}

/// Without I19 a river city needs value 7 from its buildings alone.
#[test]
fn a_river_city_without_i19_does_not_count_bridges() {
    let (mut st, q) = table(3);
    palace(&mut st, q, 14);
    build(&mut st, q, "E3 G, D2 W, D4 G, C4 W");
    span(&mut st, q, "E3-G3");
    assert!(named(&st, "river city").is_empty());
    // with value 7 it can lie on each river hex between the two groups
    build(&mut st, q, "E2 W");
    assert_eq!(named(&st, "river city"), set("C3 D3 E4"));
}

/// Communications counts groups: the White Bridge makes one of two, a
/// projection makes none.
#[test]
fn i7_counts_groups_after_the_white_bridge() {
    for (bridge, vp) in [("skip", 12), ("bridge E2-G2", 8)] {
        let (mut st, q) = table(3);
        build(&mut st, q, "E2 W, G2 W, A4 W, H6 W, I11 W");
        projections(&mut st, q, "I9");
        invent(&mut st, q, IN_PONTE);
        act(&mut st, bridge);
        again(&mut st, q);
        invent(&mut st, q, IN_COMMS);
        assert_eq!(st.p[q].vp, 20 + vp, "{bridge}");
    }
}

/// Sewerage and Census count the Workshop of book action B9, no projections
/// and no bridges.
#[test]
fn i5_and_i10_count_a_workshop_of_b9() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E3 W, F7 Wn, A4 G, A6 G, C5 G, H5 W");
    projections(&mut st, q, "E2");
    span(&mut st, q, "E3-G3");
    st.p[q].books = [2, 0, 0, 0];
    acts(&mut st, &["book B9", "build I11"]);
    let mut other = st.clone();
    again(&mut st, q);
    invent(&mut st, q, IN_SEWER);
    assert_eq!(st.p[q].vp, 20 + 2 * 4);
    again(&mut other, q);
    invent(&mut other, q, IN_CENSUS);
    assert_eq!(other.p[q].vp, 20 + 8, "seven buildings");
}

/// Steam Power at the end of the sailing track: the step is lost, C16 or not.
#[test]
fn i11_loses_the_sailing_step_at_marker_3_with_c16() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_REACH);
    st.p[q].sail = 3;
    invent(&mut st, q, IN_STEAM);
    acts(&mut st, &["gain law", "gain law"]);
    let p = &st.p[q];
    // one step of terraforming with round tile RS11
    assert_eq!((p.sail, p.tf, p.vp, p.scholars, st.sailing(q)), (3, 1, 23, 3, 4));
    assert!(over(&st, q));
}

/// Case 18, and a bridge that only touches a projection.
#[test]
fn i12_counts_the_white_bridge_but_none_that_only_touches_a_projection() {
    let worth = |bridges: &[&str], white: bool| {
        let (mut st, q) = table(3);
        build(&mut st, q, "E3 W, E2 W");
        projections(&mut st, q, "F7");
        for (i, w) in bridges.iter().enumerate() {
            if white && i == 0 {
                span_white(&mut st, q, w);
            } else {
                span(&mut st, q, w);
            }
        }
        invent(&mut st, q, IN_STEEL);
        st.p[q].vp - 20
    };
    assert_eq!(worth(&["E2-G2", "E3-G3", "E3-F4", "D4-E3"], true), 18);
    assert_eq!(worth(&["E2-G2", "E3-G3", "E3-F4"], false), 18);
    assert_eq!(worth(&["E2-G2"], true), 8);
    assert_eq!(worth(&["F7-H7"], false), 0);
    assert_eq!(worth(&["F7-H7", "E3-G3"], false), 8);
    assert_eq!(worth(&["F7-H7", "E3-G3", "E3-F4", "D4-E3"], true), 18);
}

/// Neutral buildings of I13 and I14 count for B8, tile l and C17, but B4
/// cannot use the Workshop.
#[test]
fn neutral_workshop_and_guild_count_for_the_new_tiles() {
    let (mut st, q) = table(3);
    own(&mut st, q, CP_GUILDS);
    bonus(&mut st, q, RB_WORKSHOPS);
    st.book_actions = [BA_GUILD as u8, BA_WORKSHOPS as u8, BA_HOME as u8];
    build(&mut st, q, "E3 S");
    invent(&mut st, q, IN_WORKSHOP);
    act(&mut st, "put E2");
    again(&mut st, q);
    invent(&mut st, q, IN_GUILD);
    act(&mut st, "put D2");
    again(&mut st, q);
    st.p[q].books = [2, 0, 0, 0];
    assert!(!can(&st, "book B4"), "a neutral Workshop is never upgraded");
    act(&mut st, "book B8");
    assert_eq!(st.p[q].vp, 21);
    again(&mut st, q);
    act(&mut st, "special C17");
    assert_eq!(st.p[q].vp, 22);
    again(&mut st, q);
    act(&mut st, "pass k");
    assert_eq!(st.p[q].vp, 23);
}

/// 7 scholars: hand, science display, projections. A gain stops when the
/// supply is empty (cases 20 and 24).
#[test]
fn every_gain_of_scholars_stops_at_the_supply() {
    // hand 2, display 3, two projections: the supply is empty
    let empty = || {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 S, E2 G");
        projections(&mut st, q, "I5 I6");
        st.p[q].deployed = 3;
        assert_eq!(st.p[q].scholars_left(), 0);
        (st, q)
    };
    let (mut st, q) = empty();
    st.p[q].bowl = [0, 0, 12];
    assert!(!can(&st, "convert power scholar"));
    act(&mut st, "power P2");
    assert_eq!(st.p[q].scholars, 2);
    let (mut st, q) = empty();
    invented(&mut st, q, IN_PROF);
    act(&mut st, "special I3");
    assert_eq!((st.p[q].scholars, st.p[q].vp), (2, 23));
    let (mut st, q) = empty();
    invent(&mut st, q, IN_STEAM);
    assert_eq!(st.p[q].scholars, 2);
    let (mut st, q) = empty();
    question(&mut st, q, T_CITY, 0, 0);
    act(&mut st, "city CT7");
    assert_eq!((st.p[q].scholars, st.p[q].vp), (2, 28));
    let (mut st, q) = empty();
    acts(&mut st, &["palace E2", "palace tile 20"]);
    assert_eq!((st.p[q].scholars, asked(&st)), (2, "levels"));
    let (mut st, q) = empty();
    bonus(&mut st, q, RB_SEND);
    next_round(&mut st, q);
    assert_eq!(st.p[q].scholars, 2, "School and bonus tile b");
    for (tile, disc) in [(0, LAW), (10, ENGINEERING)] {
        let (mut st, q) = empty();
        st.round_tiles[1] = tile;
        st.p[q].sci[disc] = 6;
        flow(&mut st, q, F_SCIENCE);
        others(&mut st, q);
        assert_eq!(st.p[q].scholars, 2, "science bonus of RS{}", tile + 1);
        st.check().unwrap();
    }
    // case 20: one left in the supply, two to gain
    let (mut st, q) = empty();
    st.p[q].chrono = hexes("I5");
    st.round_tiles[1] = 0;
    st.p[q].sci[LAW] = 6;
    flow(&mut st, q, F_SCIENCE);
    assert_eq!(st.p[q].scholars, 3);
}

/// Round tile RS11 pays for steps on the tracks. C16 is none.
#[test]
fn round_tiles_see_the_new_effects() {
    // RS9: 1 point for each level, here of Palace 20 with a C13 before
    let (mut st, q) = table(3);
    st.round_tiles[1] = 8;
    place(&mut st, CP_LOCK, LAW, 0);
    take(&mut st, q, CP_LOCK);
    act(&mut st, "gain law");
    assert_eq!(st.p[q].vp, 23);
    // RS10: 5 points for a city tile, each of two
    let (mut st, q) = table(3);
    st.round_tiles[1] = 9;
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W, F7 W, F8 G, E8 W, E9 G");
    span(&mut st, q, "E2-G2, F8-H8");
    invent(&mut st, q, IN_PONTE);
    acts(&mut st, &["skip", "city CT8", "level law", "level law", "city CT8", "level law", "level law"]);
    assert_eq!((st.p[q].vp, st.p[q].locks), (20 + 2 * (6 + 5), 2));
}

/// The final area: a White Bridge links like a wooden one.
#[test]
fn the_white_bridge_links_the_final_area() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E2 W, G2 W, G3 W");
    assert_eq!(st.area(q), 2);
    span_white(&mut st, q, "E2-G2");
    assert_eq!(st.area(q), 3);
}

/// River Guards: a tool in Phase I for each own bridge, the White one too.
#[test]
fn river_guards_get_a_tool_for_the_white_bridge() {
    let (mut st, q) = table(3);
    st.p[q].faction = RIVER_GUARDS;
    build(&mut st, q, "E3 W, E2 W");
    let tools = st.income_of(q).1;
    span(&mut st, q, "E2-G2, E3-G3, E3-F4");
    span_white(&mut st, q, "D4-E3");
    assert_eq!(st.income_of(q).1, tools + 4);
}

/// The game for two has the same tiles and the same rules for them.
#[test]
fn a_game_for_two_plays_the_new_tiles() {
    let (mut st, q) = table(2);
    own(&mut st, q, CP_FOUND);
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    invent(&mut st, q, IN_PONTE);
    acts(&mut st, &["bridge E2-G2", "city CT8", "level law", "level medicine", "gain law"]);
    assert_eq!((st.p[q].vp, st.p[q].coins, st.p[q].locks), (20 + 6 + 4, 42, 1));
    assert_eq!((st.p[q].sci, st.p[q].books), ([0, 1, 0, 1], [0, 1, 0, 0]));
    again(&mut st, q);
    st.p[q].books = [2, 0, 0, 0];
    act(&mut st, "book B8");
    again(&mut st, q);
    bonus(&mut st, q, RB_BRIDGES);
    act(&mut st, "pass m");
    assert_eq!(st.p[q].vp, 30 + 2 + 3);
    assert_eq!(st.bonus.count_ones(), 3);
}

/// Who has passed keeps power offers and nothing else: no action, so no space
/// can be opened.
#[test]
fn a_player_who_has_passed_opens_no_space() {
    let (mut st, q) = table(3);
    st.p[q].locks = 1;
    act(&mut st, "pass k");
    let mut turns = 0;
    while st.round == 2 {
        assert!(st.to_move() != q || st.top().kind != T_MAIN);
        let x = offers(&st).into_iter().find(|x| x.starts_with("pass")).unwrap();
        act(&mut st, &x);
        turns += 1;
    }
    assert_eq!((turns, st.p[q].locks), (2, 1));
}

/// The first income of the game: bonus tile l brings its level in round 1.
#[test]
fn tile_l_brings_a_level_in_round_1() {
    let mut rng = Rng::new(5);
    let mut seen = 0;
    for _ in 0..200 {
        let mut st = State::new(Config { players: 4, draft: 3, map: 0, exp: 1 }, &mut rng);
        let mut legal = Vec::new();
        while st.phase < PH_INCOME {
            st.legal(&mut legal);
            st.apply(legal[rng.below(legal.len())] as usize);
        }
        let mut answered = [0; 4];
        while st.phase == PH_INCOME {
            if st.top().kind == T_ADVANCE {
                answered[st.to_move()] += 1;
            }
            st.legal(&mut legal);
            st.apply(legal[rng.below(legal.len())] as usize);
        }
        for q in 0..4 {
            let want = (st.p[q].bonus == RB_WORKSHOPS) as u8 + st.p[q].has_comp(CP_TOOL_LEVEL) as u8;
            assert_eq!(answered[q], want);
            seen += (st.p[q].bonus == RB_WORKSHOPS) as u32;
        }
    }
    assert!(seen > 20);
}

// ---------------------------------------- 8. random games, checked slowly ----
/// Random games in all modes, with goods from nowhere so that a lot happens.
/// `look` sees the position before and after every action.
fn random_games(seed: u64, games: usize, mut look: impl FnMut(&State, usize, &State)) {
    random_tables(seed, games, |_, old, a, new| look(old, a, new));
}

fn random_tables(seed: u64, games: usize, mut look: impl FnMut(&Setup, &State, usize, &State)) {
    let mut rng = Rng::new(seed);
    let mut legal = Vec::new();
    for i in 0..games {
        let cfg = Config {
            players: 2 + (i % 4) as u8,
            draft: (i / 4 % NDRAFT) as u8,
            map: (i % 4 == 0 && i % 8 == 0) as u8,
            exp: 1 + (i % 3 > 0) as u8,
        };
        let setup = Setup::random(cfg, &mut rng);
        let mut st = State::from_setup(&setup);
        let mut last = 0;
        while !st.over() {
            let who = st.to_move();
            if st.top().kind == T_MAIN && !is_conversion(last) && rng.below(3) == 0 {
                let p = &mut st.p[who];
                // no more than somebody could have
                p.coins += 5 * (p.coins < 40) as i16;
                p.tools += 2 * (p.tools < 15) as i16;
                if p.books_total() < 9 {
                    (0..4).for_each(|d| p.books[d] += (rng.below(2) == 0) as u8);
                }
                p.gain_scholars(1);
                p.gain_power(3);
            }
            st.legal(&mut legal);
            let quiet = |a: u16| is_pass(a as usize) || is_conversion(a as usize);
            let rich: Vec<u16> = legal.iter().copied().filter(|&a| !quiet(a) || rng.below(25) == 0).collect();
            let pool = if rich.is_empty() { &legal } else { &rich };
            let ponte = INNOVS.act(IN_PONTE) as u16;
            let a =
                if pool.contains(&ponte) && rng.below(3) == 0 { ponte } else { pool[rng.below(pool.len())] } as usize;
            let before = st.clone();
            st.apply(a);
            look(&setup, &before, a, &st);
            last = a;
        }
    }
}

/// Whenever somebody is to move, no group is left that should be a city, and
/// no group has become one that should not.
#[test]
fn cities_in_random_games_follow_the_condition() {
    let (mut founded, mut by_bridge) = (0, 0);
    random_games(1, 500, |old, a, st| {
        for q in 0..st.n() {
            let ponte = st.p[q].has_innov(IN_PONTE);
            for g in slow_groups(st, q) {
                let m: Mask = g.iter().fold(0, |m, &x| m | bit(x));
                if st.top().kind == T_MAIN && m & st.city == 0 {
                    assert!(!slow_city(st, q, &g), "{} left out after {}", names_of(&g), describe(old, a));
                }
                // with Palace 14 a group can join a city over its river hex
                if m & old.city == 0 && m & st.city != 0 && !st.p[q].palace_is(14) {
                    assert!(slow_city(st, q, &g), "{} is no city after {}", names_of(&g), describe(old, a));
                    founded += 1;
                    let own: u32 = g.iter().map(|&x| worth(st, x)).sum();
                    by_bridge += (ponte && own < if st.p[q].palace_is(8) { 6 } else { 7 }) as u32;
                }
            }
        }
    });
    eprintln!("{founded} cities, {by_bridge} of them only with bridges");
    assert!(founded > 500 && by_bridge > 30, "{founded} {by_bridge}");
}

fn names_of(g: &BTreeSet<usize>) -> String {
    g.iter().map(|&x| name(x)).collect::<Vec<_>>().join(" ")
}

/// Points and coins that come with a city tile: those of the tile, 4 for C14,
/// round tile RS10, 2 coins and a question for each bridge the city had when it
/// was founded. Only one city at a time. While a competency waits right below,
/// C14 may be taken first: the key is there with it, its points come with the tile.
#[test]
fn city_tiles_in_random_games_bring_the_right_points_and_coins() {
    let (mut with_c14, mut with_bridges, mut c14_first) = (0, 0, 0);
    // of a new city, by its hex: the bridges, and if its building brings a competency
    let mut founded: BTreeMap<u8, (u32, bool)> = BTreeMap::new();
    random_games(2, 500, |old, a, st| {
        let q = old.to_move();
        let open = |st: &State, kind: u8| st.tasks().iter().filter(|t| t.kind == kind).count();
        for t in st.tasks().iter().filter(|t| t.kind == T_CITY) {
            if old.tasks().iter().any(|x| (x.kind, x.c) == (T_CITY, t.c)) {
                continue;
            }
            let brings = match a / N {
                H_SCHOOL | H_UNIV => true,
                H_PALACE => old.p[q].palace == 5,
                H_PLACE => old.top().kind == T_NEUTRAL && old.top().a == SCHOOL as u8,
                _ => false,
            };
            let mut bridges = 0;
            if t.c != NONE {
                let seed = t.c as usize;
                let near = if st.m().river >> seed & 1 == 1 { around(seed) } else { vec![seed] };
                let city: BTreeSet<usize> =
                    slow_groups(st, q).into_iter().filter(|g| near.iter().any(|x| g.contains(x))).flatten().collect();
                bridges = slow_bridges(st, q, &city);
            }
            founded.insert(t.c, (bridges, brings));
        }
        if old.top().kind != T_CITY || open(old, T_CITY) != 1 {
            return;
        }
        let p = &old.p[q];
        let c14 = p.has_comp(CP_FOUND);
        let event = ROUND_TILES[old.round_tiles[old.round as usize - 1] as usize].event;
        let seed = old.top().c;
        let first = COMPS.act(CP_FOUND);
        let mut legal = Vec::new();
        old.legal(&mut legal);
        // the competency is that of the building, or of the one that founded a
        // city before in this turn, whose tile has led to this one
        let below = old.tasks().iter().rev().nth(1).is_some_and(|t| t.kind == T_COMP);
        let left = !c14 && old.comp_left[CP_FOUND] > 0;
        assert_eq!(legal.contains(&(first as u16)), below && left);
        assert!(below || !left || !founded[&seed].1);
        if a == first {
            let r = &st.p[q];
            assert!(r.has_comp(CP_FOUND) && open(st, T_CITY) == 1 && open(st, T_COMP) + 1 == open(old, T_COMP));
            assert_eq!((r.keys, r.city_count(), r.coins), (p.keys + 1, p.city_count(), p.coins));
            // points for the levels of the tile at most, none of its own yet
            let levels = (r.sci.iter().sum::<u8>() - p.sci.iter().sum::<u8>()) as i16;
            assert_eq!(r.vp - p.vp, levels * (p.palace_is(18) as i16 + (event == EV_LEVEL) as i16));
            c14_first += 1;
            return;
        }
        let i = CITIES.of(a).unwrap();
        assert_eq!(st.p[q].keys, p.keys + 1 - old.top().a);
        // levels can score, and coins can come from elsewhere
        if i == CT_LEVELS || old.p[q].faction == FUTURISTS {
            return;
        }
        let mut bridges = 0;
        if p.has_innov(IN_PONTE) && seed != NONE {
            bridges = founded[&seed].0;
        }
        if p.has_innov(IN_PONTE) && seed == NONE {
            assert!(p.palace_is(11));
        }
        let vp = [4, 5, 5, 6, 7, 8, 8, 6][i] + 4 * c14 as i16 + 5 * (event == EV_CITY) as i16;
        assert_eq!(st.p[q].vp - p.vp, vp, "{}", describe(old, a));
        assert_eq!(st.p[q].coins - p.coins, 6 * (i == CT_COINS) as i16 + 2 * bridges as i16);
        let asks = |st: &State| st.tasks().iter().filter(|t| t.kind == T_ADVANCE && t.a == 2).count() as u32;
        assert_eq!(asks(st) - asks(old), bridges);
        with_c14 += c14 as u32;
        with_bridges += (bridges > 0) as u32;
    });
    eprintln!("{with_c14} with C14, {with_bridges} with bridges, {c14_first} times C14 first");
    assert!(with_c14 > 50 && with_bridges > 50 && c14_first > 5);
}

/// The same action with and without Palace 18: the difference is one point for
/// each level, whatever the action and the phase.
#[test]
fn palace_18_in_random_games_pays_for_every_level() {
    let mut paid: BTreeMap<(u8, &str), i16> = BTreeMap::new();
    random_games(3, 700, |old, a, st| {
        for q in 0..old.n() {
            if !old.p[q].palace_is(18) || old.p[q].faction == FUTURISTS {
                continue;
            }
            let mut other = old.clone();
            other.p[q].palace_on = false;
            other.apply(a);
            let sum = |st: &State| st.p[q].sci.iter().map(|&l| l as i16).sum::<i16>();
            let levels = sum(st) - sum(old);
            assert_eq!(sum(&other) - sum(old), levels);
            assert_eq!(st.p[q].vp - other.p[q].vp, levels, "{}", describe(old, a));
            if levels > 0 {
                *paid.entry((old.phase, ask(old.top()))).or_default() += levels;
            }
        }
    });
    eprintln!("{paid:?}");
    assert!(paid.iter().any(|x| x.0 .0 == PH_INCOME) && paid.values().sum::<i16>() > 300);
}

/// All points for passing, added up by the rules.
#[test]
fn passing_in_random_games_brings_the_right_points() {
    let mut seen = [0; 4];
    random_games(4, 900, |old, a, st| {
        let q = old.to_move();
        // the last one to pass starts the science bonus, or ends the game
        if old.top().kind != T_MAIN || !is_pass(a) || old.n_passed + 1 == st.cfg.players || st.round != old.round {
            return;
        }
        let p = &old.p[q];
        let count = |k: usize| Bits(p.occ).filter(|&x| old.kind_at(x) == Some(k)).count() as i16;
        if p.bonus == RB_SCHOOL && count(SCHOOL) > 0 || p.faction == FUTURISTS {
            return;
        }
        let tiles: i16 = p.cities.iter().map(|&x| x as i16).sum();
        let bridges = own_bridges(old, q).len() as i16;
        let mut vp = match p.bonus {
            RB_BIG => 4 * (count(UNIVERSITY) + count(PALACE)),
            RB_BRIDGES => 3 * bridges,
            RB_WORKSHOPS => count(WORKSHOP),
            _ => 0,
        };
        vp += match (p.palace_on, p.palace) {
            (true, 7) => 3 * count(SCHOOL),
            (true, 19) => 3 * tiles,
            _ => 0,
        };
        vp += 2 * count(GUILD) * p.has_innov(IN_TRADE) as i16;
        vp += 2 * tiles * p.has_comp(CP_CITY) as i16;
        vp += *p.sci.iter().min().unwrap() as i16 * p.has_comp(CP_LOWEST) as i16;
        assert_eq!(st.p[q].vp - p.vp, vp, "{} with {p:?}", describe(old, a));
        // the copy of these rules for the network
        assert_eq!(crate::relate::pass_points(old, q), vp);
        seen[0] += (p.bonus == RB_BRIDGES && bridges > 0) as u32;
        seen[1] += (p.bonus == RB_WORKSHOPS) as u32;
        seen[2] += (p.palace_is(19) && tiles > 0) as u32;
        seen[3] += (p.palace_is(19) && tiles > 0 && p.has_comp(CP_CITY)) as u32;
    });
    eprintln!("k {} l {} Palace 19 {} with C9 {}", seen[0], seen[1], seen[2], seen[3]);
    assert!(seen[0] > 50 && seen[1] > 50 && seen[2] > 20);
}

/// The largest area with C16, the White Bridge and projections as links.
#[test]
fn areas_in_random_games_are_linked_by_reach() {
    let mut seen = [0; 4];
    random_games(9, 120, |_, _, st| {
        if st.top().kind != T_MAIN {
            return;
        }
        let q = st.to_move();
        let p = &st.p[q];
        assert_eq!(st.area(q) as usize, slow_area(st, q), "{p:?}");
        let jumps = p.palace_is(9) || p.faction == MOLES;
        for (k, x) in [p.has_comp(CP_REACH), st.white as usize == q, p.chrono != 0, jumps].into_iter().enumerate() {
            seen[k] += x as u32;
        }
    });
    eprintln!("C16 {}, White Bridge {}, projections {}, jumps {}", seen[0], seen[1], seen[2], seen[3]);
    assert!(seen.iter().all(|&n| n > 300));
}

/// Every round starts with one more coin on each open bonus tile. Who takes a
/// tile gets its coins; the one put down has none.
#[test]
fn coins_lie_on_the_new_bonus_tiles_too() {
    let mut coins = [0u8; XBONUS];
    let mut paid = 0;
    random_games(10, 200, |old, a, st| {
        let q = old.to_move();
        if old.round == 0 {
            coins = st.bonus_coins;
            return;
        }
        if old.top().kind == T_MAIN && old.round < 6 && is_pass(a) {
            let b = PASSES.of(a).unwrap();
            if old.p[q].bonus != RB_SCHOOL
                && old.p[q].faction != FUTURISTS
                && st.round == old.round
                && st.phase == PH_ACTION
            {
                assert_eq!(st.p[q].coins - old.p[q].coins, coins[b] as i16, "tile {b}");
                paid += (b >= 10 && coins[b] > 0) as u32;
            }
            coins[b] = 0;
        }
        if st.round == old.round + 1 {
            (0..XBONUS).filter(|&b| st.bonus >> b & 1 == 1).for_each(|b| coins[b] += 1);
        }
        if st.top().kind == T_MAIN {
            assert_eq!((st.bonus.count_ones(), st.bonus_coins), (3, coins));
        }
    });
    eprintln!("{paid}");
    assert!(paid > 100);
}

/// Reach and the offers of the new spaces, worked out by hand at every turn.
#[test]
fn new_spaces_in_random_games_are_offered_by_the_rules() {
    let mut seen: BTreeMap<String, [u32; 2]> = BTreeMap::new();
    random_games(5, 160, |_, _, st| {
        for q in 0..st.n() {
            let p = &st.p[q];
            if p.home != NONE && st.round > 0 {
                let a = st.phase == PH_ACTION && p.bonus == RB_RIVER;
                let s = p.sail + p.has_comp(CP_REACH) as u8 + a as u8;
                assert_eq!(st.reach(q), slow_reach(st, q, s));
            }
        }
        if st.top().kind != T_MAIN {
            return;
        }
        let t = st.top();
        let q = t.who as usize;
        let p = &st.p[q];
        let has = |k: usize| Bits(p.occ).any(|x| st.kind_at(x) == Some(k));
        let own = |k: usize| Bits(p.occ & !st.neutral).filter(|&x| st.kind_at(x) == Some(k)).count();
        let others = (0..st.n()).fold(0, |m, r| m | st.p[r].occ | st.p[r].chrono);
        let empty = st.m().land & !others;
        let supply = 7 - p.scholars as i32 - p.deployed as i32 - p.chrono.count_ones() as i32;
        let chronos: u32 = (0..st.n()).map(|r| st.p[r].chrono.count_ones()).sum();
        let books: u8 = p.books.iter().sum();
        // a used space: with a Lock Breaker, one in a turn, and not for the second action
        let opens = |used: bool| !used || p.locks > 0 && (t.a, t.b) == (0, 0);
        let mechas = p.faction == MECHAS;
        let on = offers(st);
        let mut expect = |what: &str, want: bool| {
            assert_eq!(on.iter().any(|x| x == what), want, "{what} for {p:?}");
            seen.entry(what.into()).or_default()[want as usize] += 1;
        };
        let book = |k: usize, cost: u8| {
            st.book_actions.contains(&(k as u8)) && books >= cost && opens(st.used_book >> k & 1 == 1)
        };
        expect("book B7", book(BA_SCHOLAR, 1) && (supply > 0 || mechas));
        expect("book B8", book(BA_WORKSHOPS, 2) && (has(WORKSHOP) || mechas));
        if !mechas {
            let hexes = empty & st.terr[p.home as usize];
            expect("book B9", book(BA_HOME, 2) && own(WORKSHOP) < 9 && hexes != 0);
        }
        expect("special C17", p.has_comp(CP_GUILDS) && has(GUILD) && opens(p.used >> S_GUILDS & 1 == 1));
        let spots = slow_reach(st, q, p.sail + p.has_comp(CP_REACH) as u8) & empty;
        let m = p.bonus == RB_CHRONO && supply > 0 && chronos < 9 && spots != 0;
        expect("special m", m && opens(p.used >> S_BONUS_CHRONO & 1 == 1));
    });
    eprintln!("{seen:?}");
    assert!(seen.len() == 5 && seen.values().all(|n| n[0] > 50 && n[1] > 50));
}

type Query = std::collections::HashMap<String, String>;

/// A position as another program sends it: the public state and the question.
fn query(st: &State) -> Query {
    // splits a list or object into its parts
    fn parts(s: &str) -> Vec<&str> {
        let (mut depth, mut start, mut out) = (0, 1, Vec::new());
        for (i, c) in s.char_indices() {
            match c {
                '[' | '{' => depth += 1,
                ']' | '}' => depth -= 1,
                ',' if depth == 1 => {
                    out.push(s[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        if start < s.len() - 1 {
            out.push(s[start..s.len() - 1].trim());
        }
        out
    }
    fn put(q: &mut Query, path: &str, s: &str) {
        for part in parts(s) {
            let (key, value) = part.split_once(':').unwrap();
            let (key, value) = (key.trim().trim_matches('"'), value.trim());
            if key == "players" {
                for (k, p) in parts(value).into_iter().enumerate() {
                    put(q, &format!("{path}.players.{k}"), p);
                }
                continue;
            }
            let flat = |x: &str| if x.starts_with('[') { parts(x).join(":") } else { x.replace('"', "") };
            let listed = value.starts_with(['[', '{']);
            let v = if listed { parts(value).into_iter().map(flat).collect::<Vec<_>>().join(",") } else { flat(value) };
            q.insert(format!("{path}.{key}"), v);
        }
    }
    let (mut q, t) = (Query::new(), st.top());
    put(&mut q, "state", &crate::trace::state_json(st));
    q.insert("ask".into(), if st.over() { "over" } else { ask(t) }.into());
    q.insert("who".into(), if st.over() { "-1".into() } else { t.who.to_string() });
    for (k, v) in [("amount", t.a), ("b", t.b), ("c", t.c), ("d", t.d), ("conv_min", st.conv_min)] {
        q.insert(k.into(), v.to_string());
    }
    q
}

/// Every turn, and every question that is alone, can be sent and comes back as
/// the same position, whatever new pieces lie on the table.
#[test]
fn positions_with_the_new_tiles_survive_the_import() {
    let mut seen: BTreeMap<&str, u32> = BTreeMap::new();
    random_tables(6, 40, |setup, old, a, new| {
        // turns of the action phase, and the first question inside one
        let below: Vec<u8> = old.tasks().iter().rev().skip(1).map(|t| t.kind).collect();
        let kind = old.top().kind;
        let alone = kind == T_MAIN && below.is_empty() || old.phase == PH_ACTION && below == [T_ENDTURN];
        if !alone || ![T_MAIN, T_CITY, T_BRIDGE, T_CHRONO, T_FREEGUILD, T_GAINBOOK, T_ADVANCE, T_ADVONE].contains(&kind)
        {
            return;
        }
        // a case of its own, see the end of this file
        if old.n_passed == old.cfg.players {
            return;
        }
        let q = query(old);
        let mut got = import::snapshot(setup, &q).unwrap_or_else(|e| panic!("{e} at {}: {q:?}", asked(old)));
        assert_eq!(crate::trace::state_json(&got), crate::trace::state_json(old));
        let (mut x, mut y) = (Vec::new(), Vec::new());
        old.legal(&mut x);
        got.legal(&mut y);
        assert_eq!(x, y, "{} {q:?}", asked(old));
        got.apply(a);
        assert_eq!(
            crate::trace::state_json(&got),
            crate::trace::state_json(new),
            "{} at {}",
            describe(old, a),
            asked(old)
        );
        assert_eq!(got.top(), new.top());
        *seen.entry(asked(old)).or_default() += 1;
    });
    eprintln!("{seen:?}");
    assert!(seen.len() == 8 && seen.values().all(|&n| n > 20), "{seen:?}");
}

// --------------------------- 9. contact with the base game (1.4, 11.3-11.7) ----
/// Puts a competency on the display if this game was dealt without it.
fn in_play(st: &mut State, c: usize) {
    if st.comp_at[c] == NONE {
        let other = (0..NCOMP).find(|&o| st.comp_at[o] != NONE).unwrap();
        (st.comp_at[c], st.comp_left[c]) = (st.comp_at[other], 4);
        (st.comp_at[other], st.comp_left[other]) = (NONE, 0);
    }
}

/// The terrain one spade away from the player's home.
fn one_spade(st: &State, q: usize) -> u8 {
    (0..7).find(|&t| spades_between(t, st.p[q].home) == 1).unwrap()
}

/// All spaces of 10.4: opened again, they do the same for the same price.
#[test]
fn every_space_can_be_opened_again_and_does_the_same() {
    let give: Vec<(&str, Box<dyn Fn(&mut State, usize)>)> = vec![
        ("special e", Box::new(|st, q| bonus(st, q, RB_SPADE))),
        ("special f", Box::new(|st, q| bonus(st, q, RB_BRIDGE))),
        ("special g", Box::new(|st, q| bonus(st, q, RB_LEVEL))),
        ("special m", Box::new(|st, q| bonus(st, q, RB_CHRONO))),
        ("special palace 1", Box::new(|st, q| palace(st, q, 1))),
        ("special palace 2", Box::new(|st, q| palace(st, q, 2))),
        ("special palace 3", Box::new(|st, q| palace(st, q, 3))),
        ("special palace 4", Box::new(|st, q| palace(st, q, 4))),
        ("special palace 6", Box::new(|st, q| palace(st, q, 6))),
        ("special palace 13", Box::new(|st, q| palace(st, q, 13))),
        ("special I1", Box::new(|st, q| invented(st, q, IN_DEUS))),
        ("special I3", Box::new(|st, q| invented(st, q, IN_PROF))),
        ("special C7", Box::new(|st, q| own(st, q, CP_POWER))),
        ("special C17", Box::new(|st, q| own(st, q, CP_GUILDS))),
        ("special philosophers", Box::new(|st, q| st.p[q].faction = PHILOSOPHERS)),
        ("special psychics", Box::new(|st, q| st.p[q].faction = PSYCHICS)),
        ("power P1", Box::new(|_, _| ())),
        ("power P2", Box::new(|_, _| ())),
        ("power P3", Box::new(|_, _| ())),
        ("power P4", Box::new(|_, _| ())),
        ("power P5", Box::new(|_, _| ())),
        ("power P6", Box::new(|_, _| ())),
        ("book B1", Box::new(|st, _| st.book_actions[0] = BA_POWER as u8)),
        ("book B2", Box::new(|st, _| st.book_actions[0] = BA_LEVELS as u8)),
        ("book B3", Box::new(|st, _| st.book_actions[0] = BA_VP as u8)),
        ("book B4", Box::new(|st, _| st.book_actions[0] = BA_GUILD as u8)),
        ("book B5", Box::new(|st, _| st.book_actions[0] = BA_COINS as u8)),
        ("book B6", Box::new(|st, _| st.book_actions[0] = BA_SPADES as u8)),
        ("book B7", Box::new(|_, _| ())),
        ("book B8", Box::new(|_, _| ())),
        ("book B9", Box::new(|_, _| ())),
    ];
    for (name, f) in give {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 W, E3 G, H6 S");
        (st.p[q].bowl, st.p[q].books) = ([3, 0, 9], [4, 0, 0, 0]);
        f(&mut st, q);
        let mut fresh = st.clone();
        act(&mut fresh, name);
        (st.p[q].used, st.used_power, st.used_book) = (fresh.p[q].used, fresh.used_power, fresh.used_book);
        assert!(!can(&st, name), "{name} is used");
        st.p[q].locks = 1;
        assert!(can(&st, name), "{name} can be opened");
        act(&mut st, name);
        assert_eq!(st.p[q].locks, 0, "{name}");
        assert_eq!((asked(&st), offers(&st)), (asked(&fresh), offers(&fresh)), "{name}");
        assert_eq!(crate::trace::state_json(&st), crate::trace::state_json(&fresh), "{name}");
    }
}

/// Monks take their competency after the University and the projection of the
/// Futurists, Inventors theirs after that. C13 and C15 work at once.
#[test]
fn c13_and_c15_work_at_once_in_the_setup() {
    for (c, seat) in [(CP_LOCK, 0), (CP_LOCK, 1), (CP_CHRONO, 0), (CP_CHRONO, 1)] {
        let seats = [(INVENTORS, PLAINS), (MONKS, DESERT), (FUTURISTS, MOUNTAIN)];
        let mut st = start(&seats, &[(CP_LOCK, 0), (CP_CHRONO, 1), (CP_POWER, 2)]);
        let mut order = Vec::new();
        while st.phase == PH_SETUP {
            let (q, what) = (st.to_move(), asked(&st));
            if ["competency", "projection"].contains(&what) {
                order.push((q, what));
            }
            if what != "competency" {
                let all = offers(&st);
                let x = all.iter().find(|x| *x == "university E3").unwrap_or(&all[0]).clone();
                act(&mut st, &x);
                continue;
            }
            if q != seat {
                act(&mut st, "competency C7");
                continue;
            }
            let before = st.p[q];
            act(&mut st, &format!("competency C{}", c + 1));
            let total = |p: &Player| p.bowl[1] + 2 * p.bowl[2];
            if c == CP_LOCK {
                assert_eq!((asked(&st), st.to_move(), offers(&st).len()), ("gain book", q, 4));
                assert_eq!(st.p[q].locks, 1);
                act(&mut st, "gain medicine");
                assert_eq!(st.p[q].books[MEDICINE], before.books[MEDICINE] + 1);
            } else {
                assert_eq!((asked(&st), st.to_move()), ("projection", q));
                assert_eq!(named(&st, "put"), slow(&st, q, 0));
                assert_eq!((st.p[q].tools, total(&st.p[q])), (before.tools + 1, total(&before) + 6));
                let x = offers(&st)[0].clone();
                act(&mut st, &x);
                assert_eq!((st.p[q].chrono.count_ones(), st.p[q].scholars), (1, before.scholars));
            }
        }
        assert_eq!(order, [(2, "projection"), (1, "competency"), (0, "competency")]);
        // no Lock Breaker or projection is lost before the first turn
        assert_eq!(st.p[seat].locks, (c == CP_LOCK) as u8);
        assert_eq!(st.p[seat].chrono.count_ones(), (c == CP_CHRONO) as u32);
    }
}

/// The key of the city that the Palace founds can be used for its four levels.
#[test]
fn palace_20_can_use_the_key_of_the_city_of_its_own_build() {
    for drafted in [true, false] {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 G, E2 G, E3 W, D2 W");
        st.p[q].sci[LAW] = 6;
        if drafted {
            st.p[q].palace = 20;
            st.palaces &= !(1 << 20);
        }
        acts(&mut st, &["palace E1", "city CT4"]);
        if !drafted {
            act(&mut st, "palace tile 20");
        }
        assert_eq!(st.p[q].scholars, 3);
        acts(&mut st, &["level law", "level law", "yes", "level law", "level law"]);
        assert_eq!((st.p[q].sci[LAW], st.p[q].keys), (10, 0));
        assert!(over(&st, q));
    }
}

#[test]
fn i19_levels_can_use_the_key_of_their_city() {
    // the second level in the same discipline or in another one
    for (second, sci) in [("level banking", [8, 7, 7, 7]), ("level medicine", [7, 7, 7, 8])] {
        let (mut st, q) = table(3);
        invented(&mut st, q, IN_PONTE);
        build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
        span(&mut st, q, "E3-G3");
        native(&mut st, q, "D1");
        st.p[q].sci = [6, 7, 7, 7];
        acts(&mut st, &["build D1", "city CT4", "level banking", second, "yes"]);
        assert_eq!((st.p[q].sci, st.p[q].keys), (sci, 0));
        assert!(over(&st, q));
    }
}

/// Every free or cheap Terraform and Build may end on the own hex with a
/// projection of an earlier turn: with a Workshop, or as changed land on which
/// the projection stays.
#[test]
fn every_terraform_and_build_can_end_on_the_own_projection() {
    let sources: Vec<(&str, Box<dyn Fn(&mut State, usize)>)> = vec![
        ("P5", Box::new(|st, _| act(st, "power P5"))),
        ("P6", Box::new(|st, _| act(st, "power P6"))),
        (
            "e",
            Box::new(|st, q| {
                bonus(st, q, RB_SPADE);
                act(st, "special e");
            }),
        ),
        (
            "Palace 2",
            Box::new(|st, q| {
                palace(st, q, 2);
                act(st, "special palace 2");
            }),
        ),
        (
            "I1",
            Box::new(|st, q| {
                invented(st, q, IN_DEUS);
                act(st, "special I1");
            }),
        ),
        (
            "B6",
            Box::new(|st, q| {
                st.book_actions[0] = BA_SPADES as u8;
                st.p[q].books = [3, 0, 0, 0];
                act(st, "book B6");
            }),
        ),
        (
            "CT3",
            Box::new(|st, q| {
                question(st, q, T_CITY, 0, 0);
                act(st, "city CT3");
            }),
        ),
        (
            "C5",
            Box::new(|st, q| {
                in_play(st, CP_SPADES);
                take(st, q, CP_SPADES);
            }),
        ),
        (
            "Palace 15",
            Box::new(|st, q| {
                st.palaces |= 1 << 15;
                question(st, q, T_PALACE, 0, 0);
                acts(st, &["palace tile 15", "first"]);
            }),
        ),
    ];
    for (what, f) in sources {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 W");
        projections(&mut st, q, "E2");
        let t = one_spade(&st, q);
        st.set_terrain(at("E2"), t);
        st.p[q].bowl = [0, 0, 12];
        // round tile RS8: 2 points for each spade
        st.round_tiles[1] = 7;
        f(&mut st, q);
        assert_eq!(asked(&st), "spades", "{what}");
        assert!(can(&st, "build E2") && can(&st, "terraform E2") && !can(&st, "partial E2"), "{what}");
        let before = st.p[q];
        // without the Workshop the projection stays, and nothing is paid
        let kept = |st: &State, spades: i16| {
            let p = &st.p[q];
            assert_eq!((p.occ, p.chrono), (before.occ, before.chrono), "{what}");
            assert_eq!((p.tools, p.coins, p.scholars), (before.tools, before.coins, before.scholars), "{what}");
            assert_eq!(p.vp, before.vp + 2 * spades, "{what}");
        };
        let mut bare = st.clone();
        act(&mut bare, "terraform E2");
        assert_eq!(bare.terrain_at(at("E2")), before.home, "{what}");
        kept(&bare, 1);
        // land that needs one spade more than there are can come closer
        let n = st.top().a;
        if n < 3 {
            let mut far = st.clone();
            let t = (0..7).find(|&t| spades_between(t, before.home) == n + 1).unwrap();
            far.set_terrain(at("E2"), t);
            assert!(can(&far, "partial E2"), "{what}");
            act(&mut far, "partial E2");
            assert_eq!(spades_between(far.terrain_at(at("E2")), before.home), 1, "{what}");
            kept(&far, n as i16);
        }
        act(&mut st, "build E2");
        if asked(&st) == "spades" {
            act(&mut st, "skip");
        }
        let p = &st.p[q];
        assert_eq!((p.occ, p.chrono, st.projections_left()), (hexes("E1 E2"), 0, 9), "{what}");
        assert_eq!((p.tools, p.coins), (before.tools - 1, before.coins - 2), "{what}");
        assert_eq!((p.scholars, p.vp), (before.scholars + 1, before.vp + 2), "{what}");
    }
}

/// Neutral buildings may take the place of an own projection, with spades from
/// tools only. The scholar comes to the hand.
#[test]
fn every_neutral_building_can_stand_on_the_own_projection() {
    let all = [IN_WORKSHOP, IN_GUILD, IN_SCHOOL, IN_UNIVERSITY, IN_PALACE, IN_MONUMENT];
    for i in all.into_iter().map(Some).chain([None]) {
        for spade in [false, true] {
            let (mut st, q) = table(3);
            build(&mut st, q, "E1 W");
            projections(&mut st, q, "E2");
            let t = if spade { one_spade(&st, q) } else { DESERT };
            st.set_terrain(at("E2"), t);
            match i {
                Some(i) => invent(&mut st, q, i),
                None => {
                    in_play(&mut st, CP_TOWER);
                    take(&mut st, q, CP_TOWER);
                }
            }
            assert_eq!(asked(&st), "neutral");
            let before = st.p[q];
            act(&mut st, "put E2");
            let p = &st.p[q];
            assert_eq!((p.occ, p.chrono, st.neutral), (hexes("E1 E2"), 0, hexes("E2")));
            assert_eq!((p.scholars, p.tools), (before.scholars + 1, before.tools - 3 * spade as i16));
            assert_eq!(st.terrain_at(at("E2")), DESERT);
        }
    }
}

/// A Workshop on the own projection scores like any other: round tile, C10,
/// Palace 12, tile a, Navigators. Neighbours get their power now.
#[test]
fn a_workshop_on_the_own_projection_is_a_full_build() {
    let (mut st, q) = table(3);
    let a = (q + 1) % 3;
    st.p[q].faction = NAVIGATORS;
    st.round_tiles[1] = 0;
    own(&mut st, q, CP_BORDER);
    palace(&mut st, q, 12);
    bonus(&mut st, q, RB_RIVER);
    build(&mut st, a, "I5 G");
    projections(&mut st, q, "I4");
    act(&mut st, "build I4");
    assert_eq!((st.p[q].vp, st.p[q].coins, st.p[q].tools), (20 + 2 + 3 + 2 + 2 + 2, 40 - 2 + 1, 11));
    assert_eq!((st.p[q].scholars, st.p[q].chrono), (3, 0));
    assert_eq!((st.top().kind, st.to_move(), st.top().a), (T_LEECH, a, 2));
}

/// The spades of the science bonus may change the land under the own
/// projection, fully or partly, for the Blessed as for everybody. There is no
/// Workshop with them: it stays a projection.
#[test]
fn spades_of_the_science_bonus_work_under_the_own_projection() {
    for (tile, far) in [(3, 1), (3, 2), (3, 3), (9, 1), (9, 2), (9, 3)] {
        let (mut st, q) = table(3);
        st.p[q].faction = BLESSED;
        build(&mut st, q, "E1 W");
        projections(&mut st, q, "E2");
        let t = one_spade(&st, q);
        for x in ["D1", "D2"] {
            st.set_terrain(at(x), t);
        }
        let from_home = |st: &State| spades_between(st.terrain_at(at("E2")), st.p[q].home);
        let t = (0..7).find(|&t| spades_between(t, st.p[q].home) == far).unwrap();
        st.set_terrain(at("E2"), t);
        st.round_tiles[1] = tile;
        st.p[q].sci = [4; 4];
        flow(&mut st, q, F_SCIENCE);
        // one spade
        assert_eq!((asked(&st), st.to_move(), st.top().a), ("spades", q, 1));
        // D2 is beside the projection only
        let on = named(&st, "terraform");
        assert!(on.contains("D1") && on.contains("D2"), "{on:?}");
        assert_eq!((on.contains("E2"), named(&st, "partial").contains("E2")), (far == 1, far > 1));
        assert!(!can(&st, "build E2"));
        // but for the land it is as if the spade had been declined
        let mut other = st.clone();
        act(&mut other, "skip");
        act(&mut st, if far == 1 { "terraform E2" } else { "partial E2" });
        assert_eq!((from_home(&st), from_home(&other)), (far - 1, far));
        let of = |st: &State| {
            let p = &st.p[q];
            (st.round, p.occ, p.chrono, p.scholars, p.tools, p.coins, p.bowl, p.vp)
        };
        assert_eq!((of(&st), st.p[q].chrono), (of(&other), hexes("E2")));
    }
}

/// Bridges of P1, tile f and Palace 15 may start at an own projection.
#[test]
fn bridges_may_start_at_the_own_projection() {
    let sources: Vec<(&str, Box<dyn Fn(&mut State, usize)>)> = vec![
        ("P1", Box::new(|st, _| act(st, "power P1"))),
        (
            "f",
            Box::new(|st, q| {
                bonus(st, q, RB_BRIDGE);
                act(st, "special f");
            }),
        ),
        (
            "Palace 15",
            Box::new(|st, q| {
                st.palaces |= 1 << 15;
                question(st, q, T_PALACE, 0, 0);
                acts(st, &["palace tile 15", "second"]);
            }),
        ),
    ];
    for (what, f) in sources {
        let (mut st, q) = table(3);
        build(&mut st, q, "E1 W");
        projections(&mut st, q, "F7");
        projections(&mut st, (q + 1) % 3, "E3");
        st.p[q].bowl = [0, 0, 12];
        f(&mut st, q);
        assert_eq!((asked(&st), named(&st, "bridge")), ("bridge", set("F7-H7 F7-G6")), "{what}");
        act(&mut st, "bridge F7-H7");
        assert_eq!(st.p[q].bridges, 1);
    }
}

/// An Annex needs a building.
#[test]
fn no_annex_goes_on_a_projection() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E1 W, H6 Tn");
    projections(&mut st, q, "E2");
    st.p[q].annex = 2;
    assert_eq!(named(&st, "annex"), set("E1 H6"));
}

/// The free Guild of the Urbaneers is a build: tile c, Palace 13, round tiles
/// RS3 and RS4, final tile FS2.
#[test]
fn the_free_guild_of_the_urbaneers_scores_like_any_other() {
    for (case, vp) in [(0, 0), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3)] {
        let (mut st, q) = table(3);
        st.p[q].faction = URBANEERS;
        match case {
            1 => bonus(&mut st, q, RB_GUILD),
            2 => palace(&mut st, q, 13),
            3 => st.round_tiles[1] = 2,
            4 => st.round_tiles[1] = 3,
            5 => (st.round, st.final_tile) = (6, 1),
            _ => {}
        }
        build(&mut st, q, "E1 W, E2 G, E3 G, D2 W, H6 Wn, F7 W");
        native(&mut st, q, "D1");
        acts(&mut st, &["build D1", "city CT4"]);
        assert_eq!(asked(&st), "free guild");
        // any own Workshop, in the city or not, but no neutral one
        assert_eq!(named(&st, "guild"), set("E1 D1 D2 F7"));
        assert!(can(&st, "skip"));
        act(&mut st, "guild F7");
        assert_eq!((st.p[q].vp, st.p[q].bowl), (20 + 6 + vp, [9, 3, 0]), "case {case}");
        assert_eq!((st.kind_at(at("F7")), st.p[q].cnt[GUILD]), (Some(GUILD), 3));
        assert!(over(&st, q));
    }
}

/// Case 25: the Urbaneers build Palace 11.
#[test]
fn urbaneers_get_their_reward_for_palace_11() {
    let (mut st, q) = table(3);
    st.p[q].faction = URBANEERS;
    st.palaces |= 1 << 11;
    build(&mut st, q, "E1 G, F7 W");
    acts(&mut st, &["palace E1", "palace tile 11", "city CT8"]);
    assert_eq!((asked(&st), st.p[q].bowl, st.p[q].locks), ("free guild", [9, 3, 0], 1));
    act(&mut st, "guild F7");
    assert_eq!((st.p[q].vp, st.kind_at(at("F7"))), (26, Some(GUILD)));
    assert!(over(&st, q));
}

/// The Aristocrats' tool and spades come besides the 5 points of RS6 and RS7,
/// for a neutral University or Palace too.
#[test]
fn aristocrats_and_round_tiles_for_big_buildings() {
    for tile in [5, 6] {
        for case in 0..4 {
            for n in [2, 3] {
                let (mut st, q) = table(n);
                st.p[q].faction = ARISTOCRATS;
                st.round_tiles[1] = tile;
                st.palaces |= 1 << 17;
                build(&mut st, q, "E1 S, H6 G");
                let tools = match case {
                    0 => {
                        acts(&mut st, &["university E1", "competency C17"]);
                        12 - 5 + 1
                    }
                    1 => {
                        acts(&mut st, &["palace H6", "palace tile 17"]);
                        12 - 4 + 1
                    }
                    2 => {
                        invent(&mut st, q, IN_UNIVERSITY);
                        act(&mut st, "put E2");
                        12 + 1
                    }
                    _ => {
                        invent(&mut st, q, IN_PALACE);
                        act(&mut st, "put E2");
                        12 + 1
                    }
                };
                // the spades for a neutral building are bought
                let spades = if case < 2 { 0 } else { 3 * spades_between(st.m().terrain[at("E2")], DESERT) as i16 };
                assert_eq!((asked(&st), st.top().a), ("spades", if n == 2 { 2 } else { 3 }), "case {case}");
                assert_eq!(st.p[q].tools, tools - spades, "case {case}");
                assert_eq!(st.p[q].vp, 20 + 5 + 10 * (case == 1) as i16);
            }
        }
    }
}

/// C16 taken with the University already carries the Aristocrats' spades over
/// the river.
#[test]
fn c16_helps_the_spades_of_the_aristocrats() {
    for (c, far) in [(CP_REACH, true), (CP_GUILDS, false)] {
        let (mut st, q) = table(3);
        st.p[q].faction = ARISTOCRATS;
        build(&mut st, q, "E3 S");
        acts(&mut st, &["university E3", &format!("competency C{}", c + 1)]);
        assert_eq!((asked(&st), can(&st, "build G2")), ("spades", far));
    }
}

/// Points of base pieces can bring the Futurists to 30: Palace 17, C4, the
/// Monument, and C2 in Phase I.
#[test]
fn points_of_base_pieces_bring_the_futurists_their_projection() {
    for case in 0..4 {
        let (mut st, q) = table(3);
        st.p[q].faction = FUTURISTS;
        (st.p[q].profit, st.p[q].vp) = ([1, NONE], [20, 25, 23, 27][case]);
        build(&mut st, q, "E1 G");
        match case {
            0 => {
                st.palaces |= 1 << 17;
                acts(&mut st, &["palace E1", "palace tile 17"]);
            }
            1 => {
                in_play(&mut st, CP_ONCE);
                take(&mut st, q, CP_ONCE);
            }
            // the points or the building first, both would do
            2 => {
                invent(&mut st, q, IN_MONUMENT);
                if asked(&st) == "neutral" {
                    act(&mut st, "put E2");
                }
            }
            _ => {
                own(&mut st, q, CP_VP_COINS);
                next_round(&mut st, q);
                assert_eq!(st.phase, PH_INCOME);
            }
        }
        assert_eq!((asked(&st), st.p[q].vp, st.p[q].profit[0]), ("projection", 30, NONE), "case {case}");
        assert_eq!(named(&st, "put"), slow(&st, q, 0));
    }
}

/// Each use of a new book action pays the Mechas 3 points and a level, also
/// one of a space that was opened again. RS9 and Palace 18 see the level.
#[test]
fn mechas_are_paid_for_each_new_book_action() {
    for (b, own_vp, build_it) in [("book B7", 0, false), ("book B8", 2, false), ("book B9", 0, true)] {
        let (mut st, q) = table(3);
        st.p[q].faction = MECHAS;
        palace(&mut st, q, 18);
        st.round_tiles[1] = 8;
        build(&mut st, q, "E1 W, E3 W");
        (st.p[q].books, st.p[q].locks) = ([6, 0, 0, 0], 1);
        for turn in 1..=2i16 {
            act(&mut st, b);
            while asked(&st) == "pay book" {
                act(&mut st, "pay banking");
            }
            if build_it {
                act(&mut st, if turn == 1 { "build I11" } else { "build I4" });
            }
            assert!(asked(&st).starts_with("levels") && offers(&st).len() == 4, "{b}");
            act(&mut st, "level law");
            assert_eq!((st.p[q].vp, st.p[q].sci[LAW] as i16), (20 + turn * (own_vp + 3 + 2), turn), "{b}");
            again(&mut st, q);
        }
        assert!(!can(&st, b) && st.p[q].locks == 0);
    }
}

/// The new competencies count for the Libellas, wherever they come from.
#[test]
fn libellas_are_paid_for_a_new_competency_from_any_source() {
    for case in 0..3 {
        let (mut st, q) = table(3);
        (st.p[q].faction, st.p[q].libella) = (LIBELLAS, 0b1111);
        place(&mut st, CP_LOCK, LAW, 1);
        build(&mut st, q, "E1 G");
        match case {
            0 => act(&mut st, "school E1"),
            1 => {
                st.palaces |= 1 << 5;
                acts(&mut st, &["palace E1", "palace tile 5"]);
            }
            _ => {
                invent(&mut st, q, IN_SCHOOL);
                act(&mut st, "put E2");
            }
        }
        let tools = st.p[q].tools;
        act(&mut st, "competency C13");
        let mut chosen = 0;
        while !over(&st, q) {
            match asked(&st) {
                "libella tile" => {
                    chosen += 1;
                    act(&mut st, "libella L1");
                }
                "gain book" => act(&mut st, "gain medicine"),
                x => panic!("{x} is asked"),
            }
        }
        let p = &st.p[q];
        // the place gives 2 levels and 1 book, the faction one more of each
        assert_eq!((p.sci, p.books, chosen), ([0, 3, 0, 0], [0, 2, 0, 1], 1), "case {case}");
        assert_eq!((p.locks, p.tools, st.locks_left()), (2, tools + 1, 7));
    }
}

/// Points for passing in the last round come before the final scoring, for the
/// last player too.
#[test]
fn new_points_for_passing_count_in_the_last_round() {
    for n in [2, 3] {
        let points = |b: u8, tile: u8| {
            let (mut st, q) = table(n);
            st.round = 6;
            build(&mut st, q, "E1 W, E3 W");
            span(&mut st, q, "E3-G3, E3-F4");
            city_tiles(&mut st, q, &[CT_TOOLS, CT_LOCK]);
            bonus(&mut st, q, b);
            palace(&mut st, q, tile);
            // the others have passed
            st.n_passed = n - 1;
            for (k, r) in (0..n as usize).filter(|&r| r != q).enumerate() {
                st.p[r].passed = true;
                st.next_order[k] = r as u8;
            }
            act(&mut st, "pass");
            assert!(st.over());
            st.p[q].vp
        };
        let base = points(RB_COINS, 7);
        assert_eq!(points(RB_BRIDGES, 7), base + 6);
        assert_eq!(points(RB_WORKSHOPS, 7), base + 2);
        assert_eq!(points(RB_COINS, 19), base + 6);
        assert_eq!(points(RB_BRIDGES, 19), base + 12);
    }
}

/// Illusionists pay one less for a space that is opened again, and score again.
#[test]
fn illusionists_score_for_a_power_action_that_is_opened_again() {
    let (mut st, q) = table(3);
    st.p[q].faction = ILLUSIONISTS;
    (st.p[q].bowl, st.p[q].locks) = ([0, 0, 12], 1);
    act(&mut st, "power P3");
    again(&mut st, q);
    act(&mut st, "power P3");
    let p = &st.p[q];
    assert_eq!((p.bowl, p.tools, p.vp, p.locks), ([6, 0, 6], 12 + 4, 22, 0));
}

/// The special action of the Psychics twice in a round. The second action can
/// be the one that opens it only in a new turn.
#[test]
fn psychics_open_their_own_space_in_a_later_turn() {
    let (mut st, q) = table(3);
    st.p[q].faction = PSYCHICS;
    st.p[q].locks = 1;
    act(&mut st, "special psychics");
    assert_eq!((asked(&st), st.to_move(), st.p[q].bowl), ("main", q, [7, 5, 0]));
    assert!(!can(&st, "special psychics"));
    act(&mut st, "scholar law 3");
    again(&mut st, q);
    act(&mut st, "special psychics");
    assert_eq!((st.p[q].locks, st.to_move()), (0, q));
    act(&mut st, "scholar law 2");
    assert!(over(&st, q));
}

// ------------------------------------------- 10. where the engine differs ----
/// FAILS. Section 5.1, point 8: the White Bridge comes first, and then all own
/// groups are checked. Two groups that would do alone and are joined by the
/// White Bridge are one city, which pays for its three bridges once.
#[test]
fn white_bridge_that_joins_two_groups_makes_one_city_of_them() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E3 G, E2 G, E1 W, D1 W, D4 G, D5 G, C4 W, C5 W");
    span(&mut st, q, "E2-G2, D5-E7");
    invent(&mut st, q, IN_PONTE);
    act(&mut st, "bridge D4-E3");
    let (mut tiles, mut levels) = (0, 0);
    while !over(&st, q) {
        match asked(&st) {
            "city" => {
                tiles += 1;
                act(&mut st, "city CT4");
            }
            "key" => act(&mut st, "skip"),
            _ => {
                assert_eq!(asked(&st), "levels");
                levels += 1;
                let x = offers(&st)[levels % 4].clone();
                act(&mut st, &x);
            }
        }
    }
    // two levels, each of choice, and 2 coins for each bridge
    assert_eq!((tiles, levels, st.p[q].coins), (1, 3 * 2, 40 + 6 + 3 * 2));
}

/// FAILS for the same reason: over the White Bridge the group touches an own
/// city and joins it without a reward (points 8 and 10).
#[test]
fn white_bridge_that_joins_a_group_to_a_city_founds_none() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E3 G, E2 G, E1 W, D1 W, D4 S, D5 S, C4 W, C5 G");
    span(&mut st, q, "E2-G2");
    st.city = hexes("D4 D5 C4 C5");
    city_tiles(&mut st, q, &[CT_TOOLS]);
    invent(&mut st, q, IN_PONTE);
    act(&mut st, "bridge D4-E3");
    assert!(over(&st, q), "{} is asked", asked(&st));
}

/// FAILS. Section 5.1, point 5: a city pays for the bridges that are part of
/// it. Two cities are founded at once with a bridge each; the first tile brings
/// a Workshop that joins them, and the second city is paid for both bridges.
#[test]
fn i19_pays_each_bridge_once_if_the_first_tile_joins_two_new_cities() {
    let (mut st, q) = table(3);
    build(&mut st, q, "E2 G, E3 G, D2 W, C2 W, A0 W, B0 G, C0 G, D0 W");
    span(&mut st, q, "E2-G2, A2-B0");
    invent(&mut st, q, IN_PONTE);
    acts(&mut st, &["skip", "city CT3"]);
    // with the first tile both cities have their keys
    assert_eq!((st.p[q].keys, st.p[q].city_count()), (2, 1));
    acts(&mut st, &["build D1", "level law", "level law", "city CT4"]);
    let mut asks = 0;
    while !over(&st, q) {
        assert_eq!(asked(&st), "levels");
        act(&mut st, "level medicine");
        asks += 1;
    }
    // two levels for the one bridge; 2 coins for the Workshop, 6 of the tile,
    // 2 for each of two bridges
    assert_eq!((asks, st.p[q].coins, st.p[q].keys), (2, 40 - 2 + 6 + 2 * 2, 2));
}

/// FAILS. X24: a Lock Breaker from a Palace 14 river city, which comes before
/// the action, is not usable in the same turn (10.3: from the next own turn on).
#[test]
fn a_lock_breaker_of_a_river_city_waits_for_the_next_turn() {
    let (mut st, q) = table(3);
    palace(&mut st, q, 14);
    build(&mut st, q, "E3 G, D2 G, D4 G, C4 W");
    (st.p[q].bowl, st.used_power) = ([0, 0, 12], 1 << PA_TOOLS);
    acts(&mut st, &["river city D3", "city CT8"]);
    assert_eq!((asked(&st), st.to_move(), st.p[q].locks), ("main", q, 1));
    assert!(!can(&st, "power P3"));
}

/// FAILS. X21 and section 6: the Mechas may take a book action that gives
/// nothing, but B9 needs a legal hex.
#[test]
fn the_mechas_need_a_hex_for_b9() {
    let (mut st, q) = table(3);
    st.p[q].faction = MECHAS;
    st.p[q].books = [2, 0, 0, 0];
    build(&mut st, q, "E3 S");
    assert!(can(&st, "book B8"), "without a Workshop, for 3 points and a level");
    assert!(can(&st, "book B9"));
    for x in Bits(st.terr[DESERT as usize] & !hexes("E3")) {
        st.set_terrain(x, SWAMP);
    }
    assert!(!can(&st, "book B9"));
}

/// FAILS. The same for B4 and a Workshop that can be upgraded.
#[test]
fn the_mechas_need_a_workshop_for_b4() {
    let (mut st, q) = table(3);
    st.p[q].faction = MECHAS;
    st.book_actions[0] = BA_GUILD as u8;
    st.p[q].books = [2, 0, 0, 0];
    build(&mut st, q, "E3 S, H6 Wn");
    assert!(!can(&st, "book B4"));
}

/// FAILS. Section 1.4: who has several things to do in the last step of the
/// setup chooses their order. For Inventors in the Desert who take C15 it
/// matters: a spade first can go to the hex where the projection then lies.
#[test]
fn inventors_of_the_desert_choose_between_spade_and_projection() {
    let mut st =
        start(&[(INVENTORS, DESERT), (BLESSED, PLAINS), (GOBLINS, MOUNTAIN)], &[(CP_CHRONO, 0), (CP_TOWER, 1)]);
    act(&mut st, "workshop E3");
    for _ in 0..4 {
        let x = offers(&st)[0].clone();
        act(&mut st, &x);
    }
    act(&mut st, "workshop E11");
    // the Tower of C11 is asked about in the same way
    let mut tower = st.clone();
    act(&mut tower, "competency C11");
    assert_eq!(asked(&tower), "order");
    act(&mut st, "competency C15");
    assert_eq!(asked(&st), "tile order");
}

/// FAILS. 11.2 and X24: the bonus tile changes hands after all other effects of
/// passing, so its +1 counts for a projection that the points for passing bring
/// to the Futurists.
#[test]
fn a_projection_gained_while_passing_still_sails_with_tile_a() {
    let (mut st, q) = table(3);
    st.p[q].faction = FUTURISTS;
    (st.p[q].profit, st.p[q].vp) = ([1, NONE], 29);
    own(&mut st, q, CP_CITY);
    city_tiles(&mut st, q, &[CT_TOOLS]);
    bonus(&mut st, q, RB_RIVER);
    build(&mut st, q, "E3 W");
    let want = slow(&st, q, 1);
    act(&mut st, "pass k");
    assert_eq!((asked(&st), st.p[q].vp), ("projection", 31));
    assert_eq!(named(&st, "put"), want);
}

/// FAILS for the same reason: a tile a that is taken while passing counts for
/// that projection, although it does nothing before the next round (Q28).
#[test]
fn a_projection_gained_while_passing_does_not_sail_with_a_new_tile_a() {
    let (mut st, q) = table(3);
    st.p[q].faction = FUTURISTS;
    (st.p[q].profit, st.p[q].vp) = ([1, NONE], 29);
    own(&mut st, q, CP_CITY);
    city_tiles(&mut st, q, &[CT_TOOLS]);
    st.bonus = 1 << RB_RIVER | 1 << RB_BRIDGES | 1 << RB_CHRONO;
    build(&mut st, q, "E3 W");
    let want = slow(&st, q, 0);
    act(&mut st, "pass a");
    assert_eq!((asked(&st), named(&st, "put")), ("projection", want));
}

/// FAILS. The Futurists are the last to pass and come to 30 points by it: the
/// position with this question cannot be sent. If somebody is still in the
/// round it can.
#[test]
fn a_projection_for_the_last_player_to_pass_survives_the_import() {
    for others_passed in [1, 2] {
        let seats = [(FUTURISTS, DESERT), (BLESSED, FOREST), (GOBLINS, MOUNTAIN)];
        let mut s = dealt(&seats, &[]);
        s.bonus = vec![RB_WORKSHOPS, RB_COINS, RB_POWER, RB_BIG, RB_SEND, RB_GUILD];
        let mut st = drafted(&s, &seats);
        while st.phase != PH_ACTION {
            let x = offers(&st);
            let sides = x.iter().find(|x| *x == "second");
            let x = sides.unwrap_or(&x[0]).clone();
            act(&mut st, &x);
        }
        let q = 0;
        bonus(&mut st, q, RB_WORKSHOPS);
        // two Workshops: 2 points
        st.p[q].vp = 28;
        // some others pass, everybody else goes on until the Futurists do
        while asked(&st) != "projection" {
            let who = st.to_move();
            st.p[who].scholars = 1;
            let all = offers(&st);
            let pass = if who == q { st.n_passed == others_passed } else { st.n_passed < others_passed };
            let word = if asked(&st) != "main" {
                ""
            } else if pass {
                "pass"
            } else {
                "scholar law 1"
            };
            act(&mut st, all.iter().find(|x| x.starts_with(word)).unwrap());
        }
        assert_eq!((asked(&st), st.p[q].vp), ("projection", 30));
        let got = import::snapshot(&s, &query(&st));
        assert_eq!(got.err(), None, "{others_passed} others have passed");
    }
}

/// FAILS for the same reason as the two tests on the White Bridge: the cities
/// that the other bridges of its owner make are waiting while it is asked for,
/// and a position sent at that moment has lost them.
#[test]
fn cities_waiting_for_the_white_bridge_survive_the_import() {
    let (mut all, mut wrong) = (0, 0);
    random_tables(8, 150, |setup, old, _, _| {
        if old.top().kind != T_BRIDGE || old.top().a != 2 {
            return;
        }
        let (mut a, mut b) = (old.clone(), import::snapshot(setup, &query(old)).unwrap());
        a.apply(A_SKIP);
        b.apply(A_SKIP);
        all += 1;
        wrong += (a.top().kind != b.top().kind || crate::trace::state_json(&a) != crate::trace::state_json(&b)) as u32;
    });
    assert!(all > 50);
    assert_eq!(wrong, 0, "of {all}");
}

/// A scholar in the hand that becomes a tool makes room for a projection (9.2,
/// point 4). `legal` offers that, and the list for the search has to as well.
#[test]
fn the_search_may_turn_a_scholar_into_a_tool_for_a_projection() {
    let (mut st, q) = table(3);
    bonus(&mut st, q, RB_CHRONO);
    build(&mut st, q, "E1 W");
    (st.p[q].scholars, st.p[q].deployed) = (2, 5);
    assert!(can(&st, "convert scholar tool") && !can(&st, "special m"));
    let mut next = st.clone();
    act(&mut next, "convert scholar tool");
    assert!(can(&next, "special m"));
    let sees = |st: &State, what: &str| {
        let mut out = Vec::new();
        st.sensible(&mut out);
        out.iter().any(|&a| describe(st, a as usize) == what)
    };
    assert!(sees(&st, "convert scholar tool"));
    assert!(sees(&next, "special m"));
    // with one in the supply there is no need for it, and nothing else to pay for
    st.p[q].deployed = 4;
    (st.p[q].tools, st.p[q].coins, st.p[q].bowl) = (0, 0, [12, 0, 0]);
    assert!(sees(&st, "special m") && !sees(&st, "convert scholar tool"));
    st.p[q].deployed = 5;
    assert!(!sees(&st, "special m") && sees(&st, "convert scholar tool"));
}

/// The Lizards found a city, take tile CT3 with its two spades and use them before those of their own bonus.
/// What is left over after one of them has paid for a Workshop is no spade of that bonus: the free Workshop
/// has to wait. Before 2026-12-30 it could go on the hex of the paid one, or make a tenth Workshop.
#[test]
fn the_free_workshop_of_the_lizards_waits_for_a_paid_one() {
    let (mut st, q) = table(3);
    st.p[q].faction = LIZARDS;
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    native(&mut st, q, "D1");
    acts(&mut st, &["build D1", "city CT3", "first", "build E0"]);
    assert_eq!((st.top().kind, st.top().c as usize), (T_SPADES, at("E0")), "the paid Workshop waits");
    assert_eq!(named(&st, "build"), set(""));
    act(&mut st, "skip");
    let there = |st: &State| (st.kinds[WORKSHOP] & st.p[q].occ).count_ones() as u8;
    assert_eq!((st.p[q].cnt[WORKSHOP], there(&st)), (4, 4));
    // now the spade of the bonus, and the free Workshop at once or after it
    assert_eq!(st.top().kind, T_SPADES);
    assert!(can(&st, "build D0"));
    act(&mut st, "build D0");
    while st.top().kind == T_SPADES || st.top().kind == T_LIZBUILD {
        act(&mut st, "skip");
    }
    assert_eq!((st.p[q].cnt[WORKSHOP], there(&st)), (5, 5));
}

/// The same with an own projection in reach of the spade that is left: it may change the land there, but the
/// Workshop that has been paid for is not forgotten over it.
#[test]
fn a_paid_workshop_of_the_lizards_is_not_lost_over_a_projection() {
    let (mut st, q) = table(3);
    st.p[q].faction = LIZARDS;
    build(&mut st, q, "E1 W, E2 G, E3 G, D2 W");
    native(&mut st, q, "D1");
    projections(&mut st, q, "C1");
    acts(&mut st, &["build D1", "city CT3", "first", "build E0"]);
    assert!(!can(&st, "build C1"));
    while st.top().kind == T_SPADES || st.top().kind == T_LIZBUILD {
        act(&mut st, "skip");
    }
    assert!(st.p[q].occ >> at("E0") & 1 == 1, "nothing stands on E0");
}
