//! The setup, the six new factions and their meeting with the base factions
//! and home lands, checked against the specification of the expansion.
//! Numbers in here come from the specification and the printed pieces, never
//! from the engine. "3.2", "X6" are sections and open points of SPEC.md, "Q21"
//! is one of RULINGS.md.

use super::*;
use crate::hex::parse;
use crate::trace::{ask, describe, state_json};
use std::collections::{BTreeMap, BTreeSet};

// ---------------------------------------------------------------- helpers ----
/// Home land, faction, Palace tile and bonus tile of a seat.
type Seat = (u8, u8, u8, u8);

/// The competencies on the display, three places for each discipline: 3 levels;
/// 2 levels and 1 book; 1 level and 2 books.
const PLACES: [usize; NCOMP] = [
    CP_SEND, CP_CITY, CP_BOOK_POWER, // banking
    CP_SPADES, CP_TOWER, CP_LOWEST, // law
    CP_CHRONO, CP_REACH, CP_FOUND, // engineering
    CP_LOCK, CP_ONCE, CP_GUILDS, // medicine
];

const TRACK: u8 = 10; // RS11, pays for track steps only
const SPADE: u8 = ROUND_SPADE_TILE; // RS8, 2 VP per spade
const GUILD_ROUND: u8 = 2; // RS3, 3 VP per Guild
const LEVEL: u8 = 8; // RS9, 1 VP per level
const BIG: u8 = 5; // RS6, 5 VP per Palace or University

fn at(hex: &str) -> usize {
    parse(hex).unwrap()
}

fn mask(hexes: &str) -> Mask {
    hexes.split_whitespace().map(|h| bit(at(h))).sum()
}

/// `mine` first, then others from `all` up to `k`.
fn fill(mine: impl Iterator<Item = u8>, all: std::ops::Range<u8>, k: usize) -> Vec<u8> {
    let mut v: Vec<u8> = mine.collect();
    let more: Vec<u8> = all.filter(|x| !v.contains(x)).collect();
    v.extend(more);
    v.truncate(k);
    v
}

/// A deal in which every seat can get its tiles.
fn deal(draft: u8, seats: &[Seat]) -> Setup {
    let n = seats.len();
    let mut s = Setup::random(Config { players: n as u8, draft, map: 0, exp: 1 }, &mut Rng::new(7));
    let standard = draft == DRAFT_STANDARD;
    s.colors = fill(seats.iter().map(|s| s.0), 0..7, if standard { 7 } else { 6 });
    s.factions = fill(seats.iter().map(|s| s.1), 0..12, if standard { 7 } else { n + 1 });
    s.bonus = fill(seats.iter().map(|s| s.3), 0..13, if standard { 10 } else { n + 3 });
    if standard {
        s.palaces = vec![17, 1, 2, 5, 9, 18];
        s.palaces.truncate(n + 2);
    } else {
        s.palaces = fill(seats.iter().map(|s| s.2), 1..17, n + 1);
    }
    s.competencies = PLACES.map(|c| c as u8);
    s.round_tiles = [TRACK; 6];
    s
}

/// The game after the draft, at the first question of the setup.
fn drafted(s: &Setup, seats: &[Seat]) -> State {
    let mut st = State::from_setup(s);
    let mut legal = Vec::new();
    while st.phase == PH_DRAFT {
        let (home, faction, palace, bonus) = seats[st.to_move()];
        st.legal(&mut legal);
        let a = legal.iter().map(|&a| a as usize).find(|&a| {
            a == A_COLOR + home as usize
                || FACTIONS.of(a) == Some(faction as usize)
                || PALACES.of(a) == Some(palace as usize - 1)
                || BONUSES.of(a) == Some(bonus as usize)
        });
        st.apply(a.expect("a tile of this seat"));
    }
    for (q, s) in seats.iter().enumerate() {
        assert_eq!((st.p[q].home, st.p[q].faction, st.p[q].bonus), (s.0, s.1, s.3));
    }
    st
}

/// Plays the setup on until seat 0 is asked something after its two Workshops
/// on `own`. The others take their first option.
fn settled(st: &mut State, own: [&str; 2]) {
    loop {
        let name = match (st.to_move(), ask(st.top())) {
            (0, "place") => format!("workshop {}", own[st.p[0].start_ws as usize]),
            (0, "gain book") if st.p[0].start_ws == 0 => "gain law".into(),
            (0, _) if st.p[0].start_ws == 2 => return,
            _ => options(st).into_iter().next().unwrap(),
        };
        act(st, &name);
    }
}

/// Seat 0 as given, the others with tiles that do nothing in these tests.
fn seats(first: Seat, n: usize) -> Vec<Seat> {
    let pick = |all: [u8; 6], mine: u8, k: usize| *all.iter().filter(|&&x| x != mine).nth(k).unwrap();
    let mut v = vec![first];
    for k in 0..n - 1 {
        v.push((
            pick([WASTELAND, LAKE, SWAMP, FOREST, PLAINS, DESERT], first.0, k),
            pick([PHILOSOPHERS, NAVIGATORS, BLESSED, GOBLINS, FELINES, PSYCHICS], first.1, k),
            pick([1, 4, 13, 12, 7, 6], first.2, k),
            pick([RB_COINS, RB_POWER, RB_SEND, RB_GUILD, RB_BIG, RB_SCHOOL], first.3, k),
        ));
    }
    v
}

/// Round 2 of a game for `n`, seat 0 to move, nothing on the map. Everybody has
/// 10 tools, 20 coins and power 5/7/0, no scholars and no books.
fn table_in(draft: u8, first: Seat, n: usize) -> State {
    let seats = seats(first, n);
    let mut st = drafted(&deal(draft, &seats), &seats);
    let mut legal = Vec::new();
    while st.phase != PH_ACTION {
        st.legal(&mut legal);
        st.apply(*legal.last().unwrap() as usize);
    }
    st.terr = st.m().terr;
    st.kinds = [0; KINDS];
    (st.neutral, st.annex, st.city, st.fresh) = (0, 0, 0, 0);
    (st.n_bridge, st.white, st.bridge_owner) = (0, NONE, [NONE; 16]);
    (st.top12, st.city_left) = ([NONE; 4], [3; XCITY]);
    for c in 0..XCOMP {
        st.comp_left[c] = if st.comp_at[c] == NONE { 0 } else { 4 };
    }
    for q in 0..n {
        let p = st.p[q];
        st.p[q] = Player {
            faction: p.faction,
            home: p.home,
            palace: p.palace,
            bonus: p.bonus,
            coins: 20,
            tools: 10,
            bowl: [5, 7, 0],
            ..Player::new()
        };
    }
    st.round = 2;
    assert_eq!((st.to_move(), st.top().kind), (0, T_MAIN));
    st.check().unwrap();
    st
}

fn table(first: Seat, n: usize) -> State {
    table_in(DRAFT_DRAFTING, first, n)
}

/// Buildings of seat `q`, on land that is made to fit.
fn build(st: &mut State, q: usize, kind: usize, hexes: &str) {
    for h in hexes.split(' ') {
        st.set_terrain(at(h), st.p[q].home);
        st.put(q, at(h), kind, false);
    }
}

fn neutral(st: &mut State, q: usize, kind: usize, hex: &str) {
    st.set_terrain(at(hex), st.p[q].home);
    st.put(q, at(hex), kind, true);
}

/// The Palace of seat `q` with its tile at work.
fn palace(st: &mut State, q: usize, tile: u8, hex: &str) {
    build(st, q, PALACE, hex);
    (st.p[q].palace, st.p[q].palace_on) = (tile, true);
}

/// A projection from an earlier turn.
fn projection(st: &mut State, q: usize, hex: &str) {
    st.p[q].chrono |= bit(at(hex));
}

fn bridge(st: &mut State, q: usize, a: &str, b: &str) {
    let (i, d) = bridge_between(at(a), at(b)).unwrap();
    st.add_bridge(q, i, d);
}

fn give_comp(st: &mut State, q: usize, c: usize) {
    st.p[q].comps |= 1 << c;
    st.comp_left[c] = st.comp_left[c].saturating_sub(1);
}

fn give_innov(st: &mut State, q: usize, i: usize) {
    st.p[q].innov |= 1 << i;
    st.p[q].n_innov += 1;
    st.innov_at[i] = NONE;
}

/// The innovation is on the display for 2 banking books and 3 others, and seat
/// 0 has exactly these.
fn offer_innov(st: &mut State, i: usize) {
    st.innov_at[i] = 0;
    st.p[0].books = [5, 0, 0, 0];
}

/// Bonus tile `b`, which nobody has, lies open.
fn lay_open(st: &mut State, b: u8) {
    assert!((0..st.n()).all(|q| st.p[q].bonus != b));
    if st.bonus >> b & 1 == 0 {
        st.bonus = st.bonus & (st.bonus - 1) | 1 << b;
    }
    st.bonus_coins[b as usize] = 0;
}

fn options(st: &State) -> BTreeSet<String> {
    let mut legal = Vec::new();
    st.legal(&mut legal);
    let names: BTreeSet<String> = legal.iter().map(|&a| describe(st, a as usize)).collect();
    assert_eq!(names.len(), legal.len(), "one name twice");
    names
}

fn can(st: &State, name: &str) -> bool {
    options(st).contains(name)
}

/// Is any use of this hex on offer?
fn touches(st: &State, hex: &str) -> bool {
    options(st).iter().any(|o| o.split(' ').any(|w| w == hex))
}

/// Hexes of the options with this verb.
fn hexes(st: &State, verb: &str) -> BTreeSet<String> {
    options(st).iter().filter_map(|o| o.strip_prefix(verb)?.strip_prefix(' ')).map(String::from).collect()
}

fn set(names: &str) -> BTreeSet<String> {
    names.split_whitespace().map(String::from).collect()
}

fn act(st: &mut State, name: &str) {
    let mut legal = Vec::new();
    st.legal(&mut legal);
    let a = legal.iter().find(|&&a| describe(st, a as usize) == name);
    let a = *a.unwrap_or_else(|| panic!("\"{name}\" is not on offer: {} {:?}", ask(st.top()), options(st)));
    st.apply(a as usize);
    st.check().unwrap_or_else(|e| panic!("{e} after {name}"));
}

fn play(st: &mut State, names: &[&str]) {
    for name in names {
        act(st, name);
    }
}

/// Who is asked, what, and the number that goes with it.
fn asked(st: &State) -> (usize, &'static str, u8) {
    (st.to_move(), ask(st.top()), st.top().a)
}

/// Every position in which the answers to the questions can end.
fn outcomes(st: &State, end: impl Fn(&State) -> bool) -> Vec<State> {
    let key = |s: &State| format!("{} {:?}", state_json(s), s.tasks());
    let mut todo = vec![st.clone()];
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut legal = Vec::new();
    while let Some(s) = todo.pop() {
        if end(&s) {
            out.push(s);
            continue;
        }
        s.legal(&mut legal);
        for &a in &legal {
            let mut next = s.clone();
            next.apply(a as usize);
            next.check().unwrap();
            if seen.insert(key(&next)) {
                todo.push(next);
            }
        }
        assert!(seen.len() < 200_000, "too many positions");
    }
    out
}

/// The next main question, or a question to somebody else.
fn over_for_seat_0(s: &State) -> bool {
    s.to_move() != 0 || s.top().kind == T_MAIN
}

/// Everybody passes. Questions on the way get their first answer; stops at the
/// first question for which `stop` holds.
fn pass_until(st: &mut State, stop: impl Fn(&State) -> bool) {
    let mut legal = Vec::new();
    for _ in 0..200 {
        if stop(st) {
            return;
        }
        st.legal(&mut legal);
        let a = legal.iter().copied().find(|&a| is_pass(a as usize)).unwrap_or(legal[0]);
        st.apply(a as usize);
        st.check().unwrap();
    }
    panic!("never came to that question");
}

// ------------------------------------------------------ 1. pieces and setup ----
/// 1.3: how many pieces are drawn, and from which piles.
#[test]
fn piles_for_every_number_of_players() {
    let mut rng = Rng::new(1);
    let mut seen: BTreeMap<&str, BTreeSet<u8>> = BTreeMap::new();
    for i in 0..4000 {
        let n = 2 + i % 4;
        let draft = (i / 4 % NDRAFT) as u8;
        let cfg = Config { players: n as u8, draft, map: 0, exp: 1 };
        let s = Setup::random(cfg, &mut rng);
        let standard = draft == DRAFT_STANDARD;
        let mut look = |what: &'static str, tiles: &[u8], k: usize| {
            assert_eq!(tiles.len(), k, "{what} for {n}, mode {draft}");
            assert_eq!(tiles.iter().collect::<BTreeSet<_>>().len(), k, "{what} twice");
            seen.entry(what).or_default().extend(tiles);
        };
        look("competencies", &s.competencies, 12);
        look("innovations", &s.innovations, 2 * n + 2);
        look("book actions", &s.book_actions, 3);
        look("factions", &s.factions, if standard { 7 } else { n + 1 });
        look("bonus tiles", &s.bonus, if standard { 10 } else { n + 3 });
        look("displays", &s.colors, if standard { 7 } else { 6 });
        look(if standard { "Palaces with 17" } else { "Palaces" }, &s.palaces, n + 1 + standard as usize);
        assert_eq!(s.palaces.contains(&17), standard);
        let st = State::from_setup(&s);
        assert_eq!(st.city_left, [3; 8]);
        assert_eq!((st.locks_left(), st.projections_left()), (9, 9));
        assert_eq!(st.comp_left.iter().map(|&k| k as u32).sum::<u32>(), 48);
    }
    let all = |r: std::ops::Range<u8>| r.collect::<BTreeSet<u8>>();
    assert_eq!(seen["competencies"], all(0..17));
    assert_eq!(seen["innovations"], all(0..21));
    assert_eq!(seen["book actions"], all(0..9));
    assert_eq!(seen["factions"], all(0..18));
    assert_eq!(seen["bonus tiles"], all(0..13));
    assert_eq!(seen["Palaces with 17"], all(1..21));
    let mut drawn = all(1..21);
    drawn.remove(&17);
    assert_eq!(seen["Palaces"], drawn);
}

/// 2.1 and cases 2, 3: goods, levels and power of every pairing.
#[test]
fn start_goods_of_the_new_factions() {
    let levels = [
        (ARISTOCRATS, [0, 1, 1, 0]),
        (FUTURISTS, [0, 1, 0, 1]),
        (URBANEERS, [1, 1, 0, 0]),
        (LIBELLAS, [0, 0, 0, 0]),
        (MECHAS, [0, 0, 2, 0]),
        (RIVER_GUARDS, [0, 1, 0, 1]),
    ];
    for draft in [DRAFT_STANDARD, DRAFT_DRAFTING] {
        for (faction, sci) in levels {
            for home in 0..7 {
                let seats = seats((home, faction, 3, RB_COINS), 3);
                let st = drafted(&deal(draft, &seats), &seats);
                let p = &st.p[0];
                let what = format!("{} on {}", FACTION_NAMES[faction as usize], TERRAIN_NAMES[home as usize]);
                assert_eq!((p.vp, p.coins), (20, 15), "{what}");
                assert_eq!(p.tools, if home == WASTELAND { 4 } else { 3 }, "{what}");
                assert_eq!(p.scholars, (home == SWAMP) as u8, "{what}");
                assert_eq!(p.sail, (home == LAKE) as u8, "{what}");
                assert_eq!(p.sci, sci.map(|l| l + (home == FOREST) as u8), "{what}");
                let bowl = match (faction, home) {
                    (ARISTOCRATS, SWAMP) => [0, 11, 1],
                    (ARISTOCRATS, FOREST) => [0, 12, 0],
                    (ARISTOCRATS, _) => [1, 11, 0],
                    (_, SWAMP) | (MECHAS, FOREST) => [3, 9, 0],
                    (_, FOREST) => [4, 8, 0],
                    _ => [5, 7, 0],
                };
                assert_eq!(p.bowl, bowl, "{what}");
                let locks = (faction == MECHAS) as u8;
                assert_eq!((p.locks, st.locks_left()), (locks, 9 - locks), "{what}");
                assert_eq!(p.libella, if faction == LIBELLAS { 0b1111 } else { 0 }, "{what}");
                assert_eq!(p.books_total(), 0, "{what}");
            }
        }
    }
}

/// 1.4 with every faction that has a step of its own, in both kinds of modes.
#[test]
fn order_of_the_setup() {
    let seats = [
        (DESERT, RIVER_GUARDS, 1, RB_COINS),
        (PLAINS, MONKS, 12, RB_POWER),
        (LAKE, FUTURISTS, 13, RB_SEND),
        (SWAMP, INVENTORS, 7, RB_GUILD),
        (FOREST, OMAR, 2, RB_BIG),
    ];
    for draft in [DRAFT_STANDARD, DRAFT_DRAFTING] {
        let mut st = drafted(&deal(draft, &seats), &seats);
        let mut log = Vec::new();
        while st.phase == PH_SETUP {
            let (who, what, k) = asked(&st);
            log.push((who, what));
            let mut options = options(&st).into_iter();
            let choice = match what {
                "place" if who == 0 => if st.p[0].start_ws == 0 { "workshop D4" } else { "workshop E3" }.to_string(),
                "place" if who == 1 => {
                    // the University stands before the Futurists' projection
                    assert_eq!(st.projections(), 0);
                    "university G2".into()
                }
                "competency" if who == 1 => "competency C15".into(),
                "competency" => "competency C5".into(),
                "spades" => {
                    assert_eq!(k, if who == 0 { 1 } else { 2 });
                    "skip".into()
                }
                "bridge" => "bridge D4-E3".into(),
                _ => options.find(|o| o != "skip").unwrap(),
            };
            act(&mut st, &choice);
        }
        let start = [(2, "future income"), (2, "future income"), (2, "profit side"), (2, "profit side")];
        assert_eq!(log[..4], start, "layout before the first Workshop, X8");
        let places: Vec<usize> = log[4..14].iter().map(|x| x.0).collect();
        assert!(log[4..14].iter().all(|x| x.1 == "place"), "{log:?}");
        assert_eq!(places, [0, 2, 3, 4, 4, 3, 2, 0, 4, 1]);
        assert_eq!(log[14..17], [(2, "projection"), (1, "competency"), (1, "projection")]);
        // seat 0 has two things, in an order it chooses
        let own: BTreeSet<_> = log[17..19].iter().copied().collect();
        assert_eq!(own, [(0, "bridge"), (0, "spades")].into(), "{log:?}");
        assert_eq!(log[19..21], [(3, "competency"), (3, "spades")]);
        assert_eq!((st.round, st.p[0].bridges), (1, 1));
        assert_eq!(st.p[1].chrono.count_ones() + st.p[2].chrono.count_ones(), 2);
    }
}

/// 2.3: 3! x 2 x 2 ways, and the first Workshop comes after them.
#[test]
fn futurists_choose_among_24_layouts() {
    let seats = seats((DESERT, FUTURISTS, 3, RB_COINS), 3);
    let st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
    assert_eq!(st.to_move(), 0);
    let ends = outcomes(&st, |s| s.to_move() != 0 || ask(s.top()) == "place");
    let all: BTreeSet<_> = ends.iter().map(|s| (s.p[0].future, s.p[0].profit)).collect();
    assert_eq!((ends.len(), all.len()), (24, 24));
    for (future, profit) in all {
        let mut tiles = future;
        tiles.sort();
        assert_eq!(tiles, [0, 1, 2]);
        assert!(profit.iter().all(|&side| side < 2));
    }
    assert!(ends.iter().all(|s| s.occupied() == 0));
}

/// 2.3: next to a start Workshop, or across one river hex with the Lake
/// display. Bonus tile a does not help yet, and others' buildings are in the way.
#[test]
fn reach_of_the_first_projection() {
    let places = |home: u8, own: [&str; 2], other: [&str; 2]| {
        let mut seats = seats((home, FUTURISTS, 3, RB_RIVER), 2);
        seats[1].0 = DESERT;
        let mut st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
        while ask(st.top()) != "projection" {
            let name = match (asked(&st).1, st.to_move()) {
                ("place", 0) => format!("workshop {}", own[st.p[0].start_ws as usize]),
                ("place", _) => format!("workshop {}", other[st.p[1].start_ws as usize]),
                _ => options(&st).into_iter().next().unwrap(),
            };
            act(&mut st, &name);
        }
        assert_eq!(st.to_move(), 0);
        st
    };
    let mut st = places(LAKE, ["G0", "B4"], ["H1", "B6"]);
    // G0: F0 beside it, G2, I0, I1 over one river hex; H1 is built on
    assert_eq!(hexes(&st, "put"), set("F0 G2 I0 I1 B3 B5 A4 A5 C4 C5"));
    assert!(can(&st, "skip"), "X3");
    act(&mut st, "put G2");
    assert_eq!((st.p[0].chrono, st.p[0].scholars, st.p[0].scholars_left()), (mask("G2"), 0, 6));
    assert_eq!(st.projections_left(), 8);
    // the terrain stays, and nobody may place a setup spade there
    assert_eq!(st.terrain_at(at("G2")), PLAINS);
    assert_eq!(asked(&st), (1, "spades", 1));
    assert!(!touches(&st, "G2") && touches(&st, "G3") == false);
    let st = places(SWAMP, ["F0", "C2"], ["D0", "B6"]);
    assert_eq!(hexes(&st, "put"), set("E0 E1 G0 C1 D1 D2"));
}

/// 1.4 step 6 and 11.3: the projection of the Monks comes after that of the
/// Futurists and needs reach from the University.
#[test]
fn monks_take_their_competency_after_the_futurists() {
    let seats = [(PLAINS, MONKS, 1, RB_COINS), (SWAMP, FUTURISTS, 2, RB_POWER)];
    let mut st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
    while ask(st.top()) != "place" {
        let first = options(&st).into_iter().next().unwrap();
        act(&mut st, &first);
    }
    play(&mut st, &["workshop G3", "workshop F0", "university G2"]);
    assert_eq!(asked(&st), (1, "projection", 0));
    assert_eq!(st.p[0].comps, 0);
    act(&mut st, "put H2");
    assert_eq!(asked(&st), (0, "competency", 0));
    act(&mut st, "competency C15");
    // 1 tool; 6 power and 1 more for engineering 3 (3 levels)
    assert_eq!((st.p[0].tools, st.p[0].sci), (4, [0, 1, 3, 0]));
    assert_eq!(st.p[0].bowl, [0, 10, 2]);
    // G2 touches G3 (taken), H1, H2 (projection); no reach over the river
    assert_eq!(asked(&st), (0, "projection", 0));
    assert_eq!(hexes(&st, "put"), set("H1"));
}

/// 1.4: a competency taken in the setup works at once.
#[test]
fn setup_competencies_work_at_once() {
    let start = |home: u8, own: [&str; 2]| {
        let seats = seats((home, INVENTORS, 1, RB_COINS), 2);
        let mut st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
        settled(&mut st, own);
        assert_eq!(asked(&st), (0, "competency", 0));
        st
    };
    let first = start(DESERT, ["A11", "D0"]);
    // all five new kinds can be taken
    for c in [CP_LOCK, CP_FOUND, CP_CHRONO, CP_REACH, CP_GUILDS] {
        assert!(can(&first, &format!("competency C{}", c + 1)));
    }
    let mut st = first.clone();
    act(&mut st, "competency C13");
    assert_eq!((st.p[0].locks, st.locks_left()), (1, 8));
    assert_eq!(asked(&st), (0, "gain book", 1));
    let mut st = first.clone();
    act(&mut st, "competency C15");
    assert_eq!((st.p[0].tools, st.p[0].bowl), (4, [0, 10, 2]));
    // C16 counts for the spade of the display: B12 and C12 lie behind B11
    let spade = |tile: &str| {
        let mut st = first.clone();
        act(&mut st, tile);
        assert_eq!(asked(&st), (0, "spades", 1));
        st
    };
    let st = spade("competency C16");
    assert_eq!(st.p[0].tools, 4);
    assert!(can(&st, "terraform C12") && can(&st, "partial B12"), "{:?}", options(&st));
    assert!(!touches(&spade("competency C14"), "C12"));
}

/// Q21: a Desert Inventor can finish a hex with the spade and put the Tower of
/// C11 on it. 1.4: who has several things in the last step chooses their order,
/// so the same is true of the projection of C15.
#[test]
fn desert_inventors_order_the_spade_and_what_the_tile_places() {
    for (tile, question) in [("competency C11", ("order", 1)), ("competency C15", ("tile order", 7))] {
        let seats = seats((DESERT, INVENTORS, 1, RB_COINS), 2);
        let mut st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
        settled(&mut st, ["A11", "D0"]);
        assert_eq!(asked(&st), (0, "competency", 0));
        let mut now = st.clone();
        act(&mut now, tile);
        assert_eq!(asked(&now), (0, question.0, question.1));
        let ends = outcomes(&st, |s| s.phase != PH_SETUP || s.to_move() != 0);
        let c = PLACES.iter().position(|c| tile == format!("competency C{}", c + 1)).unwrap();
        let ends: Vec<_> = ends.into_iter().filter(|s| s.p[0].has_comp(PLACES[c])).collect();
        // E0 is Plains, one spade from Desert, and touches D0
        let both = |s: &State| {
            s.terrain_at(at("E0")) == DESERT && (s.p[0].chrono | s.kinds[TOWER] & s.p[0].occ) >> at("E0") & 1 == 1
        };
        assert!(ends.iter().any(both), "{tile}: {} ends", ends.len());
        // the spade itself is there with either tile
        assert!(ends.iter().any(|s| s.terrain_at(at("E0")) == DESERT), "{tile}");
    }
}

/// 2.7 and case 8: the free bridge, by the rules of P1, and its income.
#[test]
fn river_guards_start_with_a_bridge() {
    let start = |home: u8, own: [&str; 2]| {
        let seats = seats((home, RIVER_GUARDS, 1, RB_COINS), 3);
        let mut st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
        settled(&mut st, own);
        st
    };
    let income = |st: &mut State| {
        while st.phase != PH_ACTION {
            let name = options(st).into_iter().last().unwrap();
            act(st, &name);
        }
        st.p[0].tools
    };
    // printed places with one end at H4 or C9; a bridge may lead to an empty hex
    let mut st = start(WASTELAND, ["C9", "D2"]);
    assert_eq!(asked(&st), (0, "bridge", 0), "after all start buildings");
    assert_eq!(hexes(&st, "bridge"), set("C9-D10 C9-E9 C9-D7 C4-D2"));
    let mut wise = vec![];
    assert_eq!(st.sensible(&mut wise), 5);
    assert!(wise.len() == 4 && !wise.contains(&(A_SKIP as u16)), "a search never does without");
    let mut without = st.clone();
    act(&mut st, "bridge C9-D7");
    assert_eq!(st.p[0].bridges, 1);
    // 2 Workshops bring 3 tools, the bridge 1; Wasteland starts with 4
    assert_eq!(income(&mut st), 4 + 3 + 1);
    // two of the own three are left
    assert_eq!(st.bridge_spots(0, false).map(|m| m.count_ones()).iter().sum::<u32>(), 3);
    act(&mut without, "skip");
    assert_eq!(income(&mut without), 4 + 3, "X17: declined");
    // no printed place at A5 or I10: nothing to ask, the bridge is lost
    let mut st = start(WASTELAND, ["A5", "I10"]);
    assert_ne!((st.phase, ask(st.top())), (PH_SETUP, "bridge"));
    assert_eq!((st.p[0].bridges, income(&mut st)), (0, 7));
}

/// 2.7.2: spade and bridge of a Desert player. Whatever comes first, the spade
/// can go to a hex behind the bridge, or to one beside a Workshop.
#[test]
fn desert_river_guards_combine_spade_and_bridge() {
    let seats = seats((DESERT, RIVER_GUARDS, 1, RB_COINS), 2);
    let mut st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
    settled(&mut st, ["D4", "H6"]);
    let ends = outcomes(&st, |s| s.phase != PH_SETUP || s.to_move() != 0);
    let end = |changed: &str, bridge: bool| {
        ends.iter().any(|s| {
            let x = at(changed);
            s.terrain_at(x) != s.m().terrain[x] && (s.p[0].bridges == 1) == bridge
        })
    };
    // D4-F4 is a printed place, F4 is out of reach without it
    assert!(end("F4", true) && !end("F4", false));
    assert!(end("D5", true) && end("D5", false));
}

/// Seat 0 is to move again; the others pass.
fn again(st: &mut State) {
    pass_until(st, |s| s.to_move() == 0 && s.top().kind == T_MAIN);
}

// --------------------------------------------------------- 2.2 Aristocrats ----
/// Case 4: 1 tool for every number of players, 2 free spades for two players,
/// else 3. The tool comes first, then the tile of the University.
#[test]
fn aristocrats_build_a_university() {
    for n in 2..=5 {
        let mut st = table((DESERT, ARISTOCRATS, 1, RB_COINS), n);
        build(&mut st, 0, SCHOOL, "D4");
        act(&mut st, "university D4");
        assert_eq!((st.p[0].tools, st.p[0].coins), (10 - 5 + 1, 20 - 8));
        assert_eq!(asked(&st), (0, "competency", 0));
        act(&mut st, "competency C9");
        let free = if n == 2 { 2 } else { 3 };
        assert_eq!(asked(&st), (0, "spades", free), "{n} players");
        assert!(can(&st, "skip"));
        // C4 is 2 spades from Desert, D5 is 1
        act(&mut st, "build C4");
        if n > 2 {
            assert_eq!(asked(&st), (0, "spades", 1));
            assert!(!can(&st, "build D5"), "one Workshop only");
            act(&mut st, "terraform D5");
        }
        assert_eq!(asked(&st), (1, "main", 0));
        assert_eq!((st.p[0].tools, st.p[0].coins, st.p[0].cnt[WORKSHOP]), (5, 10, 1));
        assert_eq!(st.terrain_at(at("D5")) == DESERT, n > 2);
    }
}

/// 2.2.3: missing spades for tools, and the new tool pays in it.
#[test]
fn aristocrats_buy_a_missing_spade_with_the_new_tool() {
    let mut st = table((PLAINS, ARISTOCRATS, 1, RB_COINS), 2);
    build(&mut st, 0, SCHOOL, "D4");
    // 5 tools and 8 coins for the University; C4 is 3 spades from Plains: one
    // is bought for 3 tools, and the Workshop costs 1 tool and 2 coins
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (5 + 3 + 1 - 1, 8 + 2, [12, 0, 0]);
    play(&mut st, &["university D4", "competency C9", "build C4"]);
    assert_eq!((st.p[0].tools, st.p[0].coins), (0, 0));
    assert_eq!(st.kind_at(at("C4")), Some(WORKSHOP));
}

/// 11.2: city, competency, spades. C16 already helps them.
#[test]
fn aristocrats_get_the_city_then_the_tile_then_the_spades() {
    let start = || {
        let mut st = table((DESERT, ARISTOCRATS, 1, RB_COINS), 3);
        build(&mut st, 0, SCHOOL, "D11");
        build(&mut st, 0, GUILD, "E11 E12");
        act(&mut st, "university D11");
        assert_eq!((asked(&st), st.p[0].tools), ((0, "city", 0), 6));
        act(&mut st, "city CT4");
        assert_eq!(asked(&st), (0, "competency", 0));
        st
    };
    // B10 is 3 spades from Desert, over the river hex C11
    let mut st = start();
    act(&mut st, "competency C16");
    assert_eq!((asked(&st), st.p[0].tools), ((0, "spades", 3), 7));
    assert!(can(&st, "build B10"));
    let mut st = start();
    act(&mut st, "competency C9");
    assert_eq!(asked(&st), (0, "spades", 3));
    assert!(!touches(&st, "B10"));
}

/// 2.2.4 and X7: the new projection is a start point at once, but its own hex
/// has to wait for the next turn. Then its land may also be changed without a
/// building, partly or fully, as on Board Game Arena.
#[test]
fn aristocrats_reach_out_from_the_new_projection() {
    let mut st = table((DESERT, ARISTOCRATS, 1, RB_COINS), 3);
    build(&mut st, 0, SCHOOL, "D4");
    st.set_terrain(at("C5"), SWAMP); // 2 spades from Desert
    play(&mut st, &["university D4", "competency C15"]);
    assert_eq!(asked(&st), (0, "projection", 0));
    assert_eq!(hexes(&st, "put"), set("C4 C5 D5"));
    let mut without = st.clone();
    act(&mut st, "put C5");
    assert_eq!(asked(&st), (0, "spades", 3));
    assert!(!touches(&st, "C5"));
    act(&mut without, "skip");
    assert!(can(&without, "build C5"));
    for h in ["C6", "B4", "B5"] {
        assert!(can(&st, &format!("build {h}")) && !touches(&without, h), "{h}");
    }
    act(&mut st, "skip");
    again(&mut st);
    assert!(can(&st, "build C5"));
    assert!(can(&st, "terraform C5") && can(&st, "partial C5"));
    for (way, land) in [("terraform C5", DESERT), ("partial C5", PLAINS)] {
        let mut st = st.clone();
        act(&mut st, way);
        // the projection and its scholar stay there
        assert_eq!((st.terrain_at(at("C5")), st.p[0].chrono, st.p[0].scholars), (land, mask("C5"), 0), "{way}");
    }
}

/// X14: the neutral University and Palace count, other neutral buildings do not.
#[test]
fn aristocrats_are_paid_for_neutral_buildings() {
    for (i, name, pays) in [
        (IN_UNIVERSITY, "innovation I16", true),
        (IN_PALACE, "innovation I17", true),
        (IN_SCHOOL, "innovation I15", false),
        (IN_MONUMENT, "innovation I18", false),
    ] {
        let mut st = table((DESERT, ARISTOCRATS, 1, RB_COINS), 4);
        build(&mut st, 0, WORKSHOP, "D4");
        st.set_terrain(at("D5"), DESERT);
        offer_innov(&mut st, i);
        act(&mut st, name);
        assert_eq!((asked(&st).1, st.p[0].tools), ("neutral", 10));
        let mut declined = st.clone();
        act(&mut st, "put D5");
        assert_eq!(st.p[0].tools, 10 + pays as i16, "{name}");
        if pays {
            assert_eq!(asked(&st), (0, "spades", 3), "{name}");
        } else {
            assert_ne!(asked(&st).1, "spades", "{name}");
        }
        act(&mut declined, "skip");
        assert_eq!(declined.p[0].tools, 10);
        assert_ne!(asked(&declined).1, "spades", "{name}");
    }
}

/// 2.2.4: the Palace tile first, in the draft modes and in the Standard mode.
#[test]
fn aristocrats_palace_tile_comes_before_the_spades() {
    let flight = |st: &State| {
        assert_eq!((asked(st), st.p[0].tools), ((0, "spades", 3), 10 - 4 + 1));
        assert!(can(st, "flight"), "Palace 9 is there already");
    };
    let mut st = table((DESERT, ARISTOCRATS, 9, RB_COINS), 3);
    build(&mut st, 0, GUILD, "D4");
    st.p[0].scholars = 1;
    act(&mut st, "palace D4");
    flight(&st);
    let mut st = table_in(DRAFT_STANDARD, (DESERT, ARISTOCRATS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "D4");
    st.p[0].scholars = 1;
    act(&mut st, "palace D4");
    assert_eq!((asked(&st), st.p[0].tools), ((0, "palace", 0), 7));
    act(&mut st, "palace tile 9");
    flight(&st);
    let mut st = table((DESERT, ARISTOCRATS, 5, RB_COINS), 3);
    build(&mut st, 0, GUILD, "D4");
    act(&mut st, "palace D4");
    assert_eq!(asked(&st), (0, "competency", 0));
    act(&mut st, "competency C5");
    // the spades of the tile, then their own
    assert_eq!(asked(&st), (0, "spades", 2));
    act(&mut st, "build C5");
    act(&mut st, "skip");
    assert_eq!(asked(&st), (0, "spades", 3));
    // C5 was built on in between and is a start point now
    assert!(can(&st, "build C6"));
}

// ----------------------------------------------------------- 2.3 Futurists ----
/// The first turn of the round after `from`, if everybody passes at once.
fn next_round(st: &State, from: u8) -> State {
    let mut st = st.clone();
    st.round = from;
    pass_until(&mut st, |s| s.round == from + 1 && s.phase == PH_ACTION);
    st
}

/// 2.3: the tile of rounds 2, 4 and 6 pays in Phase I, once.
#[test]
fn futurists_income_tiles() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4 C4");
    for round in 2..=6u8 {
        let plain = next_round(&st, round - 1);
        for tile in 0..3 {
            // the tiles of earlier rounds are gone
            let mut st = st.clone();
            for k in (round - 1) / 2..3 {
                st.p[0].future[k as usize] = (tile + k) % 3;
            }
            let now = if round % 2 == 0 { st.p[0].future[round as usize / 2 - 1] } else { NONE };
            let later = next_round(&st, round - 1);
            let (p, q) = (&plain.p[0], &later.p[0]);
            let got = (q.tools - p.tools, q.books_total() - p.books_total(), q.locks - p.locks);
            let want = match now {
                0 => (2, 0, 0),
                1 => (0, 2, 0),
                2 => (0, 0, 1),
                _ => (0, 0, 0),
            };
            assert_eq!(got, want, "round {round}, tile {now}");
            assert_eq!((q.coins, q.vp, q.scholars), (p.coins, p.vp, p.scholars));
            if now != NONE {
                assert_eq!(q.future[round as usize / 2 - 1], NONE);
            }
            let left = 3 - round as usize / 2;
            assert_eq!(q.future.iter().filter(|&&t| t != NONE).count(), left);
        }
    }
}

/// The Lock Breaker of the income tile works from the first turn on, and is
/// lost if none is left.
#[test]
fn futurists_lock_breaker_tile() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4 C4");
    st.p[0].future = [NONE, 2, 0];
    let mut later = next_round(&st, 3);
    (later.used_power, later.p[0].bowl) = (1 << PA_TOOLS, [0, 0, 12]);
    assert_eq!(asked(&later), (0, "main", 0));
    assert!(can(&later, "power P3"));
    act(&mut later, "power P3");
    assert_eq!((later.p[0].locks, later.locks_left()), (0, 9));
    st.p[1].locks = 9;
    let later = next_round(&st, 3);
    assert_eq!((later.p[0].locks, later.p[0].future), (0, [NONE, NONE, 0]));
}

/// Case 5: 28 to 41 VP in one gain, with every pair of sides.
#[test]
fn futurists_pass_30_and_40_at_once() {
    let go = |profit: [u8; 2]| {
        let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
        build(&mut st, 0, WORKSHOP, "D4");
        (st.p[0].vp, st.p[0].sci, st.p[0].profit) = (28, [7, 6, 0, 0], profit);
        offer_innov(&mut st, IN_LIBRARY);
        act(&mut st, "innovation I9");
        assert_eq!((st.p[0].vp, st.p[0].profit), (41, [NONE; 2]));
        st
    };
    let plain = go([NONE; 2]);
    let goods = |st: &State| (st.p[0].coins - plain.p[0].coins, st.p[0].tools - plain.p[0].tools);
    for profit in [[0, 0], [0, 1], [1, 0], [1, 1]] {
        let mut st = go(profit);
        let mut chrono = 0;
        let mut levels = 0;
        while st.to_move() == 0 {
            match asked(&st) {
                (0, "projection", _) => {
                    assert_eq!(hexes(&st, "put"), set("C4 C5 D5"));
                    act(&mut st, "put C5");
                    chrono += 1;
                }
                // X2, as on Board Game Arena: each in any discipline
                (0, "levels", k) => {
                    assert_eq!(k, 4 - levels);
                    act(&mut st, ["level engineering", "level medicine"][k as usize % 2]);
                    levels += 1;
                }
                t => panic!("{t:?}"),
            }
        }
        assert_eq!(goods(&st), (if profit[0] == 0 { 4 } else { 0 }, if profit[1] == 0 { 3 } else { 0 }));
        assert_eq!((chrono, levels), (profit[0], 4 * profit[1]), "{profit:?}");
        assert_eq!(st.p[0].sci, [7, 6, 2 * profit[1], 2 * profit[1]]);
    }
}

/// 2.3 and 11.2: "30 first", so the projection is asked for before the levels.
#[test]
fn futurists_settle_30_before_40() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    (st.p[0].vp, st.p[0].sci, st.p[0].profit) = (28, [7, 6, 0, 0], [1, 1]);
    offer_innov(&mut st, IN_LIBRARY);
    act(&mut st, "innovation I9");
    assert_eq!(asked(&st), (0, "projection", 0));
}

/// 2.3: a tile pays once, also if the player falls behind it and comes again.
#[test]
fn futurists_profit_tiles_pay_only_once() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_SEND), 2);
    build(&mut st, 0, GUILD, "D4 C5");
    let home = st.p[1].home;
    build(&mut st, 1, WORKSHOP, "C6");
    st.set_terrain(at("D5"), home);
    (st.p[0].vp, st.p[0].scholars, st.p[0].profit) = (28, 2, [0, 0]);
    act(&mut st, "scholar law 3");
    assert_eq!((st.p[0].vp, st.p[0].coins, st.p[0].profit), (30, 24, [NONE, 0]), "reaching is enough");
    act(&mut st, "build D5");
    assert_eq!(asked(&st), (0, "power", 4));
    act(&mut st, "yes");
    assert_eq!(st.p[0].vp, 27);
    st.p[0].vp += 2;
    act(&mut st, "scholar law 2");
    assert_eq!((st.p[0].vp, st.p[0].coins), (31, 24));
}

/// 2.3, 9.4.1: points of Phase I count, and that projection may be built on in
/// the first turn of the round, or its land changed alone.
#[test]
fn futurists_reach_30_in_the_income_phase() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4 D11");
    st.p[0].comps = 1 << CP_VP_COINS;
    // tile a does not help in Phase I, although the player has it by then
    lay_open(&mut st, RB_RIVER);
    (st.p[0].vp, st.p[0].profit) = (27, [1, 0]);
    act(&mut st, "pass a");
    pass_until(&mut st, |s| ask(s.top()) == "projection");
    assert_eq!((st.phase, st.to_move(), st.p[0].vp), (PH_INCOME, 0, 30));
    assert_eq!(hexes(&st, "put"), set("C4 C5 D5 C12 D10 D12 E11 E12"));
    act(&mut st, "put D5");
    pass_until(&mut st, |s| s.phase == PH_ACTION);
    assert_eq!(asked(&st), (0, "main", 0));
    assert!(can(&st, "build D5") && can(&st, "terraform D5"));
}

/// X16: the points of the final scoring do not reach the tiles.
#[test]
fn futurists_profit_tiles_and_the_end_of_the_game() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4 C4 C5 D5");
    (st.round, st.p[0].vp) = (6, 29);
    let end = |profit: [u8; 2]| {
        let mut st = st.clone();
        st.p[0].profit = profit;
        pass_until(&mut st, |s| s.over());
        st.p[0].vp
    };
    assert!(end([0, 0]) > 40);
    assert_eq!(end([0, 0]), end([NONE; 2]));
    // but points for the last pass do: a projection then costs 5 VP
    st.p[0].profit = [1, 0];
    give_innov(&mut st, 0, IN_TRADE);
    build(&mut st, 0, GUILD, "D11");
    act(&mut st, "pass");
    assert_eq!((asked(&st), st.p[0].vp), ((0, "projection", 0), 31));
    let mut declined = st.clone();
    act(&mut st, "put D10");
    act(&mut declined, "skip");
    for st in [&mut st, &mut declined] {
        pass_until(st, |s| s.over());
    }
    assert_eq!(declined.p[0].vp - st.p[0].vp, 5);
}

/// 2.3: "Goods from a profit tile can pay later parts of the same action.
/// Example: the 5 VP of a flight reach 30, and the 4 coins pay the Workshop of
/// that T&B."
#[test]
fn profit_coins_pay_for_the_workshop_after_a_flight() {
    let mut st = table((DESERT, FUTURISTS, 9, RB_COINS), 3);
    palace(&mut st, 0, 9, "D4");
    st.set_terrain(at("C6"), DESERT);
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl, st.p[0].scholars) = (1, 0, [12, 0, 0], 1);
    (st.p[0].vp, st.p[0].profit) = (26, [0, 0]);
    assert!(can(&st, "flight"), "31 VP, so 4 coins, and the Workshop costs 2");
    act(&mut st, "flight");
    assert!(can(&st, "build C6"));
}

/// The same with the 2 VP per spade of round tile RS8.
#[test]
fn profit_coins_pay_for_the_workshop_after_a_spade() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    st.round_tiles[1] = SPADE;
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (4, 0, [12, 0, 0]);
    (st.p[0].vp, st.p[0].profit) = (28, [0, 0]);
    assert!(can(&st, "terraform D5"));
    assert!(can(&st, "build D5"), "the spade brings 2 VP, 30 VP bring 4 coins, the Workshop costs 2");
}

/// What comes in the middle of an action cannot be exchanged before it is over: the 3 tools for
/// 40 points pay the tool of the Workshop, not its coins. Those must come from what was there at
/// the start and is not needed for the spade.
#[test]
fn profit_tools_are_no_coins_for_the_workshop() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    st.round_tiles[1] = SPADE;
    (st.p[0].tf, st.p[0].bowl) = (2, [12, 0, 0]);
    (st.p[0].vp, st.p[0].profit) = (38, [NONE, 0]);
    for (tools, coins, fits) in [(1, 0, false), (2, 0, false), (2, 1, true), (3, 0, true), (1, 2, true)] {
        (st.p[0].tools, st.p[0].coins) = (tools, coins);
        assert!(can(&st, "terraform D5"));
        assert_eq!(can(&st, "build D5"), fits, "{tools} tools and {coins} coins");
        if fits {
            let mut st = st.clone();
            act(&mut st, "build D5");
            assert_eq!((st.p[0].vp, st.p[0].coins), (40, 0));
            assert_eq!(st.p[0].tools, 2 + tools - 1 - (2 - coins), "one spade, 3 tools, one of them for the Workshop");
        }
    }
}

/// The spade is paid before its points bring anything.
#[test]
fn profit_tools_come_after_the_spade() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    st.round_tiles[1] = SPADE;
    (st.p[0].tf, st.p[0].tools, st.p[0].bowl) = (1, 0, [0, 0, 6]);
    (st.p[0].vp, st.p[0].profit) = (38, [NONE, 0]);
    act(&mut st, "terraform D5");
    assert_eq!((st.p[0].vp, st.p[0].tools, st.p[0].bowl), (40, 3, [6, 0, 0]));
}

/// Futurists on 28 points in the round of RS8 (2 VP per spade), with a
/// projection for 30 points: the first spade of any action brings it.
fn two_points_from_a_projection() -> State {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    st.round_tiles[1] = SPADE;
    (st.p[0].bowl, st.p[0].vp, st.p[0].profit) = ([0, 0, 12], 28, [1, 0]);
    st
}

/// 2.3: a projection that comes in the middle of a T&B adds no reach to it.
#[test]
fn profit_projection_does_not_widen_the_running_action() {
    let mut st = two_points_from_a_projection();
    play(&mut st, &["power P6", "terraform D5"]);
    assert_eq!(st.p[0].vp, 30);
    let ends = outcomes(&st, over_for_seat_0);
    assert!(ends.iter().any(|s| s.p[0].chrono == mask("C5")));
    assert!(ends.iter().any(|s| s.terrain_at(at("C4")) != MOUNTAIN), "the second spade");
    for h in ["B4", "B5", "C6"] {
        let changed = ends.iter().filter(|s| s.terrain_at(at(h)) != st.terrain_at(at(h))).count();
        assert_eq!(changed, 0, "{h} is beside the new projection on C5 only");
    }
}

/// 2.3: "a hex whose Workshop is already chosen counts as built". Else the
/// Workshop turns the projection of this very turn into a scholar.
#[test]
fn profit_projection_cannot_go_on_the_chosen_workshop() {
    let mut st = two_points_from_a_projection();
    play(&mut st, &["power P6", "build D5"]);
    assert_eq!(st.p[0].vp, 30);
    let ends = outcomes(&st, over_for_seat_0);
    let free = ends.iter().filter(|s| s.p[0].scholars > 0).count();
    assert_eq!(free, 0, "{free} of {} ends give a scholar for nothing", ends.len());
    // built, so it is a start point for the projection
    assert!(ends.iter().any(|s| s.p[0].chrono == mask("C6")), "C6 is beside the Workshop");
}

/// 11.2: "after each gain check 30, then 40, and finish that reward before the
/// next step of the list", so the projection comes before the city tile, also
/// if a free spade is left over.
#[test]
fn profit_projection_comes_before_the_city_of_the_same_action() {
    for spades in ["power P5", "power P6"] {
        let mut st = two_points_from_a_projection();
        build(&mut st, 0, GUILD, "D12 E11 E12");
        st.set_terrain(at("D11"), PLAINS); // 1 spade from Desert
        play(&mut st, &[spades, "build D11"]);
        let mut asks = Vec::new();
        while asked(&st).1 != "city" {
            asks.push(asked(&st).1);
            let put = options(&st).into_iter().find(|o| o.starts_with("put") && !o.ends_with("D11"));
            act(&mut st, &put.unwrap_or("skip".into()));
        }
        assert!(asks.contains(&"projection"), "{spades}: {asks:?} before the city");
    }
}

/// 9.4.3: the hex of an own projection is never terraformed alone, nor built on
/// in the same turn (X7). Here it lands on the hex that is being terraformed.
#[test]
fn profit_projection_ends_the_spades_on_its_hex() {
    let mut st = two_points_from_a_projection();
    st.set_terrain(at("C5"), LAKE); // 3 spades from Desert
    act(&mut st, "partial C5");
    assert_eq!(st.p[0].vp, 30);
    // the question for the second spade is still there
    let ends = outcomes(&st, over_for_seat_0);
    assert!(ends.iter().any(|s| s.terrain_at(at("C5")) == PLAINS));
    // to end with a spade under the projection takes one after it was placed
    let mut after = st.clone();
    if ask(after.top()) == "projection" {
        act(&mut after, "put C5");
        assert!(!can(&after, "partial C5"), "one more spade under the projection");
    }
}

/// 11.2 and X24: the bonus tile changes hands after the pass effects, so tile a
/// still helps a projection from a profit tile that is reached by passing.
#[test]
fn passing_with_tile_a_keeps_its_reach_for_the_projection() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_RIVER), 3);
    build(&mut st, 0, GUILD, "D4");
    give_innov(&mut st, 0, IN_TRADE);
    (st.p[0].vp, st.p[0].profit) = (28, [1, 0]);
    let pass = options(&st).into_iter().find(|o| o.starts_with("pass")).unwrap();
    act(&mut st, &pass);
    assert_eq!((asked(&st), st.p[0].vp), ((0, "projection", 0), 30));
    assert_eq!(hexes(&st, "put"), set("C4 C5 D5 D2 E3 F4 F5"));
}

/// Q28: tile a gives +1 only until the player has passed. The one that is taken
/// by passing does not help yet.
#[test]
fn passing_for_tile_a_gives_no_reach_yet() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "D4");
    give_innov(&mut st, 0, IN_TRADE);
    lay_open(&mut st, RB_RIVER);
    (st.p[0].vp, st.p[0].profit) = (28, [1, 0]);
    act(&mut st, "pass a");
    assert_eq!((asked(&st), st.p[0].vp), ((0, "projection", 0), 30));
    assert_eq!(hexes(&st, "put"), set("C4 C5 D5"));
}

/// 9.2.7: without a scholar or a projection in the supply that tile is lost.
#[test]
fn profit_projection_is_lost_without_a_scholar_or_a_tile() {
    let start = || {
        let mut st = table((DESERT, FUTURISTS, 1, RB_SEND), 3);
        build(&mut st, 0, WORKSHOP, "D4");
        (st.p[0].vp, st.p[0].scholars, st.p[0].profit) = (28, 1, [1, 0]);
        st
    };
    let mut st = start();
    act(&mut st, "scholar law 3");
    assert_eq!(asked(&st), (0, "projection", 0));
    let mut st = start();
    (st.p[0].scholars, st.p[0].deployed) = (2, 5);
    act(&mut st, "scholar law 3");
    assert_eq!((asked(&st), st.p[0].profit), ((1, "main", 0), [NONE, 0]));
    let mut st = start();
    st.p[1].chrono = mask("G0 G2 G3 G5 G6");
    st.p[2].chrono = mask("H1 H2 H4 H5");
    act(&mut st, "scholar law 3");
    assert_eq!((asked(&st), st.p[0].profit), ((1, "main", 0), [NONE, 0]));
}

// ----------------------------------------------------------- 2.4 Urbaneers ----
/// 2.4: 3 power and a free Guild anywhere on the map, which is a build with
/// points and an offer to the neighbours.
#[test]
fn urbaneers_found_a_city() {
    let mut st = table((DESERT, URBANEERS, 1, RB_GUILD), 3);
    st.round_tiles[1] = GUILD_ROUND;
    build(&mut st, 0, GUILD, "E11 E12");
    build(&mut st, 0, WORKSHOP, "D11 D12 C4");
    neutral(&mut st, 0, WORKSHOP, "D4");
    build(&mut st, 1, WORKSHOP, "B4");
    act(&mut st, "guild D11"); // 2 + 2 + 2 + 1
    assert_eq!((asked(&st), st.p[0].vp), ((0, "city", 0), 20 + 3 + 3));
    act(&mut st, "city CT1");
    assert_eq!((st.p[0].bowl, st.p[0].vp), ([2, 10, 0], 26 + 4));
    assert_eq!(asked(&st).1, "free guild");
    assert_eq!(options(&st), ["guild C4", "guild D12", "skip"].map(String::from).into());
    let mut declined = st.clone();
    act(&mut st, "guild C4");
    // 2 tools and 6 coins for the first Guild, nothing for this one
    assert_eq!((st.p[0].tools, st.p[0].coins, st.p[0].vp), (10 - 2 + 3, 20 - 6, 30 + 6));
    assert_eq!((st.p[0].cnt[WORKSHOP], st.p[0].cnt[GUILD]), (1, 4));
    // B4 is beside C4: 1 power for nothing
    assert_eq!((asked(&st), st.p[1].bowl), ((1, "main", 0), [4, 8, 0]));
    act(&mut declined, "skip");
    assert_eq!((declined.p[0].cnt[GUILD], declined.p[0].vp, declined.p[1].bowl), (3, 30, [5, 7, 0]));
}

/// 2.4.3: without a Guild on the display, or without a Workshop of their own
/// colour, there are only the 3 power.
#[test]
fn urbaneers_need_a_guild_and_a_workshop() {
    let mut st = table((DESERT, URBANEERS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "E11 E12 C4");
    build(&mut st, 0, WORKSHOP, "D11 D12");
    play(&mut st, &["guild D11", "city CT4"]);
    assert_eq!((asked(&st), st.p[0].bowl), ((1, "main", 0), [2, 10, 0]));
    let mut st = table((DESERT, URBANEERS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "E11 E12");
    build(&mut st, 0, WORKSHOP, "D11");
    neutral(&mut st, 0, WORKSHOP, "D12");
    play(&mut st, &["guild D11", "city CT4"]);
    assert_eq!((asked(&st), st.p[0].bowl), ((1, "main", 0), [2, 10, 0]));
}

/// 2.4.4: the free Guild can found the next city, which pays again.
#[test]
fn urbaneers_free_guild_founds_the_next_city() {
    let mut st = table((DESERT, URBANEERS, 1, RB_COINS), 3);
    build(&mut st, 0, SCHOOL, "D10 D11");
    build(&mut st, 0, WORKSHOP, "E11 E12 B4 B5");
    build(&mut st, 0, GUILD, "C4 C5");
    play(&mut st, &["guild E11", "city CT4"]);
    assert_eq!((asked(&st).1, st.p[0].bowl), ("free guild", [2, 10, 0]));
    let mut inside = st.clone();
    act(&mut inside, "guild E12"); // in the city, no second one
    assert_eq!((asked(&inside).0, inside.p[0].keys), (1, 1));
    act(&mut st, "guild B4"); // 2 + 2 + 2 + 1
    assert_eq!(asked(&st), (0, "city", 0));
    act(&mut st, "city CT6"); // 8 power
    assert_eq!((st.p[0].bowl, st.p[0].keys), ([0, 3, 9], 2), "5 + 7 tokens, 3 + 3 + 8 power");
    assert_eq!(asked(&st), (1, "main", 0), "all four Guilds stand");
}

/// Case 25: the tile of Palace 11 is a founding. Ponte Vecchio gives nothing.
#[test]
fn urbaneers_build_palace_11() {
    for draft in [DRAFT_DRAFTING, DRAFT_STANDARD] {
        let tile = if draft == DRAFT_STANDARD { 1 } else { 11 };
        let mut st = table_in(draft, (DESERT, URBANEERS, tile, RB_COINS), 3);
        build(&mut st, 0, GUILD, "D4");
        build(&mut st, 0, WORKSHOP, "C5");
        give_innov(&mut st, 0, IN_PONTE);
        bridge(&mut st, 0, "D4", "F4");
        act(&mut st, "palace D4");
        if draft == DRAFT_STANDARD {
            assert_eq!(asked(&st), (0, "palace", 0));
            st.palaces |= 1 << 11;
            act(&mut st, "palace tile 11");
        }
        assert_eq!(asked(&st), (0, "city", 0));
        act(&mut st, "city CT4");
        assert_eq!((st.p[0].vp, st.p[0].coins, st.p[0].keys), (26, 20 - 6 + 6, 1));
        assert_eq!((asked(&st).1, st.p[0].bowl), ("free guild", [2, 10, 0]));
        assert_eq!(options(&st), ["guild C5", "skip"].map(String::from).into());
        act(&mut st, "guild C5");
        assert_eq!((asked(&st), st.p[0].sci), ((1, "main", 0), [0; 4]));
        assert_eq!(st.city, 0, "no city on the map");
    }
}

/// Every other way to found one: a river hex with Palace 14 (before the
/// action), an Annex, a bridge.
#[test]
fn urbaneers_are_paid_for_every_founding() {
    let mut st = table((DESERT, URBANEERS, 14, RB_COINS), 3);
    palace(&mut st, 0, 14, "G0");
    build(&mut st, 0, GUILD, "F0");
    build(&mut st, 0, WORKSHOP, "G2 H1");
    play(&mut st, &["river city G1", "city CT4"]);
    assert_eq!((asked(&st).1, st.p[0].bowl), ("free guild", [2, 10, 0]));
    act(&mut st, "guild G2");
    assert_eq!(asked(&st), (0, "main", 0), "the action is still to come");
    assert!(can(&st, "guild H1"));

    let mut st = table((DESERT, URBANEERS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "E11 E12");
    build(&mut st, 0, WORKSHOP, "D11 D12");
    st.p[0].annex = 1;
    play(&mut st, &["annex D12", "city CT4"]);
    assert_eq!((asked(&st).1, st.p[0].bowl), ("free guild", [2, 10, 0]));

    let mut st = table((DESERT, URBANEERS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "C4 D4 F4");
    build(&mut st, 0, WORKSHOP, "C5");
    st.p[0].bowl = [5, 4, 3];
    play(&mut st, &["power P1", "bridge D4-F4", "city CT4"]);
    assert_eq!((asked(&st).1, st.p[0].bowl), ("free guild", [5, 7, 0]));
}

// ------------------------------------------------------ 2.5, 3.2 Libellas ----
/// A School gives the tile `c` of the display; then the own tile is asked for.
fn libella(c: &str, prepare: impl Fn(&mut State)) -> State {
    let mut st = table((DESERT, LIBELLAS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "D4");
    st.p[0].libella = 0b1111;
    prepare(&mut st);
    play(&mut st, &["school D4", c]);
    st
}

/// Cases 6 and 7, and the same for the other places of a column.
#[test]
fn libellas_gain_competencies() {
    // competency, discipline, levels, books
    for (c, d, levels, books) in [("C12", LAW, 1, 2), ("C11", LAW, 2, 1), ("C13", MEDICINE, 3, 0), ("C8", BANKING, 3, 0)] {
        for k in 0..6 {
            let had = [CP_CITY, CP_BOOK_POWER, CP_FOUND, CP_GUILDS, CP_ONCE];
            let mut st = table((DESERT, LIBELLAS, 1, RB_COINS), 3);
            build(&mut st, 0, GUILD, "D4");
            had[..k].iter().for_each(|&c| give_comp(&mut st, 0, c));
            st.p[0].libella = 0b1111 << k & 0b1111;
            play(&mut st, &["school D4", &format!("competency {c}")]);
            let own = (k < 4) as u8;
            let mut want = ([0; 4], [0; 4]);
            (want.0[d], want.1[d]) = (levels + own, books + own);
            assert_eq!((st.p[0].sci, st.p[0].books), want, "{c}, {k} before");
            if own == 1 {
                // compulsory, any that is left
                assert_eq!(asked(&st), (0, "libella tile", 0));
                assert_eq!(options(&st), (k + 1..5).map(|i| format!("libella L{i}")).collect());
            } else {
                assert_ne!(asked(&st).1, "libella tile", "{c}, {k} before");
            }
        }
    }
}

/// 3.2: what each own tile brings, also when the supplies are empty.
#[test]
fn libellas_own_tiles() {
    // School: 3 tools, 5 coins
    let st = libella("competency C12", |_| {});
    let goods = |st: &State| (st.p[0].tools, st.p[0].coins, st.p[0].scholars, st.p[0].locks, st.p[0].bowl);
    assert_eq!(goods(&st), (7, 15, 0, 0, [5, 7, 0]));
    let take = |st: &State, tile: &str| {
        let mut st = st.clone();
        act(&mut st, tile);
        assert_eq!(st.p[0].libella.count_ones(), 3);
        st
    };
    assert_eq!(goods(&take(&st, "libella L1")), (8, 15, 0, 1, [5, 7, 0]));
    assert_eq!(goods(&take(&st, "libella L2")), (8, 18, 0, 0, [5, 7, 0]));
    assert_eq!(goods(&take(&st, "libella L3")), (7, 15, 1, 0, [5, 7, 0]));
    let mut last = take(&st, "libella L4");
    assert_eq!(goods(&last), (7, 15, 0, 0, [1, 11, 0]));
    assert_eq!(asked(&last).1, "bridge");
    assert_eq!(options(&last), ["bridge D4-F4", "bridge D4-E3", "skip"].map(String::from).into());
    act(&mut last, "bridge D4-E3");
    assert_eq!((last.p[0].bridges, asked(&last).0), (1, 1));
    // no Lock Breaker, no scholar, no bridge left
    let st = libella("competency C12", |st| {
        st.p[1].locks = 9;
        (st.p[0].scholars, st.p[0].deployed) = (1, 6);
        for (a, b) in [("D5", "E7"), ("D5", "F5"), ("B3", "C2")] {
            bridge(st, 0, a, b);
        }
    });
    assert_eq!(goods(&take(&st, "libella L1")), (8, 15, 1, 0, [5, 7, 0]));
    assert_eq!(goods(&take(&st, "libella L3")), (7, 15, 1, 0, [5, 7, 0]));
    let last = take(&st, "libella L4");
    assert_eq!((goods(&last).4, asked(&last)), ([1, 11, 0], (1, "main", 0)));
}

/// 2.5.5: levels of the tile and the extra one are one move with one question.
/// Whether the key or the own tile is asked first does not matter.
#[test]
fn libellas_levels_are_one_move() {
    let start = libella("competency C5", |st| {
        (st.p[0].sci, st.p[0].keys, st.p[0].cities[CT_COINS], st.city_left[CT_COINS]) = ([0, 5, 0, 0], 1, 1, 2);
    });
    for (answer, law, keys) in [("yes", 9, 0), ("skip", 7, 1)] {
        let mut st = start.clone();
        let mut asks = Vec::new();
        while asked(&st).1 != "spades" {
            asks.push(asked(&st));
            let next = if asked(&st).1 == "key" { answer } else { "libella L3" };
            act(&mut st, next);
        }
        asks.sort();
        assert_eq!(asks, [(0, "key", LAW as u8), (0, "libella tile", 0)]);
        assert_eq!((asked(&st), st.p[0].sci[LAW], st.p[0].keys), ((0, "spades", 2), law, keys));
    }
}

/// 2.5.1: School, University, Palace 5 and innovation I15 all count.
#[test]
fn libellas_every_source_counts() {
    let start = |tile: u8, kind: usize| {
        let mut st = table((DESERT, LIBELLAS, tile, RB_COINS), 3);
        build(&mut st, 0, kind, "D4");
        st.p[0].libella = 0b1111;
        st
    };
    let mut ways = vec![(start(1, SCHOOL), "university D4"), (start(5, GUILD), "palace D4")];
    let mut st = start(1, WORKSHOP);
    offer_innov(&mut st, IN_SCHOOL);
    ways.push((st, "innovation I15"));
    for (mut st, way) in ways {
        act(&mut st, way);
        if asked(&st).1 == "neutral" {
            // the tile comes also if the School is not placed (Q13)
            act(&mut st, "skip");
        }
        act(&mut st, "competency C12");
        assert_eq!((asked(&st).1, st.p[0].sci, st.p[0].books[LAW]), ("libella tile", [0, 2, 0, 0], 3), "{way}");
    }
}

/// 11.2: with C5, C11 or C15 and LT4 "the player chooses whether the bridge or
/// the regular tile comes first, since each can make room for the other".
#[test]
fn libellas_choose_whether_the_bridge_or_the_tile_comes_first() {
    let mut wrong = Vec::new();
    for (tile, what) in [("C5", "Workshop"), ("C11", "Tower"), ("C15", "projection")] {
        let st = libella(&format!("competency {tile}"), |st| {
            st.p[0].libella = 0b1000;
            for h in ["D5", "F4"] {
                st.set_terrain(at(h), DESERT);
            }
        });
        let ends = outcomes(&st, over_for_seat_0);
        let there = |s: &State, h: &str| {
            let x = at(h);
            (s.p[0].occ | s.p[0].chrono) >> x & 1 == 1
        };
        let bridge = |s: &State, h: &str| {
            let k = s.n_bridge as usize;
            s.bridge[..k].iter().any(|b| b.0 as usize == at(h) || b.1 as usize == at(h))
        };
        // F4 is out of reach before the bridge D4-F4
        if !ends.iter().any(|s| there(s, "F4") && bridge(s, "F4")) {
            wrong.push(format!("{what}: not behind the new bridge"));
        }
        // no bridge can start at D5 before something stands there
        if !ends.iter().any(|s| there(s, "D5") && bridge(s, "D5")) {
            wrong.push(format!("{what}: no bridge from it"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// 11.2: "With C15 and LT3 and only 1 scholar in the supply he chooses which of
/// the two gets him." LT3 is compulsory if it is the last own tile.
#[test]
fn libellas_choose_who_gets_the_last_scholar() {
    let st = libella("competency C15", |st| {
        (st.p[0].scholars, st.p[0].deployed, st.p[0].libella) = (2, 4, 0b0100);
    });
    let ends = outcomes(&st, over_for_seat_0);
    assert!(ends.iter().any(|s| (s.p[0].scholars, s.p[0].chrono) == (3, 0)));
    assert!(ends.iter().any(|s| s.p[0].scholars == 2 && s.p[0].chrono != 0), "never on the projection");
}

// -------------------------------------------------------------- 2.6 Mechas ----
/// Plays the questions with the first answer that is not "skip".
fn answers(st: &mut State) -> Vec<(&'static str, u8)> {
    let mut log = Vec::new();
    while st.to_move() == 0 && st.top().kind != T_MAIN {
        log.push((asked(st).1, asked(st).2));
        let name = options(st).into_iter().find(|o| o != "skip").unwrap();
        act(st, &name);
    }
    log
}

/// 2.6.1, 2.6.4: each of the nine book actions brings 3 VP, and after its own
/// effect 1 level.
#[test]
fn mechas_are_paid_for_every_book_action() {
    for k in 0..XBOOKACT {
        let play = |faction: u8| {
            let mut st = table((DESERT, faction, 1, RB_COINS), 3);
            build(&mut st, 0, GUILD, "D4");
            build(&mut st, 0, WORKSHOP, "C5");
            st.book_actions = [k as u8, (k as u8 + 1) % 9, (k as u8 + 2) % 9];
            st.p[0].books = [0, BOOK_COST[k], 0, 0];
            let name = describe(&st, BOOKS.act(k));
            act(&mut st, &name);
            let log = answers(&mut st);
            assert_eq!(asked(&st), (1, "main", 0));
            (log, st)
        };
        let (mut log, plain) = play(OMAR);
        let (mechas, st) = play(MECHAS);
        log.push(("levels in one", 1));
        assert_eq!(mechas, log, "{}", BOOK_NAMES[k]);
        assert_eq!(st.p[0].vp, plain.p[0].vp + 3, "{}", BOOK_NAMES[k]);
        let levels = |s: &State| s.p[0].sci.iter().sum::<u8>();
        assert_eq!((levels(&st), st.p[0].books_total()), (levels(&plain) + 1, 0));
    }
}

/// Case 24.
#[test]
fn mechas_use_b7_with_an_empty_supply() {
    let start = |faction: u8| {
        let mut st = table((DESERT, faction, 1, RB_COINS), 3);
        build(&mut st, 0, WORKSHOP, "D4");
        st.book_actions = [BA_SCHOLAR as u8, 0, 1];
        (st.p[0].books, st.p[0].scholars, st.p[0].deployed) = ([1, 0, 0, 0], 2, 5);
        st
    };
    let mut st = start(MECHAS);
    act(&mut st, "book B7");
    assert_eq!(asked(&st), (0, "levels in one", 1));
    assert_eq!((st.p[0].books_total(), st.p[0].scholars, st.p[0].vp), (0, 2, 23));
    act(&mut st, "level medicine");
    assert_eq!((asked(&st), st.p[0].sci), ((1, "main", 0), [0, 0, 0, 1]));
    assert!(!can(&start(OMAR), "book B7"));
}

/// 2.6.2, 2.6.3: again for a space opened by a Lock Breaker; not for power
/// actions or the books of an innovation.
#[test]
fn mechas_are_paid_per_use_of_a_book_action_only() {
    let mut st = table((DESERT, MECHAS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    st.book_actions = [BA_COINS as u8, BA_VP as u8, BA_SPADES as u8];
    let name = describe(&st, BOOKS.act(BA_COINS));
    (st.used_book, st.p[0].books) = (1 << BA_COINS, [4, 0, 0, 0]);
    assert!(!can(&st, &name));
    st.p[0].locks = 1;
    play(&mut st, &[&name, "pay banking", "pay banking"]);
    assert_eq!((asked(&st), st.p[0].locks, st.p[0].vp), ((0, "levels in one", 1), 0, 23));
    act(&mut st, "level law");
    again(&mut st);
    assert_eq!(st.p[0].books, [2, 0, 0, 0]);
    assert!(!can(&st, &name), "covered again");

    st.p[0].bowl = [0, 0, 12];
    act(&mut st, "power P3");
    assert_eq!((asked(&st).0 == 0 && asked(&st).1 != "main", st.p[0].vp), (false, 23));
    again(&mut st);
    offer_innov(&mut st, IN_SEWER);
    act(&mut st, "innovation I10");
    assert_eq!((asked(&st).0 == 0 && asked(&st).1 != "main", st.p[0].vp), (false, 25));
}

/// 11.2: a city founded by the effect comes before the level, so its key can
/// be used for it.
#[test]
fn mechas_use_the_key_of_the_same_action() {
    let mut st = table((DESERT, MECHAS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "E11 E12");
    build(&mut st, 0, WORKSHOP, "D11 D12");
    st.book_actions = [BA_GUILD as u8, 0, 1];
    (st.p[0].books, st.p[0].sci) = ([2, 0, 0, 0], [7, 0, 0, 0]);
    let name = describe(&st, BOOKS.act(BA_GUILD));
    play(&mut st, &[&name, "guild D11", "city CT4"]);
    assert_eq!(asked(&st), (0, "levels in one", 1));
    play(&mut st, &["level banking", "yes"]);
    assert_eq!((st.p[0].sci[BANKING], st.p[0].keys, st.p[0].vp), (8, 0, 20 + 6 + 3));
}

// -------------------------------------------------------- 2.7 River Guards ----
/// 2.7.4: 1 tool for each own bridge in Phase I of every round. The White
/// Bridge counts, bridges of others do not.
#[test]
fn river_guards_income_counts_their_bridges() {
    let mut st = table((DESERT, RIVER_GUARDS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4 E3");
    bridge(&mut st, 1, "C6", "D7");
    let places = [("D4", "F4"), ("D4", "E3"), ("E3", "G3"), ("E3", "F4")];
    let plain: Vec<i16> = (1..=5).map(|r| next_round(&st, r).p[0].tools).collect();
    for (k, (a, b)) in places.into_iter().enumerate() {
        if k == 3 {
            st.white = 0;
        }
        bridge(&mut st, 0, a, b);
        st.check().unwrap();
        for r in 1..=5u8 {
            assert_eq!(next_round(&st, r).p[0].tools, plain[r as usize - 1] + k as i16 + 1, "round {}", r + 1);
        }
    }
}

// ------------------------------------------- 11.3 base factions and lands ----
/// Science bonus of round tile `tile` for seat 0, whose turn it is not.
fn science(st: &mut State, tile: u8) {
    st.round_tiles[st.round as usize - 1] = tile;
    pass_until(st, |s| s.phase == PH_SCIENCE && s.top().kind == T_SPADES);
    assert_eq!(st.to_move(), 0);
}

/// Blessed: the own projection is a start point for spades of the science bonus
/// (RS4, RS10, X11). They may also change the land under it, partly or fully,
/// as on Board Game Arena.
#[test]
fn science_spades_and_the_own_projection() {
    for tile in [3, 9] {
        // 1 spade from Desert, and 3
        for (land, full, part, way, now) in [
            (PLAINS, "C4 C5 C6 D5", "B4 B5", "terraform C5", DESERT),
            (LAKE, "C4 C6 D5", "B4 B5 C5", "partial C5", PLAINS),
        ] {
            let mut st = table((DESERT, BLESSED, 1, RB_COINS), 3);
            build(&mut st, 0, WORKSHOP, "D4");
            st.set_terrain(at("C5"), land);
            projection(&mut st, 0, "C5");
            st.p[0].sci = [0, 0, 5, 5]; // 5 + 3 is twice 4
            science(&mut st, tile);
            assert_eq!(st.top().a, 2);
            assert_eq!(hexes(&st, "terraform"), set(full));
            assert_eq!(hexes(&st, "partial"), set(part));
            assert_eq!(hexes(&st, "build"), set(""));
            act(&mut st, way);
            // the projection and its scholar stay there
            assert_eq!((st.terrain_at(at("C5")), st.p[0].chrono, st.p[0].scholars), (now, mask("C5"), 0));
        }
    }
}

/// Felines: 3 levels for each city tile pay Palace 18, C14 and I19 pay for the
/// same city.
#[test]
fn felines_with_the_new_city_rewards() {
    let mut st = table((DESERT, FELINES, 18, RB_COINS), 3);
    palace(&mut st, 0, 18, "I12");
    build(&mut st, 0, GUILD, "E11");
    build(&mut st, 0, WORKSHOP, "E12 D11 D10");
    give_comp(&mut st, 0, CP_FOUND);
    give_innov(&mut st, 0, IN_PONTE);
    bridge(&mut st, 0, "B10", "D10");
    act(&mut st, "guild E12"); // 2 + 2 + 1 + 1 and 1 for the bridge
    assert_eq!(asked(&st).1, "city");
    act(&mut st, "city CT4"); // 6 VP, 6 coins
    let mut log = answers(&mut st);
    log.sort();
    // Felines: 3 levels, 1 book; C14: 4 VP, 1 book; the bridge: 2 levels, 2 coins
    assert_eq!(log[..2], [("gain book", 1); 2]);
    assert_eq!(log[2..], [1, 1, 2, 2, 3].map(|k| ("levels", k)), "each level in any discipline");
    assert_eq!((st.p[0].sci.iter().sum::<u8>(), st.p[0].books_total()), (5, 2));
    assert_eq!((st.p[0].vp, st.p[0].coins), (20 + 6 + 4 + 5, 20 - 6 + 6 + 2));
}

/// Goblins: 2 coins per spade also on the own projection, at once for its
/// Workshop.
#[test]
fn goblins_build_on_their_projection_with_the_spade_coins() {
    let mut st = table((DESERT, GOBLINS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    projection(&mut st, 0, "D5");
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (4, 0, [12, 0, 0]);
    act(&mut st, "build D5");
    assert_eq!((st.p[0].tools, st.p[0].coins, st.p[0].scholars, st.p[0].chrono), (0, 0, 1, 0));
    assert_eq!(st.projections_left(), 9);
}

/// Illusionists: an opened power action costs 1 less and scores again.
#[test]
fn illusionists_open_a_power_action() {
    for (n, points) in [(3, 1), (4, 2)] {
        let mut st = table((DESERT, ILLUSIONISTS, 1, RB_COINS), n);
        build(&mut st, 0, WORKSHOP, "D4");
        (st.used_power, st.p[0].locks, st.p[0].bowl) = (1 << PA_TOOLS, 1, [9, 0, 3]);
        act(&mut st, "power P3");
        assert_eq!((st.p[0].vp, st.p[0].tools, st.p[0].bowl, st.p[0].locks), (20 + points, 12, [12, 0, 0], 0));
        again(&mut st);
        st.p[0].bowl = [0, 0, 12];
        assert!(!can(&st, "power P3") && can(&st, "power P4"));
    }
}

/// Lizards: the free Workshop may go on the own projection if that is home
/// terrain already, before the spade of the bonus or after it.
#[test]
fn lizards_put_the_free_workshop_on_their_projection() {
    let mut st = lizard_city("D5");
    st.set_terrain(at("D5"), DESERT);
    act(&mut st, "city CT4");
    assert_eq!(asked(&st), (0, "spades", 1));
    assert_eq!(hexes(&st, "build"), set("D5"), "no other home land in reach");
    assert!(!can(&st, "terraform D5") && !can(&st, "partial D5"), "no spade needed there");
    let (tools, coins) = (st.p[0].tools, st.p[0].coins);
    let mut after = st.clone();
    act(&mut after, "skip");
    assert_eq!(asked(&after).1, "lizard workshop");
    for st in [&mut st, &mut after] {
        act(st, "build D5");
        assert_eq!((st.p[0].tools, st.p[0].coins, st.p[0].scholars, st.p[0].chrono), (tools, coins, 1, 0));
    }
    assert_eq!(asked(&after), (1, "main", 0));
    // the spade is still to come, but no second Workshop
    assert_eq!(asked(&st), (0, "spades", 1));
    act(&mut st, "terraform C5");
    assert_eq!(asked(&st), (1, "main", 0));
}

/// Lizards about to take a city tile; far from the city stands a Workshop on
/// D4 and an older projection on `chrono`.
fn lizard_city(chrono: &str) -> State {
    let mut st = table((DESERT, LIZARDS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "E11 E12");
    build(&mut st, 0, WORKSHOP, "D11 D12 D4");
    projection(&mut st, 0, chrono);
    act(&mut st, "guild D11");
    assert_eq!(asked(&st), (0, "city", 0));
    st
}

/// 11.3: "T&B and free Workshop of their bonus may end on the own Chrono hex,
/// if it is home terrain or is finished in that bonus." As on Board Game Arena,
/// the spade may go there without the Workshop, too.
#[test]
fn lizards_finish_their_projection_with_the_spade_of_the_bonus() {
    let mut st = lizard_city("D5"); // Wasteland, 1 spade from Desert
    st.set_terrain(at("C5"), DESERT); // another place for the Workshop
    act(&mut st, "city CT4");
    let ends = outcomes(&st, over_for_seat_0);
    let built = |s: &State, h: &str| s.kind_at(at(h)) == Some(WORKSHOP);
    let ways: BTreeSet<_> =
        ends.iter().map(|s| (s.terrain_at(at("D5")), built(s, "D5"), built(s, "C5"))).collect();
    let want = [
        (WASTELAND, false, false),
        (WASTELAND, false, true),
        (DESERT, true, false),
        (DESERT, false, true),
        (DESERT, false, false),
    ];
    assert_eq!(ways, want.into(), "the Workshop there, elsewhere or nowhere");
    // only a building ends the projection
    assert!(ends.iter().all(|s| s.p[0].chrono == if built(s, "D5") { 0 } else { mask("D5") }));
}

/// Lizards: C14 and Ponte Vecchio pay for the city that brings the bonus.
#[test]
fn lizards_with_the_new_city_rewards() {
    let mut st = table((DESERT, LIZARDS, 1, RB_COINS), 3);
    build(&mut st, 0, GUILD, "C4 D4");
    build(&mut st, 0, WORKSHOP, "C5 D5");
    give_comp(&mut st, 0, CP_FOUND);
    give_innov(&mut st, 0, IN_PONTE);
    st.p[0].bowl = [5, 4, 3];
    st.set_terrain(at("C6"), PLAINS); // 1 spade away
    // 2 + 2 + 1 + 1 and 1 for the bridge
    play(&mut st, &["power P1", "bridge D4-F4"]);
    assert_eq!(asked(&st), (0, "city", 0));
    act(&mut st, "city CT1");
    assert_eq!((st.p[0].vp, st.p[0].coins), (20 + 4 + 4, 20 + 2));
    assert_eq!(asked(&st), (0, "spades", 1));
    act(&mut st, "terraform C6");
    assert_eq!(asked(&st).1, "lizard workshop");
    act(&mut st, "build C6");
    let ends = outcomes(&st, over_for_seat_0);
    let mut log = answers(&mut st);
    log.sort();
    assert_eq!(log, [("gain book", 1), ("levels", 1), ("levels", 2)]);
    assert_eq!((st.p[0].sci.iter().sum::<u8>(), st.p[0].books_total()), (2, 1));
    // each level in any discipline: 4 ways in one, 6 in two
    assert_eq!(ends.iter().map(|s| s.p[0].sci).collect::<BTreeSet<_>>().len(), 4 + 6);
    assert_eq!((st.p[0].tools, st.p[0].coins), (10 + 3, 22), "both parts are free");
}

fn mole(own: &str, chrono: &str) -> State {
    let mut st = table((DESERT, MOLES, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, own);
    for h in chrono.split_whitespace() {
        projection(&mut st, 0, h);
    }
    // all land is Desert, so only the reach decides
    let free: Vec<usize> = Bits(st.m().land & !st.occupied()).collect();
    free.into_iter().for_each(|x| st.set_terrain(x, DESERT));
    st.check().unwrap();
    st
}

fn tunnels(st: &State) -> BTreeSet<String> {
    if !can(st, "tunnel") {
        return BTreeSet::new();
    }
    let mut st = st.clone();
    act(&mut st, "tunnel");
    hexes(&st, "build")
}

/// X6: a tunnel may start at an own projection.
#[test]
fn moles_tunnel_from_a_projection() {
    // two steps from D4 with one hex between
    let far = "B3 B4 B5 C6 D2 E3 F4 F5";
    assert_eq!(tunnels(&mole("D4", "")), set(far));
    let from = tunnels(&mole("I12", "D4"));
    assert!(set(far).is_subset(&from), "{from:?}");
}

/// X6 and 9.3: "it does not count as a building the target may not touch".
#[test]
fn moles_tunnel_to_a_hex_beside_their_projection() {
    let hexes = tunnels(&mole("D4", "C5"));
    for h in ["C6", "B4", "B5"] {
        assert!(hexes.contains(h), "{h} touches no building: {hexes:?}");
    }
}

/// 11.3: the hex of the own projection "may be the target if it touches no own
/// building".
#[test]
fn moles_tunnel_to_their_projection() {
    let hexes = tunnels(&mole("D4", "C6"));
    assert!(hexes.contains("C6"));
    let hexes = tunnels(&mole("D4", "C5"));
    assert!(!hexes.contains("C5"));
}

/// Q17: exactly one hex between the start and the target. A projection far from
/// every other start point cannot be tunnelled to from itself.
#[test]
fn moles_do_not_tunnel_from_a_projection_to_itself() {
    let hexes = tunnels(&mole("I12", "D4"));
    assert!(!hexes.contains("D4"), "start and target are the same hex");
}

/// 11.3: a tunnel may skip projections, also those of others; the hex of
/// somebody else's is no target.
#[test]
fn moles_tunnel_under_projections_of_others() {
    let mut st = mole("D4", "");
    st.p[1].chrono = mask("C4 C5 D5 B4");
    assert_eq!(tunnels(&st), set("B3 B5 C6 D2 E3 F4 F5"));
}

/// 11.3: their bridge may start at an own projection and cross land, as often
/// as they like, and a Lock Breaker does nothing for it.
#[test]
fn moles_bridge_from_a_projection() {
    let mut st = mole("I12", "C5");
    st.p[0].locks = 1;
    for (k, to) in ["A5", "E4", "B3"].into_iter().enumerate() {
        let free: BTreeSet<String> = {
            let mut st = st.clone();
            act(&mut st, "moles bridge");
            hexes(&st, "bridge").into_iter().filter(|b| b.contains("C5")).collect()
        };
        assert!(!free.is_empty(), "bridge {k} to {to}");
        play(&mut st, &["moles bridge", &format!("bridge {}", free.first().unwrap())]);
        assert_eq!((st.p[0].bridges as usize, st.p[0].locks, st.p[0].tools), (k + 1, 1, 10 - k as i16 - 1));
        again(&mut st);
    }
    assert!(!can(&st, "moles bridge"));
}

/// Navigators: 2 VP and 1 coin also for the Workshop on an own projection that
/// a river touches.
#[test]
fn navigators_score_on_their_projection() {
    let mut st = table((DESERT, NAVIGATORS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    projection(&mut st, 0, "D5");
    act(&mut st, "build D5");
    assert_eq!((st.p[0].vp, st.p[0].coins, st.p[0].scholars), (22, 20 - 2 + 1, 1));
}

/// Philosophers and Psychics open their own space again. Between the two
/// actions of the Psychics no Lock Breaker is used (X15).
#[test]
fn philosophers_and_psychics_open_their_space() {
    let start = |faction: u8, s: usize| {
        let mut st = table((DESERT, faction, 1, RB_COINS), 3);
        build(&mut st, 0, WORKSHOP, "D4");
        st.p[0].used = 1 << s;
        st.used_power = 1 << PA_COINS;
        st
    };
    let mut st = start(PHILOSOPHERS, S_PHILO);
    assert!(!can(&st, "special philosophers"));
    st.p[0].locks = 1;
    play(&mut st, &["special philosophers", "gain law"]);
    assert_eq!((st.p[0].locks, st.p[0].books), (0, [0, 1, 0, 0]));
    let mut st = start(PSYCHICS, S_PSYCH);
    assert!(!can(&st, "special psychics"));
    (st.p[0].locks, st.p[0].bowl) = (2, [5, 0, 7]);
    act(&mut st, "special psychics");
    assert_eq!((asked(&st), st.p[0].locks, st.p[0].bowl), ((0, "main", 1), 1, [0, 5, 7]));
    assert!(!can(&st, "special psychics") && !can(&st, "power P4") && can(&st, "power P3"));
    act(&mut st, "power P3");
    again(&mut st);
    assert!(can(&st, "special psychics"), "next turn, with the second one");
}

/// Desert: the setup spade comes after the Futurists' projection and may use it
/// as start point, but not on its hex. Swamp: 6 scholars are in the supply.
#[test]
fn setup_spade_beside_the_first_projection() {
    let seats = seats((DESERT, FUTURISTS, 1, RB_COINS), 2);
    let mut st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
    while asked(&st).1 != "place" {
        let first = options(&st).into_iter().next().unwrap();
        act(&mut st, &first);
    }
    settled(&mut st, ["D4", "A11"]);
    assert_eq!(asked(&st), (0, "projection", 0));
    act(&mut st, "put C5");
    assert_eq!(asked(&st), (0, "spades", 1));
    assert!(!touches(&st, "C5"));
    assert_eq!(hexes(&st, "partial"), set("B4 B5 B10 C4 C6"));
    assert_eq!(hexes(&st, "terraform"), set("A10 D5"));

    let seats = self::seats((SWAMP, FUTURISTS, 1, RB_COINS), 2);
    let mut st = drafted(&deal(DRAFT_DRAFTING, &seats), &seats);
    while ask(st.top()) != "projection" {
        let first = options(&st).into_iter().next().unwrap();
        act(&mut st, &first);
    }
    assert_eq!((st.p[0].scholars, st.p[0].scholars_left()), (1, 6));
    let first = options(&st).into_iter().find(|o| o != "skip").unwrap();
    act(&mut st, &first);
    assert_eq!((st.p[0].scholars, st.p[0].scholars_left()), (1, 5));
}

/// 11.7, RS9: 1 VP for each extra level in Phase II.
#[test]
fn extra_levels_score_with_rs9() {
    let mut st = libella("competency C12", |st| st.round_tiles[1] = LEVEL);
    assert_eq!(st.p[0].vp, 22, "1 level and the extra one");
    act(&mut st, "libella L2");
    let mut st = table((DESERT, MECHAS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    (st.round_tiles[1], st.book_actions) = (LEVEL, [BA_COINS as u8, 0, 1]);
    st.p[0].books = [2, 0, 0, 0];
    let name = describe(&st, BOOKS.act(BA_COINS));
    play(&mut st, &[&name, "level law"]);
    assert_eq!(st.p[0].vp, 24);
    // the 40-point tile
    let mut st = table((DESERT, FUTURISTS, 1, RB_SEND), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    st.round_tiles[1] = LEVEL;
    (st.p[0].vp, st.p[0].scholars, st.p[0].profit) = (37, 1, [NONE, 1]);
    act(&mut st, "scholar law 1"); // 2 VP and 1 for the level
    for (k, d) in ["medicine", "banking", "medicine", "engineering"].into_iter().enumerate() {
        assert_eq!((asked(&st), st.p[0].vp), ((0, "levels", 4 - k as u8), 40 + k as i16));
        act(&mut st, &format!("level {d}"));
    }
    assert_eq!((asked(&st), st.p[0].vp, st.p[0].sci), ((1, "main", 0), 44, [1, 1, 1, 2]));
}

/// 11.7, RS6: 5 VP and the bonus of the Aristocrats both come.
#[test]
fn aristocrats_score_the_round_tile_too() {
    let mut st = table((DESERT, ARISTOCRATS, 1, RB_COINS), 3);
    build(&mut st, 0, SCHOOL, "D4");
    st.round_tiles[1] = BIG;
    play(&mut st, &["university D4", "competency C9"]);
    assert_eq!((st.p[0].vp, st.p[0].tools, asked(&st)), (25, 6, (0, "spades", 3)));
}

/// B9 builds as well: 2 VP and 1 coin for the Navigators beside a river.
#[test]
fn navigators_score_with_the_free_workshop() {
    let mut st = table((DESERT, NAVIGATORS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    st.book_actions = [BA_HOME as u8, 0, 1];
    st.p[0].books = [2, 0, 0, 0];
    st.set_terrain(at("D5"), DESERT);
    projection(&mut st, 0, "D5");
    let name = describe(&st, BOOKS.act(BA_HOME));
    act(&mut st, &name);
    assert!(can(&st, "build F7") && !can(&st, "build D5"), "X5");
    act(&mut st, "build F7");
    assert_eq!((st.p[0].vp, st.p[0].coins, st.p[0].tools), (22, 21, 10));
}

// -------------------------------------------------------- forgotten cases? ----
/// 1.1: "With an empty supply the gain is lost, and the rest of the same tile
/// is kept."
#[test]
fn empty_supplies_keep_the_rest_of_the_tile() {
    let start = |locks: u8, chronos: bool| {
        let mut st = table((DESERT, URBANEERS, 1, RB_COINS), 3);
        build(&mut st, 0, GUILD, "D4 E11 E12");
        build(&mut st, 0, WORKSHOP, "D11 D12");
        st.p[1].locks = locks;
        if chronos {
            st.p[1].chrono = mask("G0 G2 G3 G5 G6");
            st.p[2].chrono = mask("H1 H2 H4 H5");
        }
        st
    };
    let mut st = start(9, false);
    play(&mut st, &["school D4", "competency C13"]);
    assert_eq!((asked(&st), st.p[0].locks, st.p[0].sci[MEDICINE]), ((0, "gain book", 1), 0, 3));
    let mut st = start(9, false);
    play(&mut st, &["guild D11", "city CT8"]);
    assert_eq!((st.p[0].vp, st.p[0].keys, st.p[0].locks, st.p[0].bowl), (26, 1, 0, [2, 10, 0]));
    let mut st = start(8, false);
    play(&mut st, &["guild D11", "city CT8"]);
    assert_eq!((st.p[0].locks, st.locks_left()), (1, 0));
    let mut st = start(0, true);
    play(&mut st, &["school D4", "competency C15"]);
    // 6 power, and 1 for engineering 3
    assert_eq!((asked(&st), st.p[0].tools, st.p[0].bowl), ((1, "main", 0), 10 - 3 + 1, [0, 10, 2]));
}

/// Q24 and 11.2: pass effects go in an order the player likes, and the reward
/// for 30 or 40 points is finished before the next one. So the 2 VP of C9 can
/// reach 40, the 4 levels raise the lowest discipline, and C12 counts it then.
#[test]
fn passing_over_40_before_the_lowest_level_counts() {
    let mut st = table((DESERT, FUTURISTS, 1, RB_COINS), 3);
    build(&mut st, 0, WORKSHOP, "D4");
    st.p[0].comps = 1 << CP_CITY | 1 << CP_LOWEST;
    (st.p[0].keys, st.p[0].cities[CT_COINS], st.city_left[CT_COINS]) = (1, 1, 2);
    (st.p[0].vp, st.p[0].sci, st.p[0].profit) = (38, [0, 4, 4, 4], [NONE, 1]);
    let pass = options(&st).into_iter().find(|o| o.starts_with("pass")).unwrap();
    act(&mut st, &pass);
    let best = outcomes(&st, over_for_seat_0).iter().map(|s| s.p[0].vp).max();
    assert_eq!(best, Some(38 + 2 + 4));
}

/// 10.3, X24: a Lock Breaker gained in this turn waits for the next one, also
/// if a river city of Palace 14 brings it before the action.
#[test]
fn lock_breaker_of_a_river_city_waits_for_the_next_turn() {
    let mut st = table((DESERT, URBANEERS, 14, RB_COINS), 3);
    palace(&mut st, 0, 14, "G0");
    build(&mut st, 0, GUILD, "F0");
    build(&mut st, 0, WORKSHOP, "G2 H1");
    (st.used_power, st.p[0].bowl) = (1 << PA_TOOLS, [0, 0, 12]);
    assert!(!can(&st, "power P3"));
    play(&mut st, &["river city G1", "city CT8", "skip"]);
    assert_eq!((asked(&st), st.p[0].locks), ((0, "main", 0), 1));
    assert!(!can(&st, "power P3"), "opened in the turn in which the Lock Breaker came");
}

/// Hexes to build on as the specification has them, worked out hex by hex:
/// 0.2 (start point, S, reach), Q17 (jumps), X6, X7, X10, Q28.
fn slow_targets(st: &State, who: usize, mode: u8) -> Mask {
    let p = &st.p[who];
    let near = |x: usize| Bits(expand(bit(x)) & !bit(x));
    let (land, river) = (st.m().land, st.m().river);
    let has = |m: Mask, x: usize| m >> x & 1 == 1;
    let touch = |x: usize, m: Mask| {
        near(x).any(|y| has(m, y))
            || (0..st.n_bridge as usize).any(|i| {
                let (a, b) = (st.bridge[i].0 as usize, st.bridge[i].1 as usize);
                st.bridge_owner[i] as usize == who && (a == x && has(m, b) || b == x && has(m, a))
            })
    };
    let start = p.occ | p.chrono;
    let tile_a = st.phase == PH_ACTION && p.bonus == RB_RIVER && !p.passed;
    let s = p.sail + p.has_comp(CP_REACH) as u8 + tile_a as u8;
    let mut out = 0;
    for x in 0..N {
        let mine = has(p.chrono & !st.fresh, x);
        let taken = (0..st.n()).any(|q| has(st.p[q].occ | st.p[q].chrono, x));
        if !has(land, x) || taken && !mine {
            continue;
        }
        let ok = if mode == MODE_NORMAL {
            // river hexes at most s steps from x
            let mut seen = 0;
            let mut edge = vec![x];
            for _ in 0..s {
                let next: BTreeSet<usize> =
                    edge.iter().flat_map(|&y| near(y)).filter(|&y| has(river, y) && !has(seen, y)).collect();
                seen |= next.iter().fold(0, |m, &y| m | bit(y));
                edge = next.into_iter().collect();
            }
            mine || touch(x, start) || (0..N).any(|y| has(seen, y) && near(y).any(|z| has(start & !bit(x), z)))
        } else {
            let board = |y: &usize| has(land | river, *y);
            // a hex that touches a start point is not two steps away from it
            let start = start & !expand(bit(x)) & !bit(x);
            let one = near(x).filter(board).any(|m| near(m).any(|y| has(start, y)));
            let two = || {
                near(x).filter(board).any(|m| near(m).filter(board).any(|k| near(k).any(|y| has(start, y))))
            };
            !touch(x, p.occ) && (one || mode == MODE_FLIGHT && two())
        };
        out |= (ok as Mask) << x;
    }
    out
}

/// Plays random games with all new pieces that fit, and shows each position.
fn random_games(seed: u64, games: usize, mut look: impl FnMut(&State)) {
    let mut rng = Rng::new(seed);
    let mut legal = Vec::new();
    for i in 0..games {
        let players = 2 + i % 4;
        let cfg = Config { players: players as u8, draft: (i / 4 % NDRAFT) as u8, map: (players == 2) as u8, exp: 2 };
        let mut st = State::new(cfg, &mut rng);
        while !st.over() {
            look(&st);
            if st.top().kind == T_MAIN && rng.below(4) == 0 {
                // goods from nowhere, so that a lot gets built
                let who = st.to_move();
                let p = &mut st.p[who];
                (p.coins, p.tools) = (p.coins + 5, p.tools + 3);
                p.books[rng.below(4)] += 1;
                p.gain_scholars(1);
            }
            st.legal(&mut legal);
            let dull = |a: u16| is_pass(a as usize) || is_conversion(a as usize);
            let few: Vec<u16> = legal.iter().copied().filter(|&a| !dull(a) || rng.below(10) == 0).collect();
            let pool = if few.is_empty() { &legal } else { &few };
            st.apply(pool[rng.below(pool.len())] as usize);
        }
    }
}

/// What sections 1 and 2 say of the factions' own tiles holds all the time.
#[test]
fn random_games_keep_the_faction_rules() {
    let mut wrong: BTreeMap<&str, u32> = BTreeMap::new();
    let mut seen = [0u32; 3];
    random_games(77, 300, |st| {
        for q in 0..st.n() {
            let p = &st.p[q];
            let mut check = |ok: bool, what: &'static str| *wrong.entry(what).or_default() += !ok as u32;
            let asks = |kind: u8| st.tasks().iter().any(|t| t.kind == kind && t.who as usize == q);
            check(p.faction == FUTURISTS || (p.future, p.profit) == ([NONE; 3], [NONE; 2]), "only the Futurists' tiles");
            check(p.faction == LIBELLAS || p.libella == 0, "only the Libellas' tiles");
            if st.phase <= PH_SETUP {
                continue;
            }
            match p.faction {
                LIBELLAS => {
                    let taken = 4 - p.libella.count_ones() + asks(T_LIBELLA) as u32;
                    check(taken == p.comps.count_ones().min(4), "Libellas: one own tile for each of the first four");
                    seen[0] += 1;
                }
                FUTURISTS => {
                    // the reward may wait for the end of a terraform and build
                    for (k, points) in [30, 40].into_iter().enumerate() {
                        let paid = p.profit[k] == NONE || p.vp < points || asks(T_SPADES);
                        check(paid, "Futurists: points without their tile");
                    }
                    let now = st.phase == PH_INCOME && st.round % 2 == 0;
                    let gone = st.round as usize / 2 - now as usize;
                    check((0..3).all(|k| (p.future[k] == NONE) == (k < gone)), "Futurists: income tiles of the right rounds");
                    seen[1] += 1;
                }
                RIVER_GUARDS => {
                    let own = st.bridge_owner[..st.n_bridge as usize].iter().filter(|&&o| o as usize == q).count();
                    let mut other = st.clone();
                    other.p[q].faction = MECHAS;
                    check(st.income_of(q).1 == other.income_of(q).1 + own as i16, "River Guards: a tool for each bridge");
                    seen[2] += 1;
                }
                _ => {}
            }
        }
    });
    wrong.retain(|_, k| *k > 0);
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(seen.iter().all(|&k| k > 10_000), "{seen:?}");
}

/// Hexes on offer in random positions against `slow_targets`: reach for
/// buildings and projections, and the jumps. The jumps are looked at for
/// everybody, as Moles and Palace 9 are rare.
#[test]
fn random_games_reach_and_jumps() {
    let mut wrong: BTreeMap<String, u32> = BTreeMap::new();
    let mut seen = [0u32; 2];
    random_games(78, 300, |st| {
        let (who, kind) = (st.to_move(), st.top().kind);
        let p = &st.p[who];
        // tests of their own: a projection that comes inside a T&B, and passing
        let special = p.passed || kind == T_SPADES && st.fresh != 0;
        if special || st.phase != PH_ACTION || !matches!(kind, T_MAIN | T_SPADES | T_CHRONO | T_NEUTRAL) {
            return;
        }
        let put = kind == T_CHRONO;
        seen[put as usize] += (p.chrono != 0 || p.has_comp(CP_REACH)) as u32;
        for mode in [MODE_NORMAL, MODE_TUNNEL, MODE_FLIGHT] {
            if put && mode != MODE_NORMAL {
                break;
            }
            let slow = slow_targets(st, who, mode);
            let (fast, slow) =
                if put { (st.chrono_spots(who), slow & !p.chrono) } else { (st.targets(who, mode), slow) };
            for x in Bits(fast ^ slow) {
                let place = if put {
                    "for a projection"
                } else if mode == MODE_NORMAL {
                    "for a building"
                } else if p.chrono >> x & 1 == 1 {
                    "jump to the own projection"
                } else if st.beside(who, p.chrono) >> x & 1 == 1 {
                    "jump to a hex beside the own projection"
                } else {
                    "other jump"
                };
                let what = if fast >> x & 1 == 1 { "too many" } else { "missing" };
                *wrong.entry(format!("{place}: {what}")).or_default() += 1;
            }
        }
    });
    assert!(seen[0] > 10_000 && seen[1] > 300, "{seen:?}");
    assert!(wrong.is_empty(), "{wrong:#?}");
}
