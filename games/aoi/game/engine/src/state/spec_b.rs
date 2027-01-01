//! Chrono Projections and Lock Breakers, checked against the specification of
//! the expansion (sections 0.2, 9, 10, 11 and 14), not against the code.
//!
//! Most positions stand on this corner of the side for 3-5 players. The home
//! terrain is Wasteland, and a Workshop on D2 is the only building. With
//! sailing 1 it reaches D4 over the river hex D3, but not D5 behind it.
//!
//! ```text
//!   C1 Lake   C2 Swamp   C3 ~   C4 Mountain   C5 Plains
//!     D1 Mountain  D2 HOME  D3 ~   D4 Desert   D5 HOME   D6 ~
//!   E1 Forest  E2 Plains  E3 Desert  E4 ~   E5 ~   E6 ~
//! ```
//!
//! Spades to Wasteland: Desert and Mountain 1, Plains and Forest 2, Lake and
//! Swamp 3.

use super::*;
use crate::hex::{name, parse};
use crate::trace::{ask, describe, BOOK_IDS, SPECIAL_IDS};
use std::collections::BTreeSet;

// ---------------------------------------------------------------- helpers ----
const NOTHING: u8 = 11; // round tile RS12: innovations only

fn at(h: &str) -> usize {
    parse(h).unwrap_or_else(|| panic!("no hex {h}"))
}

fn hexes(s: &str) -> Mask {
    s.split_whitespace().fold(0, |m, h| m | bit(at(h)))
}

fn list(m: Mask) -> String {
    Bits(m).map(name).collect::<Vec<_>>().join(" ")
}

/// The same hexes in both? `want` as names.
#[track_caller]
fn same(got: Mask, want: &str, what: &str) {
    let want = hexes(want);
    assert!(got == want, "{what}: too many [{}], missing [{}]", list(got & !want), list(want & !got));
}

/// Round 2 of a game with the expansion, seat 0 to move. The map is empty and
/// nobody has anything but a bonus tile without effect during the round.
fn table(players: &[(u8, u8)]) -> State {
    let n = players.len();
    let cfg = Config { players: n as u8, draft: DRAFT_DRAFTING, map: 0, exp: 1 };
    let mut st = State::new(cfg, &mut Rng::new(5));
    let mut legal = Vec::new();
    while st.phase != PH_ACTION {
        st.legal(&mut legal);
        st.apply(legal[0] as usize);
    }
    st.round = 2;
    st.round_tiles = [NOTHING; 6];
    st.final_tile = 3; // Schools
    st.terr = st.m().terr;
    st.kinds = [0; KINDS];
    (st.neutral, st.annex, st.city, st.fresh) = (0, 0, 0, 0);
    (st.n_bridge, st.white, st.bridge_owner) = (0, NONE, [NONE; 16]);
    (st.used_power, st.used_book) = (0, 0);
    st.city_left = [3; XCITY];
    st.slots = if n == 2 { [2; 4] } else { [0; 4] };
    st.top12 = [NONE; 4];
    for c in 0..XCOMP {
        st.comp_left[c] = if st.comp_at[c] == NONE { 0 } else { 4 };
    }
    for (q, &(home, faction)) in players.iter().enumerate() {
        st.p[q] = Player { home, faction, bonus: st.p[q].bonus, ..Player::new() };
    }
    for q in 0..n {
        tile(&mut st, q, [RB_COINS, RB_POWER, RB_BIG, RB_SCHOOL, RB_LEVEL][q]);
    }
    assert_eq!((st.top().kind, st.to_move(), st.sp), (T_MAIN, 0, 1));
    st.check().unwrap();
    st
}

/// Red (seat 0, Wasteland) with a Workshop on D2, Gray (Mountain) and Blue
/// (Lake), who have already passed.
fn red_alone(faction: u8) -> State {
    let mut st = table(&[(WASTELAND, faction), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    passed(&mut st, 1);
    passed(&mut st, 2);
    own(&mut st, 0, "D2", WORKSHOP);
    st
}

/// The player holds this bonus tile; the tiles stay different from each other.
fn tile(st: &mut State, q: usize, b: u8) {
    let old = st.p[q].bonus;
    if old == b {
        return;
    }
    if st.bonus >> b & 1 == 1 {
        st.bonus = st.bonus & !(1 << b) | 1 << old;
    } else if let Some(r) = (0..st.n()).find(|&r| st.p[r].bonus == b) {
        st.p[r].bonus = old;
    }
    st.p[q].bonus = b;
}

/// The player has passed in this round and keeps his tile.
fn passed(st: &mut State, q: usize) {
    st.p[q].passed = true;
    st.next_order[st.n_passed as usize] = q as u8;
    st.n_passed += 1;
}

/// A building on home terrain, wherever that is.
fn own(st: &mut State, q: usize, h: &str, kind: usize) {
    st.set_terrain(at(h), st.p[q].home);
    st.put(q, at(h), kind, false);
}

/// A projection from an earlier turn.
fn chrono(st: &mut State, q: usize, h: &str) {
    assert!(st.developed() >> at(h) & 1 == 0 && st.p[q].scholars_left() > 0, "{h}");
    st.p[q].chrono |= bit(at(h));
}

/// Competency `c` lies at `place` (discipline * 3 + row) of the display.
fn display(st: &mut State, c: usize, place: u8) {
    if let Some(k) = (0..XCOMP).find(|&k| st.comp_at[k] == place && k != c) {
        st.comp_at[k] = st.comp_at[c];
        st.comp_left[k] = if st.comp_at[k] == NONE { 0 } else { 4 };
    }
    st.comp_at[c] = place;
    st.comp_left[c] = 4;
}

fn names(st: &State) -> Vec<String> {
    let mut legal = Vec::new();
    st.legal(&mut legal);
    legal.iter().map(|&a| describe(st, a as usize)).collect()
}

fn can(st: &State, what: &str) -> bool {
    names(st).iter().any(|n| n == what)
}

/// Hexes for which the question offers `what`, as in "build D4".
fn offered(st: &State, what: &str) -> Mask {
    names(st).iter().filter_map(|n| n.strip_prefix(what)?.strip_prefix(' ')).fold(0, |m, h| m | bit(at(h)))
}

/// Anything on offer that would touch the hex.
fn about(st: &State, h: &str) -> Vec<String> {
    names(st).into_iter().filter(|n| n.split_once(' ').is_some_and(|x| x.1 == h)).collect()
}

fn code(st: &State, what: &str) -> usize {
    let mut legal = Vec::new();
    st.legal(&mut legal);
    let a = legal.iter().find(|&&a| describe(st, a as usize) == what);
    *a.unwrap_or_else(|| panic!("{what} is not offered at {:?}: {:?}", ask(st.top()), names(st))) as usize
}

#[track_caller]
fn act(st: &mut State, what: &str) {
    st.apply(code(st, what));
    st.check().unwrap_or_else(|e| panic!("{e} after {what}"));
}

/// The player to move passes and takes any open tile.
#[track_caller]
fn pass(st: &mut State) {
    let what = names(st).into_iter().find(|n| n.starts_with("pass")).unwrap();
    act(st, &what);
}

/// Who is asked, and what.
fn question(st: &State) -> (usize, &'static str) {
    (st.to_move(), ask(st.top()))
}

/// Scholars: hand, own supply, on projections.
fn scholars(st: &State, q: usize) -> (u8, u8, u32) {
    (st.p[q].scholars, st.p[q].scholars_left(), st.p[q].chrono.count_ones())
}

// ------------------------------------------------- 9.6, the book's example ----
/// Section 14, case 1.
#[test]
fn example_of_the_book() {
    let mut st = table(&[(WASTELAND, BLESSED), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    tile(&mut st, 0, RB_CHRONO);
    own(&mut st, 0, "D2", WORKSHOP);
    own(&mut st, 1, "C4", WORKSHOP);
    let p = &mut st.p[0];
    (p.sail, p.tools, p.coins, p.bowl) = (1, 5, 10, [0, 0, 4]);
    let p = &mut st.p[1];
    // three coins, and no power that could become more of them
    (p.tools, p.coins, p.scholars, p.bowl) = (2, 3, 2, [5, 1, 0]);
    assert!(!can(&st, "build D5"), "out of reach of the Workshop");

    // 1. The projection goes on D4, with a scholar from the supply. Gray gains nothing.
    act(&mut st, "special m");
    assert_eq!(question(&st), (0, "projection"));
    same(offered(&st, "put"), "B3 C2 D1 D4 E2 E3", "places");
    act(&mut st, "put D4");
    assert_eq!(scholars(&st, 0), (0, 6, 1));
    assert_eq!((st.p[1].bowl, st.p[1].vp), ([5, 1, 0], 20));
    assert_eq!(question(&st), (1, "main"));
    assert!(!can(&st, "guild C4"), "a projection makes no Guild cheaper");
    act(&mut st, "scholar banking 1");
    pass(&mut st);

    // 2. A Workshop on D5, with the projection as start point.
    assert_eq!(question(&st), (0, "main"));
    act(&mut st, "build D5");
    assert_eq!((st.p[0].tools, st.p[0].coins), (4, 8));
    assert_eq!(question(&st), (1, "main"));
    assert!(!can(&st, "guild C4"));
    act(&mut st, "scholar law 1");

    // 3. P5: one free spade on D4 and a Workshop there.
    act(&mut st, "power P5");
    act(&mut st, "build D4");
    assert_eq!((st.p[0].tools, st.p[0].coins, st.p[0].bowl), (3, 6, [4, 0, 0]));
    assert_eq!((st.terrain_at(at("D4")), st.kind_at(at("D4"))), (WASTELAND, Some(WORKSHOP)));
    assert_eq!(scholars(&st, 0), (1, 6, 0));
    assert_eq!(st.projections_left(), 9);

    // 4. Now Gray gains 1 power, and his Guild costs 3 coins.
    assert_eq!((st.p[1].bowl, st.p[1].vp), ([4, 2, 0], 20));
    assert_eq!(question(&st), (1, "main"));
    let cost = st.payment(code(&st, "guild C4")).unwrap();
    assert_eq!((cost.tools, cost.coins), (2, 3));
}

// ------------------------------------------------------------- 9.2 placing ----
/// It costs a scholar of the supply and nothing else, and it is no build: no
/// points, no city, no power for the neighbours.
#[test]
fn placing_costs_a_scholar_of_the_supply_and_is_no_build() {
    let mut st = table(&[(WASTELAND, BLESSED), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    st.round_tiles[1] = 0; // 2 VP per Workshop
    tile(&mut st, 0, RB_CHRONO);
    // value 7 without a fourth building
    own(&mut st, 0, "D2", PALACE);
    own(&mut st, 0, "D1", GUILD);
    own(&mut st, 0, "C2", GUILD);
    own(&mut st, 1, "C4", GUILD);
    let p = &mut st.p[0];
    (p.sail, p.tools, p.coins, p.scholars, p.books, p.bowl) = (1, 2, 3, 2, [1; 4], [1, 2, 3]);
    st.p[1].bowl = [5, 7, 0];
    let before = st.clone();
    act(&mut st, "special m");
    act(&mut st, "put D4");
    let (p, q) = (&st.p[0], &before.p[0]);
    assert_eq!((p.tools, p.coins, p.books, p.bowl, p.vp), (q.tools, q.coins, q.books, q.bowl, q.vp));
    assert_eq!(scholars(&st, 0), (2, 4, 1));
    assert_eq!(st.projections_left(), 8);
    assert_eq!((st.terr, st.kinds, st.city), (before.terr, before.kinds, 0));
    assert_eq!((question(&st), st.p[1].bowl), ((1, "main"), [5, 7, 0]));
    assert_eq!(st.p[0].used, 1 << S_BONUS_CHRONO);
}

/// Any empty land in reach of a building or of another own projection,
/// whatever its terrain; nothing with a building or a projection of anybody.
#[test]
fn a_projection_goes_on_any_empty_land_in_reach() {
    let mut st = table(&[(WASTELAND, BLESSED), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    tile(&mut st, 0, RB_CHRONO);
    st.p[0].sail = 1;
    own(&mut st, 0, "D2", WORKSHOP);
    chrono(&mut st, 0, "F5");
    own(&mut st, 1, "C4", WORKSHOP);
    chrono(&mut st, 1, "E3");
    act(&mut st, "special m");
    // D2: C2 D1 E2 touch it, B3 D4 lie over a river hex (C4 and E3 are taken)
    // F5: F4 G5 G6 touch it, D4 D5 E7 F7 lie over a river hex
    same(offered(&st, "put"), "C2 D1 E2 B3 D4 F4 G5 G6 D5 E7 F7", "places");
    assert!(can(&st, "skip"));
    assert_eq!(names(&st).len(), 12);
}

#[test]
fn no_projection_with_an_empty_supply_of_scholars() {
    let mut st = red_alone(BLESSED);
    tile(&mut st, 0, RB_CHRONO);
    chrono(&mut st, 0, "I4");
    (st.p[0].scholars, st.p[0].deployed) = (4, 2);
    assert_eq!(scholars(&st, 0), (4, 0, 1));
    assert!(!can(&st, "special m"));
    // a scholar of the hand that becomes a tool goes back to the supply
    act(&mut st, "convert scholar tool");
    act(&mut st, "special m");
    act(&mut st, "put E3");
    assert_eq!(scholars(&st, 0), (3, 0, 2));
}

#[test]
fn no_projection_if_all_nine_are_on_the_map() {
    let mut st = red_alone(BLESSED);
    tile(&mut st, 0, RB_CHRONO);
    for h in ["I4", "I5", "I6", "I7", "I8"] {
        chrono(&mut st, 1, h);
    }
    for h in ["A8", "A9", "A10", "A11"] {
        chrono(&mut st, 2, h);
    }
    st.check().unwrap();
    assert_eq!(st.projections_left(), 0);
    assert!(!can(&st, "special m"));
    st.p[2].chrono &= !bit(at("A8"));
    assert!(can(&st, "special m"));
}

/// Without a scholar, a projection or a hex it is lost. The 6 power and the
/// tool of C15 stay, and so do the level and the books of its place.
#[test]
fn c15_keeps_its_goods_if_the_projection_is_lost() {
    for case in 0..4 {
        let mut st = red_alone(BLESSED);
        display(&mut st, CP_CHRONO, 2);
        own(&mut st, 0, "D2", WORKSHOP);
        st.swap_building(0, at("D2"), WORKSHOP, GUILD);
        st.p[0].cnt[GUILD] = 1;
        st.p[0].cnt[WORKSHOP] = 0;
        st.p[0].coins = 5;
        st.p[0].tools = 3;
        st.p[0].bowl = [7, 0, 0];
        match case {
            0 => st.p[0].scholars = 7,
            1 => {
                for h in ["I4", "I5", "I6", "I7", "I8"] {
                    chrono(&mut st, 1, h);
                }
                for h in ["A8", "A9", "A10", "A11"] {
                    chrono(&mut st, 2, h);
                }
            }
            2 => {
                for h in ["C2", "D1", "E2", "E3"] {
                    chrono(&mut st, 1, h);
                }
            }
            _ => {}
        }
        act(&mut st, "school D2");
        act(&mut st, "competency C15");
        if case == 3 {
            assert_eq!(question(&st), (0, "projection"));
            same(offered(&st, "put"), "C2 D1 E2 E3", "places");
            act(&mut st, "skip");
        }
        assert_eq!(question(&st), (0, "main"), "case {case}");
        let p = &st.p[0];
        assert_eq!((p.tools, p.coins, p.bowl, p.vp), (1, 0, [1, 6, 0], 20), "case {case}");
        assert_eq!((p.sci, p.books, p.chrono), ([1, 0, 0, 0], [2, 0, 0, 0], 0), "case {case}");
    }
}

#[test]
fn a_projection_may_be_declined() {
    let mut st = red_alone(BLESSED);
    tile(&mut st, 0, RB_CHRONO);
    act(&mut st, "special m");
    act(&mut st, "skip");
    assert_eq!((scholars(&st, 0), st.projections_left()), ((0, 7, 0), 9));
    assert!(!can(&st, "special m"), "the space is used all the same");
}

/// Reach is measured when the projection is gained: the School of I15 counts.
#[test]
fn a_building_of_the_same_action_is_a_start_point_for_the_projection() {
    let mut st = red_alone(BLESSED);
    display(&mut st, CP_CHRONO, 2);
    st.innov_at[IN_SCHOOL] = 0;
    let p = &mut st.p[0];
    (p.sail, p.tools, p.coins, p.books) = (1, 3, 5, [5, 0, 0, 0]);
    act(&mut st, "innovation I15");
    assert_eq!(question(&st), (0, "neutral"));
    act(&mut st, "put D4");
    assert_eq!((question(&st), st.p[0].tools), ((0, "competency"), 0));
    act(&mut st, "competency C15");
    // around D2 as before, and C4 C5 D5 F4 F5 around D4
    same(offered(&st, "put"), "B3 C2 D1 E2 E3 C4 C5 D5 F4 F5", "places");
}

/// Tunnel and flight belong to Terraform and Build: they carry no projection.
#[test]
fn projections_do_not_go_through_tunnels_or_by_flight() {
    for (faction, palace) in [(MOLES, 0), (BLESSED, 9)] {
        let mut st = red_alone(faction);
        tile(&mut st, 0, RB_CHRONO);
        own(&mut st, 0, "I10", PALACE);
        (st.p[0].palace, st.p[0].palace_on) = (palace, palace > 0);
        (st.p[0].scholars, st.p[0].tools) = (3, 9);
        act(&mut st, "special m");
        same(offered(&st, "put"), "C2 D1 E2 E3 H9 H10 I9 I11", "places");
        assert_eq!(names(&st).len(), 9);
    }
}

/// 0.2 and case 21: the marker, +1 with C16, +1 with tile a in Phase II.
#[test]
fn sailing_value_is_marker_and_c16_and_tile_a() {
    let far = [
        "C2 D1 E2 E3",
        "B3 C4 D4",
        "A2 A3 F4",
        "B0 C1 D5 F5 G3",
        "A0 E7 G2 G5 H4",
        "C6 D7 E1 F0 F7 G6 H2 I4",
    ];
    for sail in 0..=3 {
        for c16 in 0..=1 {
            for a in 0..=1 {
                let mut st = red_alone(BLESSED);
                st.p[0].sail = sail;
                st.p[0].comps = c16 << CP_REACH;
                if a == 1 {
                    tile(&mut st, 0, RB_RIVER);
                }
                let s = sail as usize + c16 as usize + a;
                same(st.chrono_spots(0), &far[..=s].join(" "), &format!("places with S = {s}"));
                // outside Phase II tile a does nothing
                for phase in [PH_SETUP, PH_INCOME, PH_SCIENCE] {
                    st.phase = phase;
                    same(st.chrono_spots(0), &far[..=s - a].join(" "), &format!("places in phase {phase}"));
                }
            }
        }
    }
}

// ------------------------------------------ 9.3 while it lies on the map ----
/// Terraform and Build in every form.
#[test]
fn nobody_else_builds_or_terraforms_on_a_projection() {
    let mut st = red_alone(BLESSED);
    (st.p[0].tools, st.p[0].coins, st.p[0].books) = (30, 30, [3; 4]);
    st.p[0].bowl = [0, 0, 12];
    st.book_actions = [BA_SPADES as u8, BA_POWER as u8, BA_COINS as u8];
    // C2 needs 3 spades, D1 1, E2 2, E3 1
    for h in ["C2", "D1", "E2", "E3"] {
        assert!(!about(&st, h).is_empty());
        let mut st = st.clone();
        chrono(&mut st, 1, h);
        for start in ["", "power P5", "power P6", "book B6"] {
            let mut st = st.clone();
            if !start.is_empty() {
                act(&mut st, start);
            }
            while question(&st).1 == "pay book" {
                act(&mut st, "pay banking");
            }
            assert_eq!(about(&st, h), [""; 0], "after {start:?}");
            let free = ["C2", "D1", "E2", "E3"].into_iter().filter(|&x| x != h);
            free.for_each(|x| assert!(!about(&st, x).is_empty(), "{x} after {start:?}"));
        }
    }
}

/// B9, the Guild of Palace 16, the Lizards' Workshop and neutral buildings.
#[test]
fn nobody_else_puts_a_free_building_on_a_projection() {
    let mut st = red_alone(LIZARDS);
    st.p[0].tools = 9;
    // E2 and D5 are home terrain; E2 is in reach
    st.set_terrain(at("E2"), WASTELAND);
    chrono(&mut st, 1, "E2");
    chrono(&mut st, 1, "D5");
    chrono(&mut st, 1, "E3");
    let ask_for = |kind: u8, a: u8| {
        let mut st = st.clone();
        st.task(kind, 0, a, 0);
        st.settle();
        st
    };
    let b9 = ask_for(T_LIZBUILD, 1);
    assert_eq!(question(&b9), (0, "free workshop"));
    same(offered(&b9, "build"), "A5 C0 C9 C12 E10 F12 H4 H7 I2 I10", "B9");
    let guild = ask_for(T_PLACEGUILD, 0);
    same(offered(&guild, "put"), "A5 C0 C9 C12 E10 F12 H4 H7 I2 I10", "Palace 16");
    let neutral = ask_for(T_NEUTRAL, WORKSHOP as u8);
    same(offered(&neutral, "put"), "C2 D1", "neutral Workshop");
    // the Lizards have no home hex left in reach
    let lizards = ask_for(T_LIZBUILD, 0);
    assert_eq!(question(&lizards), (0, "main"));
}

/// Foreign projections can be jumped over, and a bridge may end there.
#[test]
fn a_foreign_projection_is_jumped_over_and_bridged() {
    let mut st = red_alone(MOLES);
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (9, 9, [0, 0, 6]);
    chrono(&mut st, 1, "D1");
    chrono(&mut st, 2, "C4");
    let mut dug = st.clone();
    act(&mut dug, "tunnel");
    // D0 lies behind D1 and only there; C4 itself is taken
    same(offered(&dug, "build"), "B3 C1 D0 D4 E1", "tunnel");
    act(&mut st, "power P1");
    act(&mut st, "bridge C4-D2");
    assert_eq!(st.p[0].bridges, 1);
}

/// The projection starts everything that needs reach, on other hexes. Spades of
/// every kind and buildings may use its own hex too.
#[test]
fn an_own_projection_is_a_start_point_for_everything() {
    let mut st = red_alone(BLESSED);
    chrono(&mut st, 0, "G3");
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (30, 30, [0, 0, 6]);
    // G3 touches G2 and H2; D2 touches C2 D1 E2 E3
    same(offered(&st, "build"), "C2 D1 E2 E3 G2 H2 G3", "Terraform and Build");
    let ask_for = |st: &State, kind: u8, a: u8, b: u8| {
        let mut st = st.clone();
        st.task(kind, 0, a, b);
        st.settle();
        st
    };
    same(offered(&ask_for(&st, T_CHRONO, 0, 0), "put"), "C2 D1 E2 E3 G2 H2", "next projection");
    same(offered(&ask_for(&st, T_NEUTRAL, TOWER as u8, 0), "put"), "C2 D1 E2 E3 G2 H2 G3", "neutral building");
    let mut science = st.clone();
    science.phase = PH_SCIENCE;
    let science = ask_for(&science, T_SPADES, 1, SP_NOBUY);
    same(offered(&science, "terraform") | offered(&science, "partial"), "C2 D1 E2 E3 G2 H2 G3", "science bonus");
    // bridges: E3-G3, F4-G3 and G3-H4 have an end at the projection
    act(&mut st, "power P1");
    let bridges: BTreeSet<String> = names(&st).into_iter().collect();
    let want = ["bridge C4-D2", "bridge E3-G3", "bridge F4-G3", "bridge G3-H4", "skip"];
    assert_eq!(bridges, want.into_iter().map(String::from).collect());
    // over its bridge it reaches the other end
    act(&mut st, "bridge F4-G3");
    same(offered(&st, "build"), "C2 D1 E2 E3 G2 H2 G3 F4", "over the bridge");
}

/// X6: tunnel and flight may start there.
#[test]
fn a_jump_may_start_at_an_own_projection() {
    // the only building is far away on I12; I10 and H10 lie two steps from it
    let mut st = table(&[(WASTELAND, MOLES), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    own(&mut st, 0, "I12", WORKSHOP);
    chrono(&mut st, 0, "D4");
    (st.p[0].tools, st.p[0].coins) = (30, 30);
    let mut dug = st.clone();
    act(&mut dug, "tunnel");
    let from_projection = hexes("B3 B4 B5 C6 D2 E3 F4 F5");
    let got = offered(&dug, "build");
    assert_eq!(list(from_projection & !got), "", "missing");
    act(&mut dug, "build D2");
    assert_eq!((dug.p[0].vp, dug.p[0].tools), (25, 28));
    // flight: one or two hexes in between
    (st.p[0].faction, st.p[0].scholars) = (BLESSED, 1);
    own(&mut st, 0, "I10", PALACE);
    (st.p[0].palace, st.p[0].palace_on) = (9, true);
    act(&mut st, "flight");
    let got = offered(&st, "build");
    assert_eq!(list(hexes("A3 A4 A5 B3 B4 B5 B6 C2 C6 D1 D2 D7 E2 E3 E7 F4 F5 G3 G5 G6") & !got), "", "missing");
    act(&mut st, "build G6");
    assert_eq!((st.p[0].vp, scholars(&st, 0)), (25, (0, 6, 1)));
}

/// X6: a projection next to the target does not forbid the jump, since only
/// own buildings do.
#[test]
fn a_projection_next_to_the_target_does_not_forbid_a_tunnel() {
    let mut st = red_alone(MOLES);
    chrono(&mut st, 0, "D4");
    (st.p[0].tools, st.p[0].coins) = (30, 30);
    act(&mut st, "tunnel");
    // C4 lies two steps from D2, touches no building, but the projection
    same(offered(&st, "build") & hexes("B3 C1 C4 D0 D4 E1"), "B3 C1 C4 D0 D4 E1", "tunnel from D2");
}

#[test]
fn a_projection_next_to_the_target_does_not_forbid_a_flight() {
    let mut st = red_alone(BLESSED);
    own(&mut st, 0, "I10", PALACE);
    (st.p[0].palace, st.p[0].palace_on, st.p[0].scholars) = (9, true, 1);
    chrono(&mut st, 0, "D4");
    (st.p[0].tools, st.p[0].coins) = (30, 30);
    act(&mut st, "flight");
    // C4, C5 and D5 touch the projection and lie two or three steps from D2
    same(offered(&st, "build") & hexes("C4 C5 D5"), "C4 C5 D5", "flight from D2");
}

/// Power and the cheap Guild ask for buildings.
#[test]
fn a_projection_gives_no_power_and_no_cheap_guild() {
    let mut st = table(&[(WASTELAND, BLESSED), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    own(&mut st, 0, "D2", WORKSHOP);
    own(&mut st, 1, "C4", WORKSHOP);
    chrono(&mut st, 0, "D4");
    chrono(&mut st, 1, "E3");
    for q in 0..2 {
        // exactly the cheap price, and no power to convert
        (st.p[q].tools, st.p[q].coins, st.p[q].bowl) = (2, 3, [6, 1, 0]);
        (st.p[q].scholars, st.p[q].comps) = (0, 0);
    }
    // Red's Workshop touches Gray's projection, Gray's Workshop touches Red's
    assert!(!can(&st, "guild D2"));
    let mut gray = st.clone();
    pass(&mut gray);
    assert_eq!(question(&gray), (1, "main"));
    assert!(!can(&gray, "guild C4"));
    // Red builds on E2 next to Gray's projection on E3; Gray builds on C5 next
    // to Red's on D4
    let mut red = st.clone();
    (red.p[0].tools, red.p[0].coins) = (9, 9);
    act(&mut red, "build E2");
    assert_eq!((question(&red), red.p[1].bowl), ((1, "main"), [6, 1, 0]));
    (gray.p[1].tools, gray.p[1].coins) = (10, 9);
    act(&mut gray, "build C5");
    assert_eq!((question(&gray), gray.p[0].bowl), ((2, "main"), [6, 1, 0]));
}

/// Two parts of a city on both sides of a projection stay two parts. The
/// Workshop on its hex joins them and founds the city.
#[test]
fn a_projection_links_no_city_until_something_is_built_on_it() {
    let mut st = red_alone(BLESSED);
    st.p[0].occ = 0;
    st.kinds = [0; KINDS];
    st.p[0].cnt = [0; 5];
    own(&mut st, 0, "C4", PALACE);
    own(&mut st, 0, "B4", GUILD);
    own(&mut st, 0, "D5", GUILD);
    own(&mut st, 0, "C6", WORKSHOP);
    chrono(&mut st, 0, "D4");
    assert_eq!(st.groups(0).len(), 2);
    assert_eq!(st.metropolis(0), 0);
    st.check_all_cities(0);
    assert_eq!(st.city, 0);
    (st.p[0].tools, st.p[0].coins) = (4, 2);
    act(&mut st, "build D4");
    assert_eq!(question(&st), (0, "city"));
    same(st.city, "B4 C4 C6 D4 D5", "city");
    assert_eq!(scholars(&st, 0), (1, 6, 0));
}

/// Census and Communications.
#[test]
fn a_projection_is_neither_a_building_nor_a_group() {
    let mut st = red_alone(BLESSED);
    for h in ["A5", "C12", "I2"] {
        chrono(&mut st, 0, h);
    }
    for h in ["H4", "E10", "I10"] {
        own(&mut st, 0, h, WORKSHOP);
    }
    st.round_tiles[1] = 9; // cities
    // four Workshops in four groups; with the projections it would be 7 and 7
    for (i, vp) in [(IN_CENSUS, 0), (IN_COMMS, 8), (IN_METROPOLIS, 0), (IN_CONSTITUTION, 4)] {
        let mut st = st.clone();
        st.take_innovation(0, i);
        assert_eq!(st.p[0].vp, 20 + vp, "{}", INNOV_NAMES[i]);
    }
}

/// X5: these two ask for an undeveloped hex.
#[test]
fn b9_and_palace_16_do_not_use_the_own_projection() {
    let mut st = red_alone(BLESSED);
    chrono(&mut st, 0, "D5");
    let home = "A5 C0 C9 C12 E10 F12 H4 H7 I2 I10";
    let mut b9 = st.clone();
    b9.book_actions = [BA_HOME as u8, 0, 1];
    b9.p[0].books = [2, 0, 0, 0];
    act(&mut b9, "book B9");
    same(offered(&b9, "build"), home, "B9");
    st.task(T_PLACEGUILD, 0, 0, 0);
    same(offered(&st, "put"), home, "Palace 16");
}

/// B9 is not offered if the only home hex left carries the own projection.
#[test]
fn b9_needs_a_hex_without_a_projection() {
    let mut st = red_alone(BLESSED);
    st.book_actions = [BA_HOME as u8, 0, 1];
    st.p[0].books = [2, 0, 0, 0];
    for x in Bits(st.terr[WASTELAND as usize] & !hexes("D2 D5")) {
        st.set_terrain(x, LAKE);
    }
    assert!(can(&st, "book B9"));
    chrono(&mut st, 0, "D5");
    assert!(!can(&st, "book B9"));
}

// ------------------------------------------- 9.4 building on the own hex ----
/// Every way to answer the questions of this turn.
fn outcomes(st: &State) -> Vec<State> {
    if matches!(st.top().kind, T_MAIN) || st.over() {
        return vec![st.clone()];
    }
    let mut legal = Vec::new();
    st.legal(&mut legal);
    let next = legal.iter().map(|&a| {
        let mut s = st.clone();
        s.apply(a as usize);
        s.check().unwrap();
        s
    });
    next.flat_map(|s| outcomes(&s)).collect()
}

/// Case 22: 3 tools for the spade, then 1 tool and 2 coins. The scholar on the
/// tile cannot help to pay, and comes to the hand afterwards. The spade alone
/// is possible too, for its 3 tools.
#[test]
fn a_workshop_on_the_own_projection_is_paid_in_full() {
    let mut st = red_alone(BLESSED);
    chrono(&mut st, 0, "D4");
    for (tools, coins, want) in [
        (2, 20, &[][..]),
        (3, 2, &["terraform D4"]),
        (4, 1, &["terraform D4"]),
        (4, 2, &["build D4", "terraform D4"]),
        (20, 20, &["build D4", "terraform D4"]),
    ] {
        (st.p[0].tools, st.p[0].coins) = (tools, coins);
        assert_eq!(about(&st, "D4"), want, "{tools} tools, {coins} coins");
    }
    (st.p[0].tools, st.p[0].coins) = (4, 2);
    act(&mut st, "build D4");
    let p = &st.p[0];
    assert_eq!((p.tools, p.coins, p.vp, p.cnt[WORKSHOP]), (0, 0, 20, 2));
    assert_eq!((st.terrain_at(at("D4")), st.kind_at(at("D4"))), (WASTELAND, Some(WORKSHOP)));
    assert_eq!((scholars(&st, 0), st.projections_left()), ((1, 6, 0), 9));
    assert!(st.p[0].occ >> at("D4") & 1 == 1);
    // now it is an ordinary Workshop
    (st.p[0].tools, st.p[0].coins) = (2, 6);
    assert!(can(&st, "guild D4"));
}

/// Every terrain with every number of free spades: the build in full, with the
/// missing spades bought, or the land alone, all the way home or a part of it.
/// Without a Workshop the projection stays, and its scholar with it.
#[test]
fn a_projection_hex_may_be_terraformed_without_a_workshop() {
    // the land as it is, and after each spade
    let lands: [(&str, &[u8]); 4] = [
        ("C2", &[SWAMP, PLAINS, DESERT, WASTELAND]),
        ("E2", &[PLAINS, DESERT, WASTELAND]),
        ("E3", &[DESERT, WASTELAND]),
        ("D5", &[WASTELAND]),
    ];
    for (h, land) in lands {
        let d = land.len() as i16 - 1;
        for (start, free, power, books) in [("", 0, 0, 0), ("power P5", 1, 4, 0), ("power P6", 2, 6, 0), ("book B6", 3, 0, 3)] {
            let spades = 3 * (d - free).max(0);
            let need = spades + 1;
            for (tools, coins, ok) in [
                (need, 2, true),
                (need + 20, 20, true),
                (need - 1, 20, false),
                (need, 1, false),
                (need - 2, 20, false),
                (2.min(need - 2), 20, false),
            ] {
                if tools < 0 {
                    continue;
                }
                let mut st = red_alone(BLESSED);
                chrono(&mut st, 0, h);
                st.book_actions = [BA_SPADES as u8, 0, 1];
                let p = &mut st.p[0];
                // no power or book is left that could become a tool or a coin
                (p.tools, p.coins, p.books, p.bowl) = (tools, coins, [books, 0, 0, 0], [0, 0, power]);
                if !start.is_empty() {
                    act(&mut st, start);
                }
                let [build, full, part] = ["build", "terraform", "partial"].map(|what| format!("{what} {h}"));
                let mut want = Vec::new();
                if ok {
                    want.push(&build);
                }
                if d > 0 && tools >= spades {
                    want.push(&full);
                }
                // all free spades go in, or one or two are bought
                if d > free && (free > 0 || d > 1 && tools >= 3) {
                    want.push(&part);
                }
                let what = format!("{h} after {start:?} with {tools} tools, {coins} coins");
                assert_eq!(about(&st, h).iter().collect::<Vec<_>>(), want, "{what}");
                let alone = |st: &State, spades: usize, paid: i16| {
                    assert_eq!((st.terrain_at(at(h)), st.kind_at(at(h))), (land[spades], None), "{what}");
                    assert_eq!((st.p[0].tools, st.p[0].coins, st.p[0].vp), (tools - paid, coins, 20), "{what}");
                    assert_eq!((scholars(st, 0), st.p[0].chrono), ((0, 6, 1), bit(at(h))), "{what}");
                    assert_eq!(question(st), (0, "main"), "{what}");
                };
                if want.contains(&&full) {
                    let mut st = st.clone();
                    act(&mut st, &full);
                    if question(&st).1 == "spades" {
                        assert_eq!(about(&st, h), [""; 0]);
                        act(&mut st, "skip");
                    }
                    alone(&st, d as usize, spades);
                    // a later Workshop needs no spade
                    (st.p[0].tools, st.p[0].coins) = (1, 2);
                    assert_eq!(about(&st, h), [&build[..]]);
                }
                if want.contains(&&part) {
                    let mut st = st.clone();
                    act(&mut st, &part);
                    assert_eq!(question(&st).1 == "spades", free == 0 && d == 3 && tools >= 6, "{what}");
                    if question(&st).1 == "spades" {
                        assert_eq!(names(&st), [&part[..], "skip"]);
                        let mut two = st.clone();
                        act(&mut two, &part);
                        alone(&two, 2, 6);
                        act(&mut st, "skip");
                    }
                    alone(&st, free.max(1) as usize, if free > 0 { 0 } else { 3 });
                }
                if ok {
                    act(&mut st, &build);
                    if question(&st).1 == "spades" {
                        assert_eq!(about(&st, h), [""; 0]);
                        act(&mut st, "skip");
                    }
                    assert_eq!((st.p[0].tools, st.p[0].coins), (tools - need, coins - 2));
                    assert_eq!((scholars(&st, 0), st.kind_at(at(h))), ((1, 6, 0), Some(WORKSHOP)));
                    assert_eq!(question(&st), (0, "main"));
                }
            }
        }
    }
}

/// Goblins get their coins for the spade in time for the Workshop.
#[test]
fn goblins_pay_the_workshop_on_the_projection_with_the_coins_of_its_spade() {
    let mut st = red_alone(GOBLINS);
    chrono(&mut st, 0, "D4");
    chrono(&mut st, 0, "D5");
    (st.p[0].tools, st.p[0].coins) = (2, 0);
    assert_eq!(about(&st, "D5"), [""; 0]); // no spade, no coins
    (st.p[0].tools, st.p[0].coins) = (4, 0);
    act(&mut st, "build D4");
    assert_eq!((st.p[0].tools, st.p[0].coins, st.p[0].scholars), (0, 0, 1));
}

/// Spare free spades go to other hexes in reach, which the projection still
/// extends. The land under it may be changed without the one Workshop.
#[test]
fn spare_spades_of_a_build_on_the_projection_go_elsewhere() {
    let mut st = red_alone(BLESSED);
    (st.p[0].sail, st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (1, 1, 2, [0, 0, 6]);
    chrono(&mut st, 0, "D4");
    act(&mut st, "power P6");
    let mut a = st.clone();
    act(&mut a, "build D4");
    assert_eq!(question(&a), (0, "spades"));
    same(offered(&a, "terraform"), "D1 E3 C4 F5", "one spade");
    same(offered(&a, "partial"), "B3 C2 E2 C5 F4", "two or three spades");
    assert_eq!((offered(&a, "build"), about(&a, "D4")), (0, vec![]));
    act(&mut a, "terraform F5");
    assert_eq!((question(&a), a.p[0].tools, a.p[0].coins, scholars(&a, 0)), ((0, "main"), 0, 0, (1, 6, 0)));
    assert_eq!((a.terrain_at(at("F5")), a.kind_at(at("F5"))), (WASTELAND, None));
    // whatever the order of the answers: without a Workshop the projection stays, on any land
    let (mut both, mut alone) = (0, [0; 2]);
    for s in outcomes(&st) {
        let (kind, terrain) = (s.kind_at(at("D4")), s.terrain_at(at("D4")));
        assert_eq!(s.p[0].chrono, if kind.is_some() { 0 } else { bit(at("D4")) });
        assert!(terrain == WASTELAND && matches!(kind, None | Some(WORKSHOP)) || terrain == DESERT && kind.is_none());
        assert!(s.p[0].cnt[WORKSHOP] <= 2);
        both += (kind.is_some() && s.terrain_at(at("E3")) == WASTELAND) as u32;
        if kind.is_none() && terrain == WASTELAND {
            alone[s.p[0].cnt[WORKSHOP] as usize - 1] += 1; // the Workshop elsewhere or nowhere
        }
    }
    assert!(both > 0 && alone[0] > 0 && alone[1] > 0, "{both} {alone:?}");
}

#[test]
fn one_action_builds_on_one_projection_only() {
    let mut st = red_alone(BLESSED);
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (20, 20, [0, 0, 6]);
    chrono(&mut st, 0, "D4");
    chrono(&mut st, 0, "E3");
    act(&mut st, "power P6");
    act(&mut st, "build E3");
    // the spare spade may go under the other one, but no second Workshop
    assert_eq!(about(&st, "D4"), ["terraform D4"]);
    let mut dug = st.clone();
    act(&mut dug, "terraform D4");
    assert_eq!((question(&dug), scholars(&dug, 0)), ((0, "main"), (1, 5, 1)));
    assert_eq!((dug.terrain_at(at("D4")), dug.kind_at(at("D4"))), (WASTELAND, None));
    act(&mut st, "skip");
    assert_eq!(scholars(&st, 0), (1, 5, 1));
    act(&mut st, "build D4");
    assert_eq!(scholars(&st, 0), (2, 5, 0));
}

/// No Workshop left on the display: the land can change, and that is all.
#[test]
fn a_projection_hex_is_only_terraformed_if_no_workshop_is_left() {
    let mut st = red_alone(BLESSED);
    for h in ["A5", "C0", "C9", "C12", "E10", "F12", "H4", "H7"] {
        own(&mut st, 0, h, WORKSHOP);
    }
    assert_eq!(st.p[0].cnt[WORKSHOP], SUPPLY[WORKSHOP]);
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (20, 20, [0, 0, 6]);
    chrono(&mut st, 0, "D4");
    assert_eq!(about(&st, "D4"), ["terraform D4"]);
    act(&mut st, "power P6");
    assert_eq!(about(&st, "D4"), ["terraform D4"]);
    act(&mut st, "terraform D4");
    act(&mut st, "skip"); // the second spade
    assert_eq!((question(&st), st.p[0].tools, st.p[0].coins, scholars(&st, 0)), ((0, "main"), 20, 20, (0, 6, 1)));
    assert_eq!((st.terrain_at(at("D4")), st.kind_at(at("D4"))), (WASTELAND, None));
    assert_eq!(about(&st, "D4"), [""; 0]);
}

/// X10: nothing else reaches the hexes, the owner builds and terraforms all the same.
#[test]
fn the_own_projection_stays_in_reach() {
    let mut st = red_alone(BLESSED);
    chrono(&mut st, 0, "A2"); // Lake, 3 spades; once two river hexes away
    chrono(&mut st, 0, "I11"); // Desert
    (st.p[0].tools, st.p[0].coins) = (10, 2);
    assert_eq!(about(&st, "A2"), ["build A2", "terraform A2", "partial A2"]);
    assert_eq!(about(&st, "I11"), ["build I11", "terraform I11"]);
    st.task(T_NEUTRAL, 0, GUILD as u8, 0);
    same(offered(&st, "put") & hexes("A2 I11"), "A2 I11", "neutral");
}

/// X7. An older projection can be built on in the same action.
#[test]
fn aristocrats_do_not_build_on_the_projection_of_this_turn() {
    let mut st = red_alone(ARISTOCRATS);
    st.swap_building(0, at("D2"), WORKSHOP, SCHOOL);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[SCHOOL]) = (0, 1);
    display(&mut st, CP_CHRONO, 2);
    chrono(&mut st, 0, "E3");
    (st.p[0].sail, st.p[0].tools, st.p[0].coins) = (1, 5, 10);
    act(&mut st, "university D2");
    act(&mut st, "competency C15");
    act(&mut st, "put D4");
    assert_eq!(question(&st), (0, "spades"));
    assert_eq!(st.p[0].tools, 2);
    assert_eq!(about(&st, "D4"), [""; 0]);
    assert_eq!(about(&st, "E3"), ["build E3", "terraform E3"]);
    // the new one is a start point already
    assert!(can(&st, "build D5") && can(&st, "build C4") && can(&st, "build F5"));
    act(&mut st, "build D5");
    assert_eq!((question(&st), st.p[0].tools, st.p[0].coins), ((0, "main"), 1, 0));
    (st.p[0].tools, st.p[0].coins) = (4, 2);
    assert_eq!(about(&st, "D4"), ["build D4", "terraform D4"]);
}

/// The next turn is enough, also if nobody else moves in between.
#[test]
fn the_next_turn_may_build_on_a_new_projection() {
    let mut st = red_alone(BLESSED);
    tile(&mut st, 0, RB_CHRONO);
    (st.p[0].tools, st.p[0].coins) = (4, 2);
    act(&mut st, "special m");
    act(&mut st, "put E3");
    assert_eq!(about(&st, "E3"), ["build E3", "terraform E3"]);
}

/// Neutral buildings: only tools buy the missing spades, nothing else is paid.
#[test]
fn every_neutral_building_may_stand_on_the_own_projection() {
    for (i, kind) in [
        (IN_WORKSHOP, WORKSHOP),
        (IN_GUILD, GUILD),
        (IN_SCHOOL, SCHOOL),
        (IN_UNIVERSITY, UNIVERSITY),
        (IN_PALACE, PALACE),
        (IN_MONUMENT, MONUMENT),
    ] {
        let mut st = red_alone(BLESSED);
        chrono(&mut st, 0, "D4");
        st.innov_at[i] = 0;
        let p = &mut st.p[0];
        (p.tools, p.coins, p.books) = (3, 5, [5, 0, 0, 0]);
        let mut poor = st.clone();
        act(&mut st, &format!("innovation I{}", i + 1));
        assert_eq!(question(&st), (0, "neutral"));
        same(offered(&st, "put"), "D1 E3 D4 C4 D5", "at most one spade, in reach");
        act(&mut st, "put D4");
        assert_eq!((st.kind_at(at("D4")), st.neutral), (Some(kind), bit(at("D4"))));
        assert_eq!((st.p[0].tools, st.p[0].coins, scholars(&st, 0)), (0, 0, (1, 6, 0)));
        assert_eq!((st.terrain_at(at("D4")), st.projections_left()), (WASTELAND, 9));
        poor.p[0].tools = 2;
        act(&mut poor, &format!("innovation I{}", i + 1));
        same(offered(&poor, "put"), "D5", "no spade");
    }
    // the Tower of C11
    let mut st = red_alone(BLESSED);
    st.swap_building(0, at("D2"), WORKSHOP, GUILD);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[GUILD]) = (0, 1);
    display(&mut st, CP_TOWER, 2);
    chrono(&mut st, 0, "D4");
    (st.p[0].tools, st.p[0].coins) = (6, 5);
    act(&mut st, "school D2");
    act(&mut st, "competency C11");
    act(&mut st, "put D4");
    assert_eq!((st.kind_at(at("D4")), scholars(&st, 0)), (Some(TOWER), (1, 6, 0)));
}

/// Points, coins and power offers are those of the same build on empty land.
#[test]
fn the_build_on_a_projection_differs_only_by_its_scholar() {
    // two neighbours of Gray with power 3, one of Blue
    let mut base = table(&[(WASTELAND, BLESSED), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    own(&mut base, 0, "D2", WORKSHOP);
    own(&mut base, 1, "C4", GUILD);
    own(&mut base, 1, "C5", WORKSHOP);
    own(&mut base, 2, "D5", WORKSHOP);
    (base.p[1].bowl, base.p[2].bowl) = ([5, 7, 0], [5, 7, 0]);
    let p = &mut base.p[0];
    (p.sail, p.tools, p.coins, p.bowl) = (1, 9, 9, [0, 0, 6]);
    let variants: [(&str, i16, fn(&mut State)); 7] = [
        ("nothing", 0, |_| {}),
        ("Navigators", 2, |st| st.p[0].faction = NAVIGATORS),
        ("Workshop round", 2, |st| st.round_tiles[1] = 0),
        ("spade round", 2, |st| st.round_tiles[1] = 7),
        ("bonus tile a", 2, |st| tile(st, 0, RB_RIVER)),
        ("Goblins", 0, |st| st.p[0].faction = GOBLINS),
        ("Palace 12", 2, |st| {
            own(st, 0, "I10", PALACE);
            (st.p[0].palace, st.p[0].palace_on) = (12, true);
        }),
    ];
    for (name, vp, change) in variants {
        for start in ["", "power P5"] {
            let mut plain = base.clone();
            change(&mut plain);
            let mut marked = plain.clone();
            chrono(&mut marked, 0, "D4");
            for st in [&mut plain, &mut marked] {
                if !start.is_empty() {
                    act(st, start);
                }
                act(st, "build D4");
                assert_eq!(question(st), (1, "power"), "{name}");
            }
            assert_eq!(marked.top(), plain.top(), "{name}");
            assert_eq!(marked.pending_power().collect::<Vec<_>>(), plain.pending_power().collect::<Vec<_>>());
            assert_eq!(marked.p[0].vp, 20 + vp, "{name}");
            assert_eq!((marked.p[0].scholars, plain.p[0].scholars), (1, 0));
            marked.p[0].scholars = 0;
            for q in 0..3 {
                assert_eq!(format!("{:?}", marked.p[q]), format!("{:?}", plain.p[q]), "{name}, seat {q}");
            }
        }
    }
}

/// C10 pays for it at the border.
#[test]
fn a_border_workshop_on_the_projection_scores() {
    let mut st = red_alone(BLESSED);
    chrono(&mut st, 0, "I11");
    st.p[0].comps = 1 << CP_BORDER;
    (st.p[0].tools, st.p[0].coins) = (4, 2);
    act(&mut st, "build I11");
    assert_eq!(st.p[0].vp, 23);
}

/// Nine projections on the map: a Workshop on one of them frees it.
#[test]
fn a_projection_built_over_can_be_placed_again() {
    let mut st = red_alone(BLESSED);
    tile(&mut st, 0, RB_CHRONO);
    for h in ["I4", "I5", "I6", "I7", "I8"] {
        chrono(&mut st, 1, h);
    }
    for h in ["A8", "A9", "A10"] {
        chrono(&mut st, 2, h);
    }
    chrono(&mut st, 0, "D5");
    (st.p[0].tools, st.p[0].coins) = (1, 2);
    assert!(!can(&st, "special m"));
    act(&mut st, "build D5");
    act(&mut st, "special m");
    act(&mut st, "put D4");
    assert_eq!(scholars(&st, 0), (1, 5, 1));
}

/// A tunnel may lead to the own projection if that touches no own building.
#[test]
fn a_tunnel_may_end_on_the_own_projection() {
    let mut st = red_alone(MOLES);
    chrono(&mut st, 0, "D4");
    (st.p[0].tools, st.p[0].coins) = (5, 2);
    act(&mut st, "tunnel");
    assert_eq!(about(&st, "D4"), ["build D4", "terraform D4"]);
    let mut land = st.clone();
    act(&mut land, "terraform D4");
    assert_eq!((land.p[0].vp, land.p[0].tools, scholars(&land, 0)), (25, 1, (0, 6, 1)));
    act(&mut st, "build D4");
    assert_eq!((st.p[0].vp, st.p[0].tools, scholars(&st, 0)), (25, 0, (1, 6, 0)));
    // one that touches the Workshop is no target
    let mut st = red_alone(MOLES);
    chrono(&mut st, 0, "E3");
    (st.p[0].tools, st.p[0].coins) = (20, 20);
    act(&mut st, "tunnel");
    assert_eq!(about(&st, "E3"), [""; 0]);
}

/// Q17 asks for exactly one hex between the target and a start point. An own
/// projection is no start point for a tunnel to itself.
#[test]
fn a_projection_far_from_everything_is_no_target_of_a_tunnel() {
    let mut st = red_alone(MOLES);
    chrono(&mut st, 0, "I11");
    (st.p[0].tools, st.p[0].coins) = (20, 20);
    assert_eq!(about(&st, "I11"), ["build I11", "terraform I11"]);
    act(&mut st, "tunnel");
    assert_eq!(about(&st, "I11"), [""; 0]);
}

#[test]
fn a_projection_far_from_everything_is_no_target_of_a_flight() {
    let mut st = red_alone(BLESSED);
    st.swap_building(0, at("D2"), WORKSHOP, PALACE);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[PALACE]) = (0, 1);
    (st.p[0].palace, st.p[0].palace_on, st.p[0].scholars) = (9, true, 1);
    chrono(&mut st, 0, "I11");
    (st.p[0].tools, st.p[0].coins) = (20, 20);
    act(&mut st, "flight");
    assert_eq!(about(&st, "I11"), [""; 0]);
}

/// 11.3: their free Workshop may stand on the own projection.
#[test]
fn the_free_workshop_of_the_lizards_may_stand_on_the_own_projection() {
    let mut st = red_alone(LIZARDS);
    chrono(&mut st, 0, "D5"); // home terrain
    st.lizard_bonus(0);
    st.settle();
    let all = outcomes(&st);
    let done: Vec<_> = all.iter().filter(|s| s.kind_at(at("D5")) == Some(WORKSHOP)).collect();
    assert!(!done.is_empty());
    for s in &done {
        assert_eq!((s.p[0].tools, s.p[0].coins, scholars(s, 0)), (0, 0, (1, 6, 0)));
    }
}

/// 11.3: also if the free spade of the bonus finishes the hex. It may change
/// the land alone, too: then the projection stays.
#[test]
fn the_spade_of_the_lizards_may_finish_the_projection_for_their_workshop() {
    let mut st = red_alone(LIZARDS);
    chrono(&mut st, 0, "D4"); // one spade away
    st.lizard_bonus(0);
    st.settle();
    assert_eq!((question(&st), about(&st, "D4")), ((0, "spades"), vec!["build D4".into(), "terraform D4".into()]));
    // D5 beside it is home terrain: the Workshop may come there before the spade
    same(offered(&st, "build"), "D4 D5", "Workshop");
    let mut first = st.clone();
    act(&mut first, "build D5");
    assert_eq!((question(&first), about(&first, "D4")), ((0, "spades"), vec!["terraform D4".into()]));
    let all = outcomes(&st);
    let touched: Vec<_> = all.iter().filter(|s| s.terrain_at(at("D4")) != DESERT).collect();
    for s in &touched {
        let left = if s.kind_at(at("D4")) == Some(WORKSHOP) { (1, 6, 0) } else { (0, 6, 1) };
        assert_eq!((s.p[0].tools, s.p[0].coins, scholars(s, 0)), (0, 0, left));
        assert_eq!(s.terrain_at(at("D4")), WASTELAND);
    }
    // the one free Workshop stands on it, beside it or nowhere
    let places: BTreeSet<String> = touched.iter().map(|s| list(s.p[0].occ)).collect();
    assert_eq!(places.into_iter().collect::<Vec<_>>(), ["D2", "D2 D4", "D2 D5"], "{} ways to use the bonus", all.len());
}

// ------------------------------------------------- 9.5 end of the game ----
/// Case 23, and what the table gets for it.
#[test]
fn the_final_scoring_links_through_projections_and_takes_five_points_for_each() {
    for (marked, area, vp) in [(true, 2, 20 + 18 - 5), (false, 1, 20 + 12)] {
        let mut st = red_alone(BLESSED);
        st.round = 6;
        st.p[0].sail = 1;
        st.p[0].coins = 4; // a scholar of the hand would make it five
        own(&mut st, 0, "D5", WORKSHOP);
        own(&mut st, 1, "I5", WORKSHOP);
        own(&mut st, 2, "I7", WORKSHOP);
        if marked {
            chrono(&mut st, 0, "D4");
        }
        assert_eq!(st.area(0), area);
        pass(&mut st);
        assert!(st.over());
        assert_eq!(st.p[0].vp, vp);
    }
}

/// X24: the five points are taken in full, also below 0.
#[test]
fn projections_cost_points_below_zero() {
    let mut st = red_alone(BLESSED);
    st.round = 6;
    st.p[0].vp = 1;
    own(&mut st, 1, "I5", WORKSHOP);
    own(&mut st, 2, "I7", WORKSHOP);
    for h in ["A2", "A3", "A4", "A6", "A8", "A9"] {
        chrono(&mut st, 0, h);
    }
    pass(&mut st);
    assert_eq!(st.p[0].vp, 1 + 12 - 30);
}

/// Two players: the hidden area of the neutral side takes part as always.
#[test]
fn projections_in_the_final_scoring_of_two() {
    let mut st = table(&[(WASTELAND, BLESSED), (MOUNTAIN, FELINES)]);
    passed(&mut st, 1);
    st.round = 6;
    st.area_tile = 12;
    st.p[0].sail = 1;
    st.ghost = [0; 4];
    own(&mut st, 0, "D2", WORKSHOP);
    own(&mut st, 0, "D5", WORKSHOP);
    own(&mut st, 1, "I5", WORKSHOP);
    chrono(&mut st, 0, "D4");
    pass(&mut st);
    // the neutral side is first with 12, Red second with 2, Gray third with 1
    assert_eq!((st.p[0].vp, st.p[1].vp), (20 + 12 - 5, 20 + 6));
}

/// X12 and 0.2: every kind of link, always for good and never by tile a.
#[test]
fn projections_link_the_final_area_in_every_way() {
    struct Case {
        what: &'static str,
        own: &'static str,
        chrono: &'static str,
        want: u8,
        change: fn(&mut State),
    }
    fn bridged(st: &mut State) {
        let x = at("C4");
        let d = (0..BRIDGE_DIRS).find(|&d| bridge_target(x, d) == Some(at("D2"))).unwrap();
        st.add_bridge(0, x, d);
    }
    fn flying(st: &mut State) {
        (st.p[0].palace, st.p[0].palace_on) = (9, true);
    }
    let cases = [
        Case { what: "touching", own: "D5", chrono: "D4", want: 1, change: |_| {} },
        Case { what: "one river hex", own: "D5", chrono: "D4", want: 2, change: |st| st.p[0].sail = 1 },
        Case { what: "one river hex with C16", own: "D5", chrono: "D4", want: 2, change: |st| st.p[0].comps = 1 << CP_REACH },
        Case { what: "tile a", own: "D5", chrono: "D4", want: 1, change: |st| tile(st, 0, RB_RIVER) },
        Case { what: "own bridge", own: "C5", chrono: "C4", want: 2, change: bridged },
        Case { what: "no bridge", own: "C5", chrono: "C4", want: 1, change: |_| {} },
        Case { what: "tunnel", own: "D5", chrono: "D4", want: 2, change: |st| st.p[0].faction = MOLES },
        Case { what: "flight", own: "D7", chrono: "D5", want: 2, change: flying },
        Case { what: "too far for a flight", own: "D7", chrono: "E3", want: 1, change: flying },
        Case { what: "too far without", own: "D7", chrono: "D5", want: 1, change: |_| {} },
        Case { what: "two projections", own: "F5", chrono: "E3 F4", want: 2, change: |st| st.p[0].sail = 1 },
        Case { what: "the first of them", own: "F5", chrono: "E3", want: 1, change: |st| st.p[0].sail = 1 },
        Case { what: "the second", own: "F5", chrono: "F4", want: 1, change: |st| st.p[0].sail = 1 },
        Case { what: "projections do not count", own: "", chrono: "D1 E2 E3 C2", want: 1, change: |_| {} },
    ];
    for c in cases {
        let mut st = red_alone(BLESSED);
        for h in c.own.split_whitespace() {
            own(&mut st, 0, h, WORKSHOP);
        }
        for h in c.chrono.split_whitespace() {
            chrono(&mut st, 0, h);
        }
        (c.change)(&mut st);
        st.check().unwrap();
        assert_eq!(st.area(0), c.want, "{}", c.what);
    }
    // a projection of somebody else is no link
    let mut st = red_alone(BLESSED);
    st.p[0].sail = 1;
    own(&mut st, 0, "D5", WORKSHOP);
    chrono(&mut st, 1, "D4");
    assert_eq!(st.area(0), 1);
}

/// 11.5 and X19: a bridge that only touches a projection.
#[test]
fn a_bridge_from_a_projection_counts_for_k_but_not_for_steel() {
    let mut st = red_alone(BLESSED);
    st.round_tiles[1] = 9;
    tile(&mut st, 0, RB_BRIDGES);
    chrono(&mut st, 0, "G3");
    st.p[0].bowl = [0, 0, 3];
    act(&mut st, "power P1");
    act(&mut st, "bridge F4-G3");
    let mut steel = st.clone();
    steel.take_innovation(0, IN_STEEL);
    assert_eq!(steel.p[0].vp, 20);
    own(&mut steel, 0, "G3", WORKSHOP); // a building takes its place
    steel.take_innovation(0, IN_STEEL);
    assert_eq!(steel.p[0].vp, 28);
    let mut guards = st.clone();
    guards.p[0].faction = RIVER_GUARDS;
    assert_eq!(guards.income_of(0).1, st.income_of(0).1 + 1);
    pass(&mut st);
    assert_eq!(st.p[0].vp, 23);
}

/// Every granted Terraform and Build may use the hex.
#[test]
fn granted_spades_build_on_the_own_projection() {
    let ready = |change: fn(&mut State)| {
        let mut st = red_alone(BLESSED);
        chrono(&mut st, 0, "D4");
        (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (10, 20, [0, 0, 6]);
        change(&mut st);
        st
    };
    fn palace(st: &mut State, no: u8) {
        own(st, 0, "I10", PALACE);
        (st.p[0].palace, st.p[0].palace_on) = (no, true);
    }
    fn school(st: &mut State, c: usize) {
        st.swap_building(0, at("D2"), WORKSHOP, GUILD);
        (st.p[0].cnt[WORKSHOP], st.p[0].cnt[GUILD]) = (0, 1);
        display(st, c, 2);
    }
    let cases: [(&str, fn(&mut State)); 6] = [
        ("power P5", |_| {}),
        ("power P6", |_| {}),
        ("special e", |st| tile(st, 0, RB_SPADE)),
        ("special palace 2", |st| palace(st, 2)),
        ("special I1", |st| (st.p[0].innov, st.p[0].n_innov) = (1 << IN_DEUS, 1)),
        ("school D2,competency C5", |st| school(st, CP_SPADES)),
    ];
    for (path, change) in cases {
        let mut st = ready(change);
        path.split(',').for_each(|a| act(&mut st, a));
        assert_eq!(question(&st), (0, "spades"), "{path}");
        assert_eq!(about(&st, "D4"), ["build D4", "terraform D4"], "{path}");
        let mut land = st.clone();
        act(&mut land, "terraform D4");
        assert_eq!((land.terrain_at(at("D4")), land.kind_at(at("D4"))), (WASTELAND, None), "{path}");
        assert_eq!((land.p[0].tools, scholars(&land, 0).2), (st.p[0].tools, 1), "{path}");
        act(&mut st, "build D4");
        if question(&st).1 == "spades" {
            act(&mut st, "skip"); // the second one
        }
        assert_eq!(st.kind_at(at("D4")), Some(WORKSHOP), "{path}");
        assert_eq!(st.p[0].scholars, 1, "{path}");
    }
    // city tile with 2 spades; Palace 15, whose bridges may start there too
    let mut st = ready(|_| {});
    st.p[0].keys += 1;
    st.take_city(0, CT_SPADES, 0);
    st.settle();
    assert_eq!((question(&st).1, about(&st, "D4")), ("spades", vec!["build D4".into(), "terraform D4".into()]));
    for first in ["first", "second"] {
        let mut st = ready(|st| palace(st, 15));
        st.palace_effect(0);
        st.settle();
        act(&mut st, first);
        let ends = outcomes(&st);
        assert!(ends.iter().any(|s| s.kind_at(at("D4")) == Some(WORKSHOP)), "Workshop, {first}");
        assert!(ends.iter().any(|s| s.terrain_at(at("D4")) == WASTELAND && s.p[0].chrono != 0), "land alone, {first}");
        let e3 = (at("D4") as u8, at("E3") as u8);
        assert!(ends.iter().any(|s| s.bridge[..s.n_bridge as usize].contains(&e3)), "bridge D4-E3, {first}");
    }
}

/// The land bridges of the Moles may start at a projection.
#[test]
fn the_bridge_of_the_moles_may_start_at_a_projection() {
    let mut st = red_alone(MOLES);
    chrono(&mut st, 0, "I10");
    st.p[0].tools = 1;
    act(&mut st, "moles bridge");
    // both cross the edge between two land hexes; G10 straight above is river
    let from: Vec<String> = names(&st).into_iter().filter(|n| n.contains("I10")).collect();
    assert_eq!(from, ["bridge H8-I10", "bridge H11-I10"]);
    assert!(names(&st).iter().any(|n| n.contains("D2")));
}

/// A city over a river hex (Palace 14) counts buildings only.
#[test]
fn projections_do_not_help_a_river_city() {
    let mut st = red_alone(BLESSED);
    st.swap_building(0, at("D2"), WORKSHOP, PALACE);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[PALACE]) = (0, 1);
    (st.p[0].palace, st.p[0].palace_on) = (14, true);
    own(&mut st, 0, "C4", GUILD);
    own(&mut st, 0, "E3", GUILD);
    // around D3: value 7 with three buildings
    chrono(&mut st, 0, "D4");
    assert_eq!(st.river_city(0, at("D3")), 0);
    st.leave_projection(0, at("D4"));
    own(&mut st, 0, "D4", WORKSHOP);
    same(st.river_city(0, at("D3")), "D2 C4 E3 D4", "with the fourth");
}

// --------------------------------------------------- 10 the Lock Breaker ----
/// Red can use this special action if its space is open.
fn with_special(s: usize) -> State {
    let mut st = red_alone(BLESSED);
    own(&mut st, 0, "I10", PALACE);
    own(&mut st, 0, "E10", SCHOOL);
    own(&mut st, 0, "H7", GUILD);
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (9, 9, [6, 2, 1]);
    let bonus = [(S_BONUS_SPADE, RB_SPADE), (S_BONUS_BRIDGE, RB_BRIDGE), (S_BONUS_LEVEL, RB_LEVEL), (S_BONUS_CHRONO, RB_CHRONO)];
    if let Some(&(_, b)) = bonus.iter().find(|x| x.0 == s) {
        tile(&mut st, 0, b);
    }
    let palace = [
        (S_PAL_TOOLS, 1),
        (S_PAL_SPADES, 2),
        (S_PAL_DOWN, 3),
        (S_PAL_GUILD, 4),
        (S_PAL_LEVELS, 6),
        (S_PAL_BOOK, 13),
    ];
    let p = &mut st.p[0];
    if let Some(&(_, no)) = palace.iter().find(|x| x.0 == s) {
        (p.palace, p.palace_on) = (no, true);
    }
    match s {
        S_DEUS => (p.innov, p.n_innov) = (1 << IN_DEUS, 1),
        S_PROF => (p.innov, p.n_innov) = (1 << IN_PROF, 1),
        S_COMP_POWER => p.comps = 1 << CP_POWER,
        S_GUILDS => p.comps = 1 << CP_GUILDS,
        S_PHILO => p.faction = PHILOSOPHERS,
        S_PSYCH => p.faction = PSYCHICS,
        _ => {}
    }
    st.check().unwrap();
    st
}

/// 10.4: each own space, with the same effect as before, and marked again.
#[test]
fn a_lock_breaker_opens_every_own_special_action() {
    let all: Vec<usize> = (0..NSPECIAL).filter(|&s| s != S_MOLE_BRIDGE).collect();
    assert_eq!(all.len(), 16); // 2 factions, 2 competencies, 4 bonus tiles, 6 Palaces, 2 innovations
    for s in all {
        let name = SPECIAL_IDS[s];
        let mut open = with_special(s);
        assert!(can(&open, name), "{name}");
        let mut used = open.clone();
        used.p[0].used = 1 << s;
        assert!(!can(&used, name), "{name} is used");
        used.p[0].locks = 1;
        // an open space costs no Lock Breaker
        open.p[0].locks = 1;
        act(&mut used, name);
        act(&mut open, name);
        assert_eq!((used.p[0].locks, open.p[0].locks), (0, 1), "{name}");
        assert_eq!(used.p[0].used, 1 << s, "{name}");
        open.p[0].locks = 0;
        assert_eq!(format!("{:?}", used.p[0]), format!("{:?}", open.p[0]), "{name}");
        assert_eq!((used.top(), names(&used)), (open.top(), names(&open)), "{name}");
    }
}

/// Spaces of somebody else stay closed.
#[test]
fn a_lock_breaker_opens_no_special_action_of_others() {
    let mut st = red_alone(BLESSED);
    st.p[0].locks = 2;
    st.p[0].used = u32::MAX;
    for q in 1..3 {
        (st.p[q].innov, st.p[q].n_innov) = (1 << IN_DEUS | 1 << IN_PROF, 2);
        st.p[q].comps = 1 << CP_POWER | 1 << CP_GUILDS;
        st.p[q].used = u32::MAX;
    }
    tile(&mut st, 1, RB_CHRONO);
    tile(&mut st, 2, RB_LEVEL);
    assert_eq!(names(&st).into_iter().filter(|n| n.starts_with("special")).count(), 0);
}

#[test]
fn a_lock_breaker_opens_every_public_space() {
    let mut open = red_alone(BLESSED);
    own(&mut open, 0, "H7", GUILD);
    (open.p[0].tools, open.p[0].coins, open.p[0].bowl) = (9, 9, [0, 0, 8]);
    open.p[0].books = [2, 1, 0, 1];
    for k in 0..6 {
        let name = format!("power P{}", k + 1);
        opened_like_new(&open, &name, |st| st.used_power = 1 << k);
    }
    for k in 0..XBOOKACT {
        open.book_actions = [0, 1, 2].map(|i| ((k + i) % XBOOKACT) as u8);
        let name = format!("book B{}", BOOK_IDS[k]);
        opened_like_new(&open, &name, |st| st.used_book = 1 << k);
    }
}

/// The space `name` works after `cover` with a Lock Breaker as it did before.
#[track_caller]
fn opened_like_new(st: &State, name: &str, cover: impl Fn(&mut State)) {
    let mut open = st.clone();
    open.p[0].locks = 1;
    let mut used = open.clone();
    cover(&mut used);
    let marks = (used.used_power, used.used_book);
    let mut poor = used.clone();
    poor.p[0].locks = 0;
    assert!(!can(&poor, name), "{name} is used");
    act(&mut open, name);
    act(&mut used, name);
    assert_eq!((used.p[0].locks, open.p[0].locks), (0, 1), "{name}");
    open.p[0].locks = 0;
    assert_eq!(format!("{:?}", used.p[0]), format!("{:?}", open.p[0]), "{name}");
    assert_eq!((used.top(), names(&used)), (open.top(), names(&open)), "{name}");
    assert_eq!((used.used_power, used.used_book), marks, "{name} is covered again");
    assert_eq!((open.used_power, open.used_book), marks, "{name}");
}

/// Case 19, with everybody's turn around it.
#[test]
fn a_space_covered_by_an_opponent_is_opened_paid_and_covered_again() {
    let mut st = table(&[(WASTELAND, BLESSED), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    for q in 0..3 {
        st.p[q].bowl = [0, 0, 8];
        st.p[q].scholars = 3;
    }
    st.p[0].locks = 1;
    act(&mut st, "scholar banking 1");
    act(&mut st, "power P3");
    assert_eq!((question(&st), can(&st, "power P3")), ((2, "main"), false));
    act(&mut st, "scholar banking 1");
    act(&mut st, "power P3");
    let p = &st.p[0];
    assert_eq!((p.locks, p.tools, p.bowl, p.vp), (0, 2, [4, 0, 4], 20));
    assert_eq!(st.locks_left(), 9);
    for q in [1, 2, 0] {
        assert_eq!((question(&st), can(&st, "power P3")), ((q, "main"), false));
        act(&mut st, "scholar law 1");
    }
}

/// 10.2: one in a turn, the next one in the next turn.
#[test]
fn one_lock_breaker_in_a_turn() {
    let mut st = red_alone(PSYCHICS);
    st.p[0].used = 1 << S_PSYCH;
    st.p[0].locks = 2;
    st.used_power = 1 << PA_TOOLS;
    act(&mut st, "special psychics");
    assert_eq!((st.p[0].locks, st.p[0].bowl), (1, [0; 3]));
    st.p[0].bowl = [0, 0, 8];
    assert!(!can(&st, "power P3") && can(&st, "power P4"));
    act(&mut st, "power P4");
    assert!(can(&st, "power P3") && can(&st, "power P4"));
    act(&mut st, "power P3");
    assert_eq!(st.p[0].locks, 0);
}

/// X15.
#[test]
fn no_lock_breaker_between_the_two_actions_of_the_psychics() {
    let mut st = red_alone(PSYCHICS);
    (st.p[0].locks, st.p[0].bowl, st.p[0].books) = (1, [5, 3, 4], [3; 4]);
    st.used_power = 0b111;
    st.used_book = 1 << st.book_actions[0] | 1 << st.book_actions[1];
    assert!(can(&st, "power P1"));
    act(&mut st, "special psychics");
    let left: Vec<_> = names(&st).into_iter().filter(|n| n.starts_with("power") || n.starts_with("book")).collect();
    assert!(!left.contains(&"power P1".into()) && left.contains(&"power P4".into()), "{left:?}");
    assert_eq!(left.iter().filter(|n| n.starts_with("book")).count(), 1);
}

/// Conversions and burning come before it.
#[test]
fn conversions_do_not_use_up_the_chance_for_a_lock_breaker() {
    let mut st = red_alone(BLESSED);
    st.used_power = 1 << PA_COINS;
    (st.p[0].locks, st.p[0].bowl, st.p[0].scholars, st.p[0].tools) = (1, [0, 8, 0], 1, 1);
    act(&mut st, "convert scholar tool");
    act(&mut st, "convert tool coin");
    act(&mut st, "power P4"); // burns four
    let p = &st.p[0];
    assert_eq!((p.locks, p.coins, p.bowl), (0, 8, [4, 0, 0]));
}

/// 10.2, no. 5: whatever the action brings comes again.
#[test]
fn an_opened_space_pays_illusionists_and_mechas_again() {
    let mut st = red_alone(ILLUSIONISTS);
    (st.p[0].locks, st.p[0].bowl) = (1, [0, 0, 6]);
    act(&mut st, "power P3");
    assert_eq!((st.p[0].vp, st.p[0].tools, st.p[0].bowl), (21, 2, [3, 0, 3]));
    act(&mut st, "power P3");
    assert_eq!((st.p[0].vp, st.p[0].tools, st.p[0].bowl, st.p[0].locks), (22, 4, [6, 0, 0], 0));

    let mut st = red_alone(MECHAS);
    st.book_actions = [BA_COINS as u8, 0, 1];
    (st.p[0].locks, st.p[0].books) = (1, [4, 0, 0, 0]);
    for (vp, coins, law) in [(23, 6, 1), (26, 12, 2)] {
        act(&mut st, "book B5");
        while question(&st) == (0, "pay book") {
            act(&mut st, "pay banking");
        }
        assert_eq!(question(&st), (0, "levels in one"));
        act(&mut st, "level law");
        assert_eq!((st.p[0].vp, st.p[0].coins, st.p[0].sci[LAW]), (vp, coins, law));
    }
    assert_eq!((st.p[0].locks, st.p[0].books), (0, [0; 4]));
}

/// The bridge of the Moles and an Annex have no mark.
#[test]
fn actions_without_a_mark_need_no_lock_breaker() {
    let mut st = red_alone(MOLES);
    (st.p[0].locks, st.p[0].tools) = (1, 5);
    for bridge in ["bridge C4-D2", "bridge E2-F2"] {
        act(&mut st, "moles bridge");
        let what = if can(&st, bridge) { bridge.to_string() } else { names(&st)[0].clone() };
        act(&mut st, &what);
    }
    st.p[0].annex = 1;
    act(&mut st, "annex D2");
    assert_eq!((st.p[0].locks, st.p[0].used, st.p[0].bridges), (1, 0, 2));
}

/// Nine for the whole table; a spent one goes back, and with none left only
/// the rest of a tile is gained.
#[test]
fn nine_lock_breakers_and_no_more() {
    let mut st = red_alone(LIBELLAS);
    (st.p[0].locks, st.p[1].locks, st.p[2].locks) = (1, 5, 3);
    st.swap_building(0, at("D2"), WORKSHOP, GUILD);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[GUILD]) = (0, 1);
    own(&mut st, 0, "H7", GUILD);
    st.p[0].libella = 0b0011;
    display(&mut st, CP_LOCK, 5); // law: 1 level and 2 books
    display(&mut st, CP_ONCE, 1);
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (6, 10, [0, 0, 4]);
    st.used_power = 1 << PA_TOOLS;
    let mut free = st.clone();

    // C13 and the tile LT1 with an empty supply
    act(&mut st, "school D2");
    act(&mut st, "competency C13");
    while question(&st).1 != "main" {
        let what = names(&st).remove(0); // LT1, and a book of banking
        act(&mut st, &what);
    }
    let p = &st.p[0];
    assert_eq!((p.locks, p.tools, p.books, p.sci[LAW]), (1, 4, [1, 3, 0, 0], 2));
    assert_eq!((p.libella, st.locks_left()), (0b0010, 0));

    // spending one makes room for one of the two
    act(&mut free, "power P3");
    assert_eq!((free.p[0].locks, free.locks_left()), (0, 1));
    act(&mut free, "school D2");
    act(&mut free, "competency C13");
    while question(&free).1 != "main" {
        let what = names(&free).remove(0);
        act(&mut free, &what);
    }
    assert_eq!((free.p[0].locks, free.p[0].tools, free.locks_left()), (1, 6, 0));

    // CT8: points and key stay
    let mut city = red_alone(BLESSED);
    (city.p[1].locks, city.p[2].locks) = (5, 4);
    city.task(T_CITY, 0, 0, 0);
    act(&mut city, "city CT8");
    let p = &city.p[0];
    assert_eq!((p.locks, p.vp, p.keys, p.city_count()), (0, 26, 1, 1));
}

/// C13, CT8, LT1 and the income tile give one each while there are some.
#[test]
fn every_source_gives_one_lock_breaker() {
    let mut st = red_alone(LIBELLAS);
    st.p[0].libella = 0b0001;
    st.take_competency(0, CP_LOCK);
    assert_eq!(st.p[0].locks, 1);
    st.take_libella(0, 0);
    assert_eq!((st.p[0].locks, st.p[0].tools), (2, 1));
    st.take_city(0, CT_LOCK, 0);
    assert_eq!((st.p[0].locks, st.p[0].vp), (3, 26));
    let mut st = red_alone(FUTURISTS);
    st.p[0].future = [2, 0, 1];
    st.phase = PH_INCOME;
    st.future_income(0);
    assert_eq!((st.p[0].locks, st.locks_left()), (1, 8));
}

/// 10.3 and X24: gained by the city tile of a river city, before the action.
#[test]
fn a_lock_breaker_of_a_river_city_waits_for_the_next_turn() {
    let mut st = red_alone(BLESSED);
    st.swap_building(0, at("D2"), WORKSHOP, PALACE);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[PALACE]) = (0, 1);
    (st.p[0].palace, st.p[0].palace_on) = (14, true);
    own(&mut st, 0, "C4", GUILD);
    own(&mut st, 0, "E3", WORKSHOP);
    own(&mut st, 0, "D4", WORKSHOP);
    st.used_power = 1 << PA_TOOLS;
    st.p[0].bowl = [0, 0, 11];
    act(&mut st, "river city D3");
    act(&mut st, "city CT8");
    assert_eq!((question(&st), st.p[0].locks, st.p[0].vp), ((0, "main"), 1, 26));
    assert!(can(&st, "power P4"));
    let now = can(&st, "power P3");
    act(&mut st, "power P4");
    assert!(can(&st, "power P3"), "in the next turn");
    assert!(!now, "in the same turn");
}

// ------------------------ projections that arise inside something else ----
/// Futurists on Wasteland whose 30-point tile shows its projection.
fn futurists(vp: i16) -> State {
    let mut st = table(&[(WASTELAND, FUTURISTS), (MOUNTAIN, FELINES), (LAKE, OMAR)]);
    own(&mut st, 0, "D2", WORKSHOP);
    (st.p[0].vp, st.p[0].profit) = (vp, [1, NONE]);
    st
}

/// The open bonus tiles.
fn open_tiles(st: &mut State, b: [u8; 3]) {
    st.bonus = b.iter().fold(0, |m, &b| m | 1 << b);
    st.check().unwrap();
}

/// 0.2: tile a counts until the player has passed. 11.2 and X24: the pass
/// effects come first, then the tile changes hands.
#[test]
fn a_projection_won_by_a_pass_effect_is_placed_with_the_old_bonus_tile() {
    let mut st = futurists(29);
    tile(&mut st, 0, RB_RIVER);
    (st.p[0].comps, st.p[0].sci) = (1 << CP_LOWEST, [1; 4]); // C12: 1 VP
    pass(&mut st);
    assert_eq!((question(&st), st.p[0].vp), ((0, "projection"), 30));
    same(offered(&st, "put"), "C2 D1 E2 E3 B3 C4 D4", "places with S = 1");
}

#[test]
fn a_projection_won_by_a_pass_effect_does_not_use_the_new_bonus_tile() {
    let mut st = futurists(29);
    open_tiles(&mut st, [RB_RIVER, RB_CHRONO, RB_SPADE]);
    (st.p[0].comps, st.p[0].sci) = (1 << CP_LOWEST, [1; 4]);
    act(&mut st, "pass a");
    assert_eq!((question(&st), st.p[0].vp), ((0, "projection"), 30));
    same(offered(&st, "put"), "C2 D1 E2 E3", "places with S = 0");
}

/// In the last round nobody takes a tile: the old one still counts.
#[test]
fn a_projection_won_by_the_last_pass_uses_tile_a() {
    let mut st = futurists(29);
    st.round = 6;
    tile(&mut st, 0, RB_RIVER);
    (st.p[0].comps, st.p[0].sci) = (1 << CP_LOWEST, [1; 4]);
    pass(&mut st);
    same(offered(&st, "put"), "C2 D1 E2 E3 B3 C4 D4", "places with S = 1");
    act(&mut st, "put D4");
    assert_eq!(question(&st).0, 1);
    assert_eq!((scholars(&st, 0), st.p[0].vp), ((0, 6, 1), 30));
}

/// Futurists at 28 points in a round that pays 2 points for a spade, with the
/// two free spades of P6 and the goods for one Workshop. Sailing 1.
fn futurists_with_two_spades() -> State {
    let mut st = futurists(28);
    st.round_tiles[1] = 7;
    let p = &mut st.p[0];
    (p.sail, p.tools, p.coins, p.bowl) = (1, 1, 2, [0, 0, 6]);
    act(&mut st, "power P6");
    st
}

/// 2.3, last point: reach is measured before the action (Q1).
#[test]
fn a_projection_won_inside_an_action_adds_no_reach_to_it() {
    let st = futurists_with_two_spades();
    let all = outcomes(&st);
    assert!(all.iter().any(|s| s.p[0].chrono != 0));
    for s in all {
        let changed = Bits(st.m().land).filter(|&x| s.terrain_at(x) != st.terrain_at(x)).fold(0, |m, x| m | bit(x));
        // what D2 reaches over one river hex
        let far = changed & !hexes("B3 C2 C4 D1 D4 E2 E3");
        assert_eq!(list(far), "", "spades with a projection on [{}]", list(s.p[0].chrono));
    }
}

/// The same place: a hex whose Workshop is already chosen counts as built. A
/// projection there would come back at once, with a scholar for nothing.
#[test]
fn a_projection_won_inside_an_action_does_not_go_on_its_workshop() {
    let mut st = futurists_with_two_spades();
    act(&mut st, "build E3");
    for s in outcomes(&st) {
        assert_eq!(s.p[0].scholars, 0, "a free scholar, and projections on [{}]", list(s.p[0].chrono));
    }
}

/// The same place and 9.2, no. 2: the Workshop chosen before is a start point.
#[test]
fn a_projection_won_inside_an_action_may_stand_next_to_its_workshop() {
    let mut st = futurists_with_two_spades();
    act(&mut st, "build C4");
    let all = outcomes(&st);
    assert!(all.iter().all(|s| s.kind_at(at("C4")) == Some(WORKSHOP)));
    // B4 touches C4, and D2 does not reach it
    assert!(all.iter().any(|s| s.p[0].chrono == bit(at("B4"))), "no way to place it on B4");
}

/// With points in a river city the projection stands before the action: it is
/// a start point for the action, but its own hex has to wait.
#[test]
fn a_projection_won_before_the_action_reaches_but_is_not_built_on() {
    let mut st = futurists(24);
    st.swap_building(0, at("D2"), WORKSHOP, PALACE);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[PALACE]) = (0, 1);
    (st.p[0].palace, st.p[0].palace_on) = (14, true);
    for h in ["C4", "E3"] {
        own(&mut st, 0, h, GUILD);
    }
    own(&mut st, 0, "D4", WORKSHOP);
    (st.p[0].tools, st.p[0].coins) = (30, 30);
    act(&mut st, "river city D3");
    act(&mut st, "city CT8");
    assert_eq!((question(&st), st.p[0].vp), ((0, "projection"), 30));
    act(&mut st, "put C5");
    assert_eq!(question(&st), (0, "main"));
    assert_eq!(about(&st, "C5"), [""; 0]);
    assert!(can(&st, "build C6") && can(&st, "build B5"), "in reach of C5");
    act(&mut st, "build C6");
    pass(&mut st.clone());
    while question(&st).0 != 0 {
        pass(&mut st);
    }
    assert!(can(&st, "build C5"));
}

/// Points of the income: the projection is placed in Phase I, without tile a,
/// and can be built on in the next turn.
#[test]
fn a_projection_won_in_the_income_phase() {
    let mut st = futurists(28);
    tile(&mut st, 0, RB_RIVER);
    st.p[0].comps = 1 << CP_VP_COINS; // 3 VP and 2 coins
    st.round = 2;
    for q in 0..3 {
        passed(&mut st, q);
    }
    st.sp = 0;
    st.push(Task { kind: T_FLOW, a: F_NEXT_ROUND, ..Default::default() });
    st.settle();
    assert_eq!((question(&st), st.phase, st.p[0].vp), ((0, "projection"), PH_INCOME, 31));
    same(offered(&st, "put"), "C2 D1 E2 E3", "places with S = 0");
    act(&mut st, "put E3");
    while question(&st) != (0, "main") {
        let what = names(&st).remove(0);
        act(&mut st, &what);
    }
    (st.p[0].tools, st.p[0].coins) = (4, 2);
    assert_eq!((st.round, about(&st, "E3")), (3, vec!["build E3".into(), "terraform E3".into()]));
    // tile a works from now on
    assert!(can(&st, "partial C4") || can(&st, "terraform C4"));
}

// --------------------------------------------- 11.1 scholars of the supply ----
/// Case 20.
#[test]
fn scholars_on_projections_are_missing_in_the_supply() {
    let mut st = red_alone(BLESSED);
    (st.p[0].scholars, st.p[0].deployed) = (2, 3);
    chrono(&mut st, 0, "D4");
    st.p[0].gain_scholars(2);
    assert_eq!(scholars(&st, 0), (3, 0, 1));
}

/// Every source of 11.1, with one scholar in the supply and with none.
#[test]
fn every_gain_of_scholars_stops_at_the_supply() {
    fn palace(st: &mut State, no: u8) {
        own(st, 0, "I10", PALACE);
        (st.p[0].palace, st.p[0].palace_on) = (no, true);
    }
    fn round_end(st: &mut State, tile: u8, disc: usize) {
        st.round_tiles[1] = tile;
        st.p[0].sci[disc] = 6; // twice the step
        for q in 0..3 {
            st.next_order[q] = q as u8;
        }
        st.n_passed = 3;
        st.sp = 0;
        st.push(Task { kind: T_FLOW, a: F_SCIENCE, ..Default::default() });
        st.flow(F_SCIENCE, 0);
    }
    type Source = (&'static str, u8, fn(&mut State));
    let sources: [Source; 14] = [
        ("P2", 1, |st| {
            st.p[0].bowl = [0, 0, 3];
            act(st, "power P2");
        }),
        ("B7", 1, |st| st.book_effect(0, BA_SCHOLAR)),
        ("I3", 1, |st| {
            (st.p[0].innov, st.p[0].n_innov) = (1 << IN_PROF, 1);
            act(st, "special I3");
            assert_eq!(st.p[0].vp, 23);
        }),
        ("I11", 1, |st| st.take_innovation(0, IN_STEAM)),
        ("CT7", 1, |st| {
            st.take_city(0, CT_SCHOLAR, 0);
            assert_eq!(st.p[0].vp, 28);
        }),
        ("LT3", 1, |st| st.take_libella(0, 2)),
        ("Schools", 2, |st| {
            own(st, 0, "E10", SCHOOL);
            own(st, 0, "H7", UNIVERSITY);
            st.income(0);
        }),
        ("tile b", 1, |st| {
            tile(st, 0, RB_SEND);
            st.income(0);
        }),
        ("Palace 9", 1, |st| {
            palace(st, 9);
            st.income(0);
        }),
        ("Palace 18", 1, |st| {
            palace(st, 18);
            st.income(0);
        }),
        ("Palace 20", 1, |st| {
            palace(st, 20);
            st.palace_effect(0);
        }),
        ("RS1", 2, |st| round_end(st, 0, LAW)),
        ("RS11", 2, |st| round_end(st, 10, ENGINEERING)),
        ("power", 1, |st| {
            st.p[0].bowl = [0, 0, 5];
            if can(st, "convert power scholar") {
                act(st, "convert power scholar");
            }
        }),
    ];
    for (name, gain, source) in sources {
        // hand 0; the science display and two projections hold the others
        for (deployed, left) in [(0, 5), (4, 1), (5, 0)] {
            let mut st = red_alone(BLESSED);
            st.p[0].faction = OMAR;
            st.p[2].faction = BLESSED;
            chrono(&mut st, 0, "I4");
            chrono(&mut st, 0, "I6");
            st.p[0].deployed = deployed;
            source(&mut st);
            let got = gain.min(left);
            assert_eq!(scholars(&st, 0), (got, left - got, 2), "{name} with {left} in the supply");
        }
    }
}

/// The scholar of a flight and one sent to the display come from the hand, a
/// scholar turned into a tool goes back to the supply.
#[test]
fn scholars_leave_the_hand_not_the_projection() {
    let mut st = red_alone(BLESSED);
    chrono(&mut st, 0, "D4");
    assert!(!can(&st, "convert scholar tool") && !can(&st, "scholar law 1"));
    st.p[0].scholars = 1;
    act(&mut st, "scholar law 3");
    assert_eq!(scholars(&st, 0), (0, 5, 1));
}

// ------------------------------------------------------- setup, 1.4 and 2.3 ----
/// Seats with these displays, factions and bonus tiles at the start of a
/// Standard game.
fn begin(seats: &[(u8, u8, u8)]) -> State {
    let n = seats.len();
    let cfg = Config { players: n as u8, draft: DRAFT_STANDARD, map: 0, exp: 1 };
    let mut s = Setup::random(cfg, &mut Rng::new(4));
    let fill = |mine: Vec<u8>, all: usize, len: usize| -> Vec<u8> {
        let rest: Vec<u8> = (0..all as u8).filter(|x| !mine.contains(x)).collect();
        mine.into_iter().chain(rest).take(len).collect()
    };
    s.colors = fill(seats.iter().map(|x| x.0).collect(), 7, 7);
    s.factions = fill(seats.iter().map(|x| x.1).collect(), XFACTIONS, 7);
    s.bonus = fill(seats.iter().map(|x| x.2).collect(), XBONUS, 10);
    let mut st = State::from_setup(&s);
    for k in (0..n).rev() {
        assert_eq!((st.to_move(), st.phase), (k, PH_DRAFT));
        st.apply(A_COLOR + s.colors[k] as usize);
    }
    for (q, &(home, faction, bonus)) in seats.iter().enumerate() {
        assert_eq!((st.p[q].home, st.p[q].faction, st.p[q].bonus), (home, faction, bonus));
    }
    st
}

/// Answers `all`, each written as "seat question: answer".
#[track_caller]
fn script(st: &mut State, all: &[&str]) {
    for line in all {
        let (left, answer) = line.split_once(": ").unwrap();
        let (q, what) = left.split_once(' ').unwrap();
        assert_eq!(question(st), (q.parse().unwrap(), what), "before {answer}");
        act(st, answer);
    }
}

const LAYOUT: [&str; 4] =
    ["0 future income: future tools", "0 future income: future books", "0 profit side: second", "0 profit side: second"];

/// After all start buildings, Omar's Tower and the University of the Monks
/// included, and before the competency of the Monks. Lake sails over one hex.
#[test]
fn the_projection_of_the_setup_comes_after_every_building() {
    let mut st = begin(&[(LAKE, FUTURISTS, RB_COINS), (MOUNTAIN, OMAR, RB_POWER), (SWAMP, MONKS, RB_BIG)]);
    script(&mut st, &LAYOUT);
    script(
        &mut st,
        &[
            "0 place: workshop F4",
            "1 place: workshop C4",
            "1 place: workshop B0",
            "0 place: workshop A2",
            "1 place: tower F5",
            "2 place: university G3",
        ],
    );
    assert_eq!(question(&st), (0, "projection"));
    // from F4 and A2 over one river hex, without B0, F5 and G3
    same(offered(&st, "put"), "A0 A3 B3 C1 C2 D4 D5 E3 G5 H4", "places");
    assert!(can(&st, "skip"));
    act(&mut st, "put C2");
    assert_eq!((scholars(&st, 0), st.projections_left()), ((0, 6, 1), 8));
    assert_eq!(question(&st), (2, "competency"));
    // in the first turn it is an old one
    while st.phase != PH_ACTION {
        let what = names(&st).remove(0);
        act(&mut st, &what);
    }
    assert_eq!((question(&st), st.round), ((0, "main"), 1));
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (4, 2, [12, 0, 0]);
    assert_eq!(about(&st, "C2"), ["build C2", "terraform C2"]);
}

/// A projection of C15 for the Monks: at once, in reach of the University,
/// not on the one of the Futurists.
#[test]
fn the_monks_place_a_projection_of_c15_in_the_setup() {
    let mut st = begin(&[(LAKE, FUTURISTS, RB_COINS), (MOUNTAIN, FELINES, RB_POWER), (SWAMP, MONKS, RB_RIVER)]);
    display(&mut st, CP_CHRONO, 2);
    script(&mut st, &LAYOUT);
    script(
        &mut st,
        &[
            "0 place: workshop H2",
            "1 place: workshop F5",
            "1 place: workshop B0",
            "0 place: workshop A2",
            "2 place: university G3",
            "0 projection: put G2",
        ],
    );
    act(&mut st, "competency C15");
    // G2 and H2 are taken, and tile a does nothing yet: no hex is left. The
    // setup is over, so round 1 has paid 1 tool on top of 3 + 1.
    assert_eq!((question(&st), st.round, st.p[2].chrono), ((0, "main"), 1, 0));
    assert_eq!((st.p[2].tools, st.p[2].bowl), (5, [0, 9, 3]));

    let mut st = begin(&[(LAKE, FUTURISTS, RB_COINS), (MOUNTAIN, FELINES, RB_POWER), (SWAMP, MONKS, RB_RIVER)]);
    display(&mut st, CP_CHRONO, 2);
    script(&mut st, &LAYOUT);
    script(
        &mut st,
        &[
            "0 place: workshop F4",
            "1 place: workshop F5",
            "1 place: workshop B0",
            "0 place: workshop A2",
            "2 place: university G3",
            "0 projection: skip",
            "2 competency: competency C15",
        ],
    );
    assert_eq!(question(&st), (2, "projection"));
    same(offered(&st, "put"), "G2 H2", "places");
    act(&mut st, "put H2");
    // in the hand: the one of Swamp, and the income of the University in round 1
    assert_eq!((question(&st), st.round), ((0, "main"), 1));
    assert_eq!((scholars(&st, 2), scholars(&st, 0)), ((2, 4, 1), (0, 7, 0)));
}

/// The setup spade of a Desert player may start at the projection, but does
/// not go on it.
#[test]
fn the_desert_spade_starts_at_the_projection_of_the_setup() {
    let mut st = begin(&[(DESERT, FUTURISTS, RB_COINS), (MOUNTAIN, FELINES, RB_POWER), (LAKE, OMAR, RB_BIG)]);
    script(&mut st, &LAYOUT);
    script(
        &mut st,
        &[
            "0 place: workshop D4",
            "1 place: workshop I9",
            "2 place: workshop I7",
            "2 place: workshop H9",
            "1 place: workshop I1",
            "0 place: workshop I4",
            "2 place: tower G0",
        ],
    );
    same(offered(&st, "put"), "C4 C5 D5 H4 I5", "places");
    act(&mut st, "put C5");
    assert_eq!(question(&st), (0, "spades"));
    same(offered(&st, "terraform") | offered(&st, "partial"), "C4 D5 H4 I5 B4 B5 C6", "spade");
    assert!(names(&st).iter().all(|n| !n.starts_with("build")));
}

/// Tile a does nothing in the setup; C16 does.
#[test]
fn sailing_in_the_setup() {
    let mut st = begin(&[(MOUNTAIN, FUTURISTS, RB_RIVER), (DESERT, INVENTORS, RB_POWER), (LAKE, OMAR, RB_BIG)]);
    display(&mut st, CP_REACH, 2);
    script(&mut st, &LAYOUT);
    script(
        &mut st,
        &[
            "0 place: workshop F5",
            "1 place: workshop D4",
            "2 place: workshop I7",
            "2 place: workshop H9",
            "1 place: workshop I4",
            "0 place: workshop B0",
            "2 place: tower G0",
        ],
    );
    same(offered(&st, "put"), "F4 G5 G6 A0 C0 C1", "places");
    script(&mut st, &["0 projection: put F4", "1 competency: competency C16"]);
    assert_eq!(question(&st), (1, "spades"));
    let all = offered(&st, "terraform") | offered(&st, "partial");
    // over D3: D2, and E3 that is Desert already; F4 holds a projection, F5 a Workshop
    same(all & hexes("C4 C5 D5 D2 E3 F4 F5"), "C4 C5 D5 D2", "one river hex from D4");
}

/// 1.4: C15 of the Inventors comes after the projection of the Futurists.
#[test]
fn the_inventors_place_theirs_later() {
    let mut st = begin(&[(PLAINS, INVENTORS, RB_COINS), (MOUNTAIN, FUTURISTS, RB_POWER), (LAKE, OMAR, RB_BIG)]);
    display(&mut st, CP_CHRONO, 2);
    LAYOUT.iter().for_each(|x| script(&mut st, &[&x.replacen('0', "1", 1)]));
    script(
        &mut st,
        &[
            "0 place: workshop C5",
            "1 place: workshop C4",
            "2 place: workshop I7",
            "2 place: workshop H9",
            "1 place: workshop I1",
            "0 place: workshop G2",
            "2 place: tower G0",
            "1 projection: put D4",
            "0 competency: competency C15",
        ],
    );
    assert_eq!(question(&st), (0, "projection"));
    same(offered(&st, "put"), "B4 B5 C6 D5 H1 H2 G3", "places");
}

/// Case 3, the Lock Breaker.
#[test]
fn the_mechas_start_with_one_of_the_nine_lock_breakers() {
    let mut st = begin(&[(FOREST, MECHAS, RB_COINS), (MOUNTAIN, OMAR, RB_POWER)]);
    assert_eq!((st.p[0].locks, st.p[1].locks, st.locks_left()), (1, 0, 8));
    while st.phase != PH_ACTION {
        let what = names(&st).remove(0);
        act(&mut st, &what);
    }
    // it is there for the first turn
    st.used_power = 1 << PA_TOOLS;
    st.p[0].bowl = [0, 0, 4];
    act(&mut st, "power P3");
    assert_eq!((st.p[0].locks, st.locks_left()), (0, 9));
}

// -------------------------------- 11.2: Libellas who gain a competency ----
/// Libellas with a Guild on D2 who can afford its School. C15 lies in the law
/// column with 1 level and 2 books; `own` are the tiles they have left.
fn libellas(own_tiles: u8) -> State {
    let mut st = red_alone(LIBELLAS);
    st.swap_building(0, at("D2"), WORKSHOP, GUILD);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[GUILD]) = (0, 1);
    display(&mut st, CP_CHRONO, 5);
    (st.p[0].tools, st.p[0].coins, st.p[0].libella) = (3, 5, own_tiles);
    st
}

/// The player chooses what comes first, the projection or the bridge of LT4,
/// so the bridge can start at the new projection, and the other way round.
#[test]
fn libellas_may_place_the_projection_before_their_bridge() {
    let mut st = libellas(0b1000);
    act(&mut st, "school D2");
    act(&mut st, "competency C15");
    let all = outcomes(&st);
    let has = |s: &State, a: &str, b: &str| s.bridge[..s.n_bridge as usize].contains(&(at(a) as u8, at(b) as u8));
    // first the bridge C4-D2, then a projection behind it on C4
    assert!(all.iter().any(|s| has(s, "C4", "D2") && s.p[0].chrono == bit(at("C4"))));
    // first a projection on E3, then a bridge from there
    assert!(all.iter().any(|s| has(s, "E3", "G3") && s.p[0].chrono == bit(at("E3"))), "bridge E3-G3");
}

/// With one scholar in the supply he goes on the projection or to the hand.
#[test]
fn libellas_choose_who_gets_the_last_scholar() {
    let mut st = libellas(0b0100);
    st.p[0].scholars = 6;
    act(&mut st, "school D2");
    act(&mut st, "competency C15");
    let all = outcomes(&st);
    assert!(all.iter().any(|s| scholars(s, 0) == (7, 0, 0)), "in the hand");
    assert!(all.iter().any(|s| scholars(s, 0) == (6, 0, 1)), "on a projection");
}

/// The levels of the competency are gained before anything happens on the
/// map, so their key is asked for first. Here the question waits below the
/// bridge of LT4; that founds a city whose levels pass 7 with a key of their
/// own, and then the old question takes a second key for a step that is done.
#[test]
fn libellas_pay_one_key_for_one_step_over_seven() {
    let mut st = libellas(0b1000);
    display(&mut st, CP_CITY, 5); // C9 instead
    own(&mut st, 0, "C4", GUILD);
    own(&mut st, 0, "B4", WORKSHOP);
    own(&mut st, 0, "B3", GUILD);
    st.p[0].sci = [0, 7, 0, 0];
    (st.p[0].keys, st.p[0].cities[CT_TOOLS], st.city_left[CT_TOOLS]) = (1, 1, 2);
    st.check().unwrap();
    act(&mut st, "school D2");
    act(&mut st, "competency C9");
    // yes to every key, the bridge between both parts, and the city tile CT5
    while question(&st) != (0, "main") {
        let all = names(&st);
        let wish = ["yes", "libella L4", "bridge C4-D2", "city CT5"];
        let what = wish.iter().find(|w| all.iter().any(|n| n == *w)).map_or(all[0].clone(), |w| w.to_string());
        st.apply(code(&st, &what));
    }
    // 7 + 2 for the competency + 1 for the city tile
    assert_eq!((st.p[0].sci[LAW], st.p[0].keys, st.p[0].city_count()), (10, 1, 2));
    st.check().unwrap();
}

// ------------------- the rules of 9 and 10 once more, in random games ----
/// Hexes next to `x`; the odd rows lie half a hex to the right.
fn next_to(x: usize) -> impl Iterator<Item = usize> {
    let (r, c) = ((x / 13) as i32, (x % 13) as i32);
    let s = r & 1;
    [(r, c - 1), (r, c + 1), (r - 1, c - 1 + s), (r - 1, c + s), (r + 1, c - 1 + s), (r + 1, c + s)]
        .into_iter()
        .filter(|&(r, c)| (0..9).contains(&r) && (0..13).contains(&c))
        .map(|(r, c)| (13 * r + c) as usize)
}

/// Hexes that touch `x` for this player: by a side or an own bridge.
fn touching(st: &State, q: usize, x: usize) -> Vec<usize> {
    let mut v: Vec<usize> = next_to(x).collect();
    for i in 0..st.n_bridge as usize {
        let (a, b) = (st.bridge[i].0 as usize, st.bridge[i].1 as usize);
        if st.bridge_owner[i] as usize == q && (a == x || b == x) {
            v.push(a + b - x);
        }
    }
    v
}

/// Land that touches one of these hexes or lies behind at most `s` river
/// hexes in a row.
fn slow_reach(st: &State, q: usize, from: Mask, s: u8) -> Mask {
    let (land, river) = (st.m().land, st.m().river);
    let mut out = 0;
    for x in Bits(from) {
        touching(st, q, x).iter().filter(|&&y| land >> y & 1 == 1).for_each(|&y| out |= bit(y));
        let mut seen = 0;
        let mut edge = vec![x];
        for _ in 0..s {
            let mut next = Vec::new();
            for y in edge.drain(..).flat_map(next_to) {
                if river >> y & 1 == 1 && seen >> y & 1 == 0 {
                    seen |= bit(y);
                    next.push(y);
                }
            }
            edge = next;
            for y in edge.iter().flat_map(|&y| next_to(y)) {
                out |= bit(y) & land;
            }
        }
    }
    out
}

/// Sailing value by 0.2.
fn slow_sailing(st: &State, q: usize) -> u8 {
    let p = &st.p[q];
    let a = st.phase == PH_ACTION && p.bonus == RB_RIVER && !p.passed;
    p.sail + (p.comps >> CP_REACH & 1) as u8 + a as u8
}

/// Steps from `x` to every hex of the map.
fn steps(st: &State, x: usize) -> [u8; N] {
    let board = st.m().land | st.m().river;
    let mut d = [NONE; N];
    d[x] = 0;
    let mut edge = vec![x];
    for k in 1.. {
        let mut next = Vec::new();
        for y in edge.iter().flat_map(|&y| next_to(y)) {
            if board >> y & 1 == 1 && d[y] == NONE {
                d[y] = k;
                next.push(y);
            }
        }
        if next.is_empty() {
            return d;
        }
        edge = next;
    }
    d
}

/// Hexes nobody can use but the owner of an older projection there.
fn slow_empty(st: &State, q: usize) -> Mask {
    let mut out = st.m().land;
    for r in 0..st.n() {
        out &= !st.p[r].occ;
        out &= !if r == q { st.p[r].chrono & st.fresh } else { st.p[r].chrono };
    }
    out
}

/// Targets of a jump over exactly 1 to `far` hexes (Q17, 9.3).
fn slow_jump(st: &State, q: usize, far: u8) -> Mask {
    let p = &st.p[q];
    let mut out = 0;
    for x in Bits(p.occ | p.chrono) {
        let d = steps(st, x);
        (0..N).filter(|&y| (2..=far + 1).contains(&d[y])).for_each(|y| out |= bit(y));
    }
    for x in Bits(p.occ) {
        touching(st, q, x).iter().for_each(|&y| out &= !bit(y));
    }
    out & slow_empty(st, q)
}

/// Final area by 9.5: buildings and projections are nodes, only buildings count.
fn slow_area(st: &State, q: usize) -> u8 {
    let p = &st.p[q];
    let nodes = p.occ | p.chrono;
    let far = if p.palace_on && p.palace == 9 { 3 } else if p.faction == MOLES { 2 } else { 0 };
    let s = p.sail + (p.comps >> CP_REACH & 1) as u8;
    let mut left = nodes;
    let mut best = 0;
    while left != 0 {
        let first = left.trailing_zeros() as usize;
        let mut area = 0;
        let mut todo = vec![first];
        left &= !bit(first);
        while let Some(x) = todo.pop() {
            area |= bit(x);
            let d = steps(st, x);
            let near = slow_reach(st, q, bit(x), s) | (0..N).filter(|&y| d[y] <= far).fold(0, |m, y| m | bit(y));
            for y in Bits(near & left) {
                left &= !bit(y);
                todo.push(y);
            }
        }
        best = best.max((area & p.occ).count_ones());
    }
    best as u8
}

/// Q18: a bridge over land joins two land hexes with two neighbours in common, both on the board.
fn over_land(st: &State, x: usize, y: usize) -> bool {
    let (land, board) = (st.m().land, st.m().land | st.m().river);
    let common = next_to(x).filter(|&z| board >> z & 1 == 1 && next_to(y).any(|w| w == z)).count();
    (land >> x & land >> y) & 1 == 1 && common == 2
}

/// Can the player pay this? Missing tools come from power or scholars, missing
/// coins from power or tools left over, nothing from books (PROTOCOL.md 3).
fn slow_pays(p: &Player, tools: i16, coins: i16) -> bool {
    let power = (p.bowl[2] + p.bowl[1] / 2) as i16;
    (0..=p.scholars as i16).any(|s| {
        (0..=power / 3).any(|t| {
            let rest = p.tools + s + t - tools;
            rest >= 0 && (s == 0 || rest == 0) && p.coins + rest + power - 3 * t >= coins
        })
    })
}

/// 2.3: tools and coins that the profit tiles bring the Futurists at this score.
fn slow_profit(p: &Player, vp: i16) -> (i16, i16) {
    let won = |k: usize| (p.profit[k] == 0 && vp >= PROFIT_AT[k]) as i16;
    (3 * won(1), 4 * won(0))
}

/// Random games of all sizes that love the new pieces. `look` sees every
/// position before its decision.
fn play(games: usize, seed: u64, mut look: impl FnMut(&State)) {
    let mut rng = Rng::new(seed);
    for i in 0..games {
        let cfg = Config {
            players: 2 + (i % 4) as u8,
            draft: (i / 4 % NDRAFT) as u8,
            map: (i % 4 == 0 || i % 8 == 1) as u8,
            exp: 1 + (i % 2) as u8,
        };
        let mut st = State::new(cfg, &mut rng);
        let mut legal = Vec::new();
        while !st.over() {
            let who = st.to_move();
            if st.top().kind == T_MAIN && rng.below(3) == 0 {
                let p = &mut st.p[who];
                p.coins += 6;
                p.tools += 3;
                p.books[rng.below(4)] += 1;
                p.gain_scholars(1);
            }
            look(&st);
            st.legal(&mut legal);
            let wanted = |a: usize| {
                let x = a % N;
                let own = a < G0 && a / N == H_TB && st.p[who].chrono >> x & 1 == 1;
                let new = SPECIALS.of(a) == Some(S_BONUS_CHRONO) || matches!(COMPS.of(a), Some(CP_CHRONO | CP_REACH));
                own || new || st.top().kind == T_CHRONO && a != A_SKIP || a == A_TUNNEL || a == A_FLIGHT
            };
            let good: Vec<u16> = legal.iter().copied().filter(|&a| wanted(a as usize)).collect();
            let some: Vec<u16> = legal
                .iter()
                .copied()
                .filter(|&a| !is_pass(a as usize) && !is_conversion(a as usize) || rng.below(10) == 0)
                .collect();
            let pool = if !good.is_empty() && rng.below(2) == 0 {
                &good
            } else if some.is_empty() {
                &legal
            } else {
                &some
            };
            let a = pool[rng.below(pool.len())] as usize;
            let before = st.clone();
            st.apply(a);
            if let Err(e) = st.check() {
                panic!("game {i}: {e} after {} at {:?}", describe(&before, a), before.tasks());
            }
        }
        look(&st);
    }
}

#[test]
fn random_reach_places_and_area_agree_with_the_specification() {
    let mut seen = [0; 6];
    play(160, 11, |st| {
        let chronos = (0..st.n()).fold(0, |m, q| m | st.p[q].chrono);
        if chronos == 0 || st.phase < PH_SETUP {
            return;
        }
        for q in 0..st.n() {
            let p = &st.p[q];
            let from = p.occ | p.chrono;
            let reach = slow_reach(st, q, from, slow_sailing(st, q));
            let nobody = (0..st.n()).fold(st.m().land, |m, r| m & !st.p[r].occ) & !chronos;
            // a projection won by passing is measured in tests of its own
            if !p.passed || p.bonus != RB_RIVER || st.phase != PH_ACTION {
                assert_eq!(st.reach(q) & nobody, reach & nobody, "reach of {q}");
                let supply = 7 - p.scholars - p.deployed - p.chrono.count_ones() as u8;
                let places = if supply > 0 && chronos.count_ones() < 9 { reach & nobody } else { 0 };
                assert_eq!(st.chrono_spots(q), places, "projections of {q}");
                assert_eq!(st.targets(q, MODE_NORMAL), (reach | p.chrono) & slow_empty(st, q), "targets of {q}");
                seen[0] += 1;
                seen[1] += (p.chrono != 0) as u32;
                seen[2] += (p.chrono & st.fresh != 0) as u32;
            }
            assert_eq!(st.area(q), slow_area(st, q), "area of {q}");
            seen[3] += (p.chrono != 0 && st.groups(q).iter().map(|g| g.count_ones() as u8).max() < Some(st.area(q))) as u32;
            // bridges: printed places without a bridge, a start point at one end;
            // those of the Moles cross land as well, whatever pays for them
            for d in 0..BRIDGE_DIRS {
                let mut want = 0;
                for x in Bits(st.m().land) {
                    let Some(y) = bridge_target(x, d) else { continue };
                    let printed = st.m().bridge_river[d] >> x & 1 == 1;
                    if !printed && !(p.faction == MOLES && over_land(st, x, y)) {
                        continue;
                    }
                    let taken = (0..st.n_bridge as usize).any(|i| st.bridge[i] == (x as u8, y as u8));
                    let own = (0..st.n_bridge as usize)
                        .filter(|&i| st.bridge_owner[i] as usize == q && (st.white as usize != q || i != white(st, q)))
                        .count();
                    if !taken && own < 3 && (from >> x | from >> y) & 1 == 1 {
                        want |= bit(x);
                    }
                }
                assert_eq!(st.bridge_spots(q, false)[d], want, "bridges of {q}");
                seen[4] += (want != 0) as u32;
                seen[5] += (want & !st.m().bridge_river[d] != 0) as u32;
            }
        }
    });
    eprintln!("{seen:?}");
    assert!(seen.iter().all(|&k| k > 100), "{seen:?}");
}

/// Any own bridge stands for the White Bridge: only the number matters.
fn white(st: &State, q: usize) -> usize {
    (0..st.n_bridge as usize).find(|&i| st.bridge_owner[i] as usize == q).unwrap_or(16)
}

/// What the turn offers on hexes with a projection, and which used spaces.
#[test]
fn random_turns_offer_projections_and_used_spaces_as_specified() {
    let mut seen = [0; 7];
    play(160, 12, |st| {
        let t = st.top();
        let q = t.who as usize;
        if t.kind != T_MAIN {
            return;
        }
        let mut legal = Vec::new();
        st.legal(&mut legal);
        let has = |a: usize| legal.contains(&(a as u16));
        let p = &st.p[q];
        let round = &ROUND_TILES[st.round_tiles[st.round as usize - 1] as usize];
        for r in 0..st.n() {
            for x in Bits(st.p[r].chrono) {
                let offers: Vec<usize> =
                    legal.iter().map(|&a| a as usize).filter(|&a| a < H_BRIDGE * N && a % N == x).map(|a| a / N).collect();
                let d = spades_between(st.terrain_at(x), p.home) as i16;
                let price = 3 - p.tf as i16;
                let coins = if p.faction == GOBLINS { (2 - 2 * d).max(0) } else { 2 };
                let own = r == q && st.fresh >> x & 1 == 0;
                // goods for the points of the spades help to pay the Workshop
                let (gift, gold) = slow_profit(p, p.vp + if round.event == EV_SPADE { d * round.vp } else { 0 });
                let build = own
                    && (p.occ & st.kinds[WORKSHOP] & !st.neutral).count_ones() < 9
                    && slow_pays(p, d * price + 1 - gift.min(1), coins - gold);
                // the land alone: all the way, or one spade of several
                let full = own && d > 0 && slow_pays(p, d * price, 0);
                let part = own && d > 1 && slow_pays(p, price, 0);
                let want: Vec<usize> =
                    [(H_TB, build), (H_T, full), (H_TP, part)].into_iter().filter(|w| w.1).map(|w| w.0).collect();
                assert_eq!(offers, want, "seat {q} at the projection of {r} on {}", name(x));
                seen[0] += build as u32;
                seen[1] += (r != q) as u32;
                seen[5] += (full && !build) as u32;
                seen[6] += (part && !full) as u32;
            }
        }
        let power = (p.bowl[2] + p.bowl[1] / 2) as i16;
        for k in 0..6 {
            let price = [3, 3, 4, 4, 4, 6][k] - (p.faction == ILLUSIONISTS) as i16;
            let used = st.used_power >> k & 1 == 1;
            // the second action of the Psychics has none; b: one was spent in this turn
            let open = !used || p.locks > 0 && t.a == 0 && t.b == 0;
            assert_eq!(has(A_POWER + k), open && power >= price, "P{} for {q}", k + 1);
            seen[2] += (used && has(A_POWER + k)) as u32;
        }
        for s in 0..NSPECIAL {
            if p.used >> s & 1 == 1 && has(SPECIALS.act(s)) {
                assert!(p.locks > 0 && t.a == 0 && s != S_MOLE_BRIDGE, "{}", SPECIAL_IDS[s]);
                seen[3] += 1;
            }
        }
        for k in 0..XBOOKACT {
            if st.used_book >> k & 1 == 1 && has(BOOKS.act(k)) {
                assert!(p.locks > 0 && t.a == 0);
                seen[4] += 1;
            }
        }
    });
    eprintln!("{seen:?}");
    assert!(seen.iter().all(|&k| k > 100), "{seen:?}");
}

/// Futurists near 30 or 40 points in the round of RS8 (2 VP per spade): the
/// spades are paid from what was there, their points bring the goods, and those
/// meet the price of the Workshop but are not exchanged for the rest of it.
#[test]
fn random_futurists_pay_the_spades_before_their_points() {
    let mut rng = Rng::new(31);
    let (mut seen, mut legal) = ([0; 5], Vec::new());
    for _ in 0..20_000 {
        let mut st = red_alone(FUTURISTS);
        let r = st.round as usize - 1;
        st.round_tiles[r] = ROUND_SPADE_TILE;
        let p = &mut st.p[0];
        (p.tf, p.scholars) = (rng.below(3) as u8, rng.below(3) as u8);
        let (low, high) = (rng.below(9) as u8, rng.below(5) as u8);
        p.bowl = [12 - low.min(12 - high) - high, low.min(12 - high), high];
        p.vp = 24 + rng.below(16) as i16;
        p.profit = [if p.vp < 30 { rng.below(4) as u8 / 3 } else { NONE }, rng.below(4) as u8 / 3];
        let mut rich = st.clone();
        (rich.p[0].tools, rich.p[0].coins) = (30, 30);
        rich.legal(&mut legal);
        let near = legal.iter().filter(|&&a| (a as usize) / N == H_TB).fold(0, |m, &a| m | bit(a as usize % N));
        (st.p[0].tools, st.p[0].coins) = (rng.below(9) as i16, rng.below(4) as i16);
        st.legal(&mut legal);
        let p = st.p[0];
        for x in Bits(near) {
            let has = |plane: usize| legal.contains(&((plane * N + x) as u16));
            let d = spades_between(st.terrain_at(x), p.home) as i16;
            let price = 3 - p.tf as i16;
            let (gift, gold) = slow_profit(&p, p.vp + 2 * d);
            let build = slow_pays(&p, d * price + 1 - gift.min(1), 2 - gold);
            let what = format!("{} at {} with {p:?}", d, name(x));
            assert_eq!(has(H_TB), build, "build {what}");
            assert_eq!(has(H_T), d > 0 && slow_pays(&p, d * price, 0), "the land {what}");
            assert_eq!(has(H_TP), d > 1 && slow_pays(&p, price, 0), "a part {what}");
            for (plane, steps) in [(H_TB, d), (H_T, d), (H_TP, 1)] {
                if !has(plane) {
                    continue;
                }
                let mut after = st.clone();
                after.apply(plane * N + x);
                let q = &after.p[0];
                let (gift, gold) = slow_profit(&p, p.vp + 2 * steps);
                let house = (plane == H_TB) as i16;
                assert_eq!(q.vp, p.vp + 2 * steps, "{what}");
                // power and scholars that went into it, as tools and coins
                let power = q.bowl[0] as i16 - p.bowl[0] as i16;
                let sent = (p.scholars - q.scholars) as i16;
                let new = q.tools + q.coins - (p.tools + p.coins + sent - steps * price - 3 * house + gift + gold);
                let tools = (power - new) / 2;
                assert!(new >= 0 && (power - new) % 2 == 0 && tools >= 0 && power >= 3 * tools, "goods {what}: {q:?}");
                assert!(q.tools >= gift - gift.min(house) && q.coins >= gold - gold.min(2 * house), "new goods are not exchanged {what}: {q:?}");
                seen[0] += 1;
                seen[1] += (gift > 0) as u32;
                seen[2] += (gold > 0) as u32;
                seen[3] += (power + sent > 0 && gift + gold > 0) as u32;
            }
            // what the engine offered until 30 December 2026
            seen[4] += (gift > 0 && !build && slow_pays(&Player { tools: p.tools + gift, ..p }, d * price + 1, 2 - gold)) as u32;
        }
    }
    eprintln!("{seen:?}");
    assert!(seen.iter().all(|&k| k > 200), "{seen:?}");
}

/// Tunnels and flights: every difference is one of the two that the tests
/// above show, a target next to an own projection or a projection that is
/// its own start point. The spades of the science bonus jump as well.
#[test]
fn random_jumps_differ_in_two_known_ways_at_most() {
    let mut seen = [0; 4];
    play(120, 13, |st| {
        if st.phase != PH_ACTION {
            return;
        }
        for q in 0..st.n() {
            let p = &st.p[q];
            let beside_projection = Bits(p.chrono).flat_map(|x| touching(st, q, x)).fold(0, |m, y| m | bit(y));
            for (mode, far) in [(MODE_TUNNEL, 1), (MODE_FLIGHT, 2)] {
                let (got, want) = (st.targets(q, mode), slow_jump(st, q, far));
                assert_eq!(got & !want & !p.chrono, 0, "too many");
                assert_eq!(want & !got & !beside_projection, 0, "missing");
                seen[0] += 1;
                seen[1] += (got & !want != 0) as u32;
                seen[2] += (want & !got != 0) as u32;
            }
        }
        if st.top().kind != T_MAIN {
            return;
        }
        // the same position with a spade of the science bonus: a jump to any
        // land it can change, for a tool or a scholar and the usual points
        let q = st.to_move();
        let p = &st.p[q];
        let mut science = st.clone();
        science.phase = PH_SCIENCE;
        science.task(T_SPADES, q, 1, SP_NOBUY);
        let mut legal = Vec::new();
        for (jump, able, far, vp) in [
            (A_TUNNEL, p.faction == MOLES && slow_pays(p, 1, 0), 1, 2 + st.n() as i16),
            (A_FLIGHT, p.palace_on && p.palace == 9 && p.scholars > 0, 2, 5),
        ] {
            let want = if able { slow_jump(st, q, far) & !st.terr[p.home as usize] } else { 0 };
            science.legal(&mut legal);
            assert_eq!(legal.contains(&(jump as u16)), want != 0, "science bonus of {q}");
            if want != 0 {
                let mut after = science.clone();
                after.apply(jump);
                after.legal(&mut legal);
                assert_eq!(legal.iter().fold(0, |m, &a| m | bit(a as usize % N)), want, "science bonus of {q}");
                after.apply(legal[0] as usize);
                let r = &after.p[q];
                let gift = slow_profit(p, p.vp + vp).0;
                let paid = (p.tools + gift - r.tools, p.scholars as i16 - r.scholars as i16, r.vp - p.vp);
                let price = if jump == A_FLIGHT { (0, 1, vp) } else { (1, 0, vp) };
                // without a tool the Moles convert something
                let converted = jump == A_TUNNEL && p.tools == 0 && paid.2 == vp;
                assert!(paid == price || converted, "science bonus of {q}: {paid:?}");
                seen[3] += 1;
            }
        }
    });
    eprintln!("{} looked at, {} with a target too many, {} with one missing", seen[0], seen[1], seen[2]);
    eprintln!("{} jumps with the science bonus", seen[3]);
    assert!(seen[0] > 1000 && seen[3] > 100);
}

// ------------------------------------------------------------ small things ----
/// 10.3: nothing for a Lock Breaker at the end.
#[test]
fn left_over_lock_breakers_are_worth_nothing() {
    let mut st = red_alone(BLESSED);
    st.round = 6;
    let mut with = st.clone();
    with.p[0].locks = 5;
    pass(&mut st);
    pass(&mut with);
    assert!(st.over() && with.over());
    assert_eq!(with.p[0].vp, st.p[0].vp);
}

/// 11.6: an Annex needs a building.
#[test]
fn no_annex_on_a_projection() {
    let mut st = red_alone(BLESSED);
    chrono(&mut st, 0, "D4");
    st.p[0].annex = 1;
    assert_eq!(names(&st).into_iter().filter(|n| n.starts_with("annex")).collect::<Vec<_>>(), ["annex D2"]);
}

/// 5.1, no. 1: a start point at one end of the White Bridge.
#[test]
fn the_white_bridge_may_start_at_a_projection() {
    let mut st = red_alone(BLESSED);
    chrono(&mut st, 0, "G3");
    st.p[0].bridges = 3; // the wooden ones are used up
    st.task(T_BRIDGE, 0, 2, 1);
    st.settle();
    let want = ["bridge C4-D2", "bridge E3-G3", "bridge F4-G3", "bridge G3-H4", "skip"];
    assert_eq!(names(&st).into_iter().collect::<BTreeSet<_>>(), want.into_iter().map(String::from).collect());
}

/// A bridge to a projection becomes a link of a city with the Workshop there.
#[test]
fn a_bridge_to_the_projection_joins_the_city_once_it_is_built_on() {
    let mut st = red_alone(BLESSED);
    st.swap_building(0, at("D2"), WORKSHOP, PALACE);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[PALACE]) = (0, 1);
    own(&mut st, 0, "E3", GUILD);
    own(&mut st, 0, "E2", WORKSHOP);
    chrono(&mut st, 0, "C4");
    (st.p[0].tools, st.p[0].coins, st.p[0].bowl) = (4, 2, [0, 0, 3]);
    act(&mut st, "power P1");
    act(&mut st, "bridge C4-D2");
    assert_eq!((question(&st), st.city), ((0, "main"), 0));
    act(&mut st, "build C4");
    assert_eq!(question(&st), (0, "city"));
    same(st.city, "C4 D2 E2 E3", "city");
}

/// X14 and 9.4: a neutral University on the projection pays the Aristocrats,
/// but the scholar of the tile does not pay in their Terraform and Build.
#[test]
fn aristocrats_with_a_neutral_university_on_the_projection() {
    let mut st = red_alone(ARISTOCRATS);
    chrono(&mut st, 0, "D5");
    st.innov_at[IN_UNIVERSITY] = 0;
    (st.p[0].tools, st.p[0].coins, st.p[0].books) = (0, 7, [5, 0, 0, 0]);
    act(&mut st, "innovation I16");
    act(&mut st, "put D5");
    assert_eq!((question(&st), scholars(&st, 0), st.p[0].tools, st.p[0].coins), ((0, "spades"), (1, 6, 0), 1, 2));
    // three free spades; D4 touches the University; a second Workshop hex is not paid by the scholar
    assert!(can(&st, "build D4"));
    act(&mut st, "build D4");
    act(&mut st, "skip");
    assert_eq!((st.p[0].tools, st.p[0].coins, st.p[0].scholars), (0, 0, 1));
}

/// A turn in which a Lock Breaker was used already, as the helper reports it.
#[test]
fn a_turn_that_has_used_its_lock_breaker_opens_no_other_space() {
    let mut st = red_alone(BLESSED);
    st.used_power = 1 << PA_TOOLS;
    (st.p[0].locks, st.p[0].bowl) = (1, [0, 0, 8]);
    assert!(can(&st, "power P3"));
    let top = st.sp as usize - 1;
    st.stack[top].b = 1;
    assert!(!can(&st, "power P3") && can(&st, "power P4"));
}

/// 11.8 and X16: points of the final scoring bring no profit tile.
#[test]
fn the_final_scoring_brings_no_projection_and_no_goods() {
    for sides in [[1, 1], [0, 0]] {
        let mut st = futurists(27);
        st.round = 6;
        (st.p[0].sci, st.p[0].coins) = ([5, 5, 5, 5], 3);
        let mut without = st.clone();
        st.p[0].profit = sides;
        without.p[0].profit = [NONE; 2];
        pass(&mut st);
        pass(&mut without);
        while !without.over() {
            assert_eq!(question(&st), question(&without));
            pass(&mut st);
            pass(&mut without);
        }
        assert!(st.over() && st.p[0].vp >= 40, "{} points", st.p[0].vp);
        let short = |st: &State| (st.p[0].vp, st.p[0].coins, st.p[0].tools, st.p[0].sci, st.p[0].chrono);
        assert_eq!(short(&st), short(&without));
    }
}

/// 11.2: the projection of the 30-point tile comes before the next step of
/// the build, here the competency. One scholar in the supply serves one of the two.
#[test]
fn two_projections_in_one_build_with_one_scholar_in_the_supply() {
    let mut st = futurists(26);
    st.swap_building(0, at("D2"), WORKSHOP, GUILD);
    (st.p[0].cnt[WORKSHOP], st.p[0].cnt[GUILD]) = (0, 1);
    st.round_tiles[1] = ROUND_TILES.iter().position(|t| t.event == EV_SCHOOL).unwrap() as u8;
    display(&mut st, CP_CHRONO, 2);
    let p = &mut st.p[0];
    (p.tools, p.coins, p.scholars, p.deployed, p.bowl) = (3, 5, 1, 5, [12, 0, 0]);
    act(&mut st, "school D2");
    assert_eq!((question(&st), st.p[0].vp), ((0, "projection"), 30));
    let mut first = st.clone();
    act(&mut first, "put E3");
    assert_eq!((question(&first), scholars(&first, 0)), ((0, "competency"), (1, 0, 1)));
    act(&mut first, "competency C15");
    assert_eq!((question(&first), scholars(&first, 0)), ((1, "main"), (1, 0, 1)));
    assert_eq!((first.p[0].tools, first.p[0].bowl), (1, [6, 6, 0]), "the rest of C15");
    // the other way round
    act(&mut st, "skip");
    act(&mut st, "competency C15");
    assert_eq!(question(&st), (0, "projection"));
    act(&mut st, "put E3");
    assert_eq!((question(&st), scholars(&st, 0)), ((1, "main"), (1, 0, 1)));
}

/// 1.4 in every way to choose factions: when the Futurists are asked, all
/// starting buildings stand, and nobody has a competency, a spade or a bridge.
#[test]
fn the_projection_of_the_setup_in_every_draft_mode() {
    let mut rng = Rng::new(31);
    let mut legal = Vec::new();
    let mut seen = [0; NDRAFT];
    for i in 0..1200 {
        let cfg = Config { players: 2 + (i % 4) as u8, draft: (i / 4 % NDRAFT) as u8, map: (i % 4 == 0) as u8, exp: 1 };
        let mut st = State::new(cfg, &mut rng);
        while st.phase < PH_INCOME {
            let who = st.to_move();
            if st.top().kind == T_CHRONO && st.p[who].faction == FUTURISTS {
                seen[cfg.draft as usize] += 1;
                for p in &st.p[..st.n()] {
                    let want = if p.faction == MONKS { 1 } else { 2 + (p.faction == OMAR) as u32 };
                    assert_eq!((p.occ.count_ones(), p.comps), (want, 0), "game {i}");
                }
                assert!(st.n_bridge == 0 && st.terr == st.m().terr, "game {i}");
                let want = slow_reach(&st, who, st.p[who].occ, (st.p[who].home == LAKE) as u8) & slow_empty(&st, who);
                assert!(offered(&st, "put") == want, "game {i}: {:?}", names(&st));
            }
            st.legal(&mut legal);
            st.apply(legal[rng.below(legal.len())] as usize);
        }
    }
    assert!(seen.iter().all(|&k| k > 20), "{seen:?}");
}

/// 2.3: the Lock Breaker of the income tile serves from the first turn on.
#[test]
fn the_lock_breaker_of_the_income_works_in_the_first_turn_of_the_round() {
    let mut st = table(&[(WASTELAND, BLESSED), (MOUNTAIN, FUTURISTS)]);
    own(&mut st, 0, "D2", WORKSHOP);
    own(&mut st, 1, "I1", WORKSHOP);
    (st.p[1].future, st.round) = ([NONE, 2, 1], 3); // the Lock Breaker in round 4
    st.p[0].bowl = [0, 0, 4];
    st.p[1].bowl = [0, 0, 4];
    pass(&mut st);
    pass(&mut st);
    while st.phase != PH_ACTION {
        let what = names(&st).remove(0);
        act(&mut st, &what);
    }
    assert_eq!((question(&st), st.round, st.p[1].locks, st.locks_left()), ((0, "main"), 4, 1, 8));
    st.p[0].bowl = [0, 0, 4];
    st.p[1].bowl = [0, 0, 4];
    act(&mut st, "power P3");
    assert_eq!(question(&st), (1, "main"));
    act(&mut st, "power P3");
    assert_eq!((st.p[1].locks, st.locks_left()), (0, 9));
}
