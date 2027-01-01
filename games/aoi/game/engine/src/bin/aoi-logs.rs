//! Real tables of Board Game Arena played again on the engine, from the lines that
//! `aoi/logs.py` makes of their logs.
//!
//! A log tells every payment and gain, most hexes and the names of what was drafted. It
//! does not tell the names of the other tiles, where bridges and neutral buildings went, nor
//! which bonus tile was taken. So a game is followed in many worlds at once: wherever the
//! log leaves something open there is a world for each possibility, and those whose goods
//! differ from the log after a turn are given up. Tiles nobody took are filled in at random,
//! others for every table; what is on offer in the draft by how often it stays behind there.
//!
//! aoi-logs LINES.txt [out=GAMES.aog] [each=DIR] [fills=1] [cap=3000] [threads=8] [from=0] [to=0] [only=TABLE] [show=0] [last=14] [trace=0]
//!   A line for every table says whether its game came out right, or where it stops and why. Those that did
//!   go to OUT, and to a file of their own in DIR, `fills` times with other tiles that nobody took. The moves
//!   of players with a rating of `from` up to `to` stand in them like choices of a quick search, all other
//!   moves only say how the game ended.
//!   `only` with `last`, `trace` or `show` tells more about one table.
use aoi_engine::data::*;
use aoi_engine::hex::*;
use aoi_engine::map::map;
use aoi_engine::record::*;
use aoi_engine::rng::Rng;
use aoi_engine::state::*;
use aoi_engine::trace::describe;
use std::collections::{BTreeMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

// ------------------------------------------------------------------ the log ----
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    /// Can begin the action of a turn.
    Start,
    /// A choice within an action; each has to find its decision.
    Sub,
    /// Conversions, burning included.
    Conv,
    /// End of a turn, or of a part of it.
    Decline,
    Info,
    Leech,
    Phase,
}
use Class::*;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Goods {
    vp: i16,
    coins: i16,
    tools: i16,
    scholars: i16,
    power: i16,
    any: i16,
    spades: i16,
    bridges: i16,
    lock: i16,
    books: [i16; 4],
}

type Row = [i16; 15];

#[derive(Clone, Debug)]
struct Ev {
    op: String,
    mv: u16,
    hex: usize,
    a: u8,
    b: u8,
    n: i16,
    disc: usize,
    what: String,
    label: String,
    jump: String,
    cost: Goods,
    gain: Goods,
    /// Goods after it: points, coins, tools, scholars, books, bowls, levels.
    now: Row,
    class: Class,
}

struct Game {
    id: String,
    n: usize,
    scores: Vec<i16>,
    /// Rating of each seat before the game.
    elo: Vec<f32>,
    conceded: bool,
    q: Vec<Vec<Ev>>,
    /// Seat, kind (0 colour, 1 faction, 2 palace, 3 bonus tile) and number of each pick.
    picks: Vec<(usize, u8, u8)>,
    standard: bool,
    homes: Vec<u8>,
    factions: Vec<u8>,
    area_tile: u8,
    /// Side of the board; None if the first buildings fit neither.
    side: Option<u8>,
    exp: bool,
    /// Where the phases of each round begin in the lines of each seat.
    income: Vec<[usize; 9]>,
    action: Vec<[usize; 9]>,
    science: Vec<[usize; 9]>,
    /// Sizes of the largest areas as the log tells them.
    areas: Vec<i16>,
}

fn goods(s: &str) -> Goods {
    let mut g = Goods::default();
    if s == "-" {
        return g;
    }
    for x in s.split(',') {
        let (k, v) = x.split_once(':').unwrap();
        let v: i16 = v.parse().unwrap();
        match k {
            "vp" => g.vp += v,
            "coins" => g.coins += v,
            "tools" => g.tools += v,
            "scholars" => g.scholars += v,
            "power" => g.power += v,
            "any" => g.any += v,
            "spades" => g.spades += v,
            "bridges" => g.bridges += v,
            "lock" => g.lock += v,
            _ if k.starts_with('b') => g.books[k[1..].parse::<usize>().unwrap()] += v,
            _ => {}
        }
    }
    g
}

fn class_of(op: &str, label: &str, g: &Goods) -> Class {
    match op {
        "phase" => Phase,
        "convert" | "burn" => Conv,
        "decline" => Decline,
        "leech" | "leech_no" => Leech,
        "power_action" | "power_bridge" | "power_block" | "mole_bridge" | "book_levels" | "book_action" | "book_guild" | "book_vp"
        | "book_home" | "scholar" | "scholar_back" | "sail" | "terra" | "innovation" | "build" | "terraform" | "upgrade"
        | "annex" | "city_river" | "pass" | "psychics" => Start,
        "levels" if label == "Bonus_card_action" || label == "Palace_action" => Start,
        "upgrade_free" if label == "Palace_ability" => Start,
        "project" if label == "Bonus_Card" => Start,
        "gain" => match label {
            "Palace_Action" | "Competency_Action" | "Philosophers_ability" => Start,
            "Bonus_Card" if g.spades > 0 || g.bridges > 0 => Start,
            "Innovation_Tile" if g.spades > 0 || g.vp == 3 && g.scholars > 0 => Start,
            "City_tile" => Sub,
            _ => Info,
        },
        "comp" | "comp_own" | "neutral" | "bridge" | "white_bridge" | "place" | "place_guild" | "project"
        | "down" | "upgrade_free" | "take_bonus" | "choose_palace" => Sub,
        _ => Info,
    }
}

fn faction_of(s: &str) -> u8 {
    let s = s.replace('_', " ");
    FACTION_NAMES.iter().position(|n| *n == s).unwrap_or_else(|| panic!("unknown faction {s}")) as u8
}

/// The kind of book action a line tells of.
fn book_of(e: &Ev) -> Option<usize> {
    Some(match e.op.as_str() {
        "book_levels" => BA_LEVELS,
        "book_guild" => BA_GUILD,
        "book_home" => BA_HOME,
        "book_vp" if e.what == "Workshop" => BA_WORKSHOPS,
        "book_vp" => BA_VP,
        "book_action" if e.gain.power > 0 => BA_POWER,
        "book_action" if e.gain.coins > 0 => BA_COINS,
        "book_action" if e.gain.scholars > 0 => BA_SCHOLAR,
        "book_action" => BA_SPADES,
        _ => return None,
    })
}

/// A hex as Board Game Arena names it: the row, and its number among the land hexes there.
/// Which one that is depends on the side of the board; until then N + 1 + 16 rows + number.
fn spot(s: &str) -> usize {
    if s == "-" {
        return N;
    }
    N + 1 + 16 * (s.as_bytes()[0] - b'A') as usize + s[1..].parse::<usize>().unwrap()
}

fn on_side(x: usize, side: u8) -> usize {
    if x <= N {
        return x;
    }
    let (r, k) = ((x - N - 1) / 16, (x - N - 1) % 16);
    let land = map(side).land;
    (0..COLS).map(|c| idx(r, c)).filter(|&i| land >> i & 1 == 1).nth(k.wrapping_sub(1)).unwrap_or(N)
}

fn read(path: &str) -> Vec<Game> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out: Vec<Game> = vec![];
    for l in text.lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if f[0] == "game" {
            let n: usize = f[2].parse().unwrap();
            out.push(Game {
                id: f[1].into(),
                n,
                elo: f.get(5).map_or(vec![], |x| x.split(',').map(|v| v.parse().unwrap_or(0.0)).collect()),
                conceded: f[3] == "1",
                scores: f[4].split(',').map(|x| x.parse().unwrap()).collect(),
                q: vec![vec![]; n],
                picks: vec![],
                standard: false,
                homes: vec![NONE; n],
                factions: vec![NONE; n],
                area_tile: 13,
                side: None,
                exp: false,
                income: vec![[usize::MAX; 9]; n],
                action: vec![[usize::MAX; 9]; n],
                science: vec![[usize::MAX; 9]; n],
                areas: vec![-1; n],
            });
            continue;
        }
        let g = out.last_mut().unwrap();
        let num = |s: &str| s.parse::<i16>().unwrap_or(-1);
        let nth = |s: &str| num(s).max(0) as u8;
        let seat = num(f[1]);
        let (op, what, label) = (f[0], f[9], f[10]);
        match op {
            "pick_terrain" | "select" => g.picks.push((seat as usize, 0, nth(f[5]))),
            "pick_faction" => g.picks.push((seat as usize, 1, faction_of(what))),
            "pick_palace" => g.picks.push((seat as usize, 2, nth(f[7]))),
            "pick_bonus" => g.picks.push((seat as usize, 3, nth(f[7]) - 1)),
            "area_tile" => g.area_tile = nth(f[7]),
            "plays" => {
                g.factions[seat as usize] = faction_of(what);
                g.homes[seat as usize] = nth(f[5]);
            }
            "final" if label == "area" => g.areas[seat as usize] = num(f[7]),
            _ => {}
        }
        g.standard |= op == "select";
        g.exp |= matches!(op, "project" | "unproject" | "unlock" | "comp_own" | "future_plan" | "urbaneers" | "largest" | "power_value" | "book_home")
            || op == "plays" && faction_of(what) as usize >= NFACTIONS
            || op == "pick_faction" && faction_of(what) as usize >= NFACTIONS
            || op == "pick_palace" && num(f[7]) > 17
            || op == "pick_bonus" && num(f[7]) > 10
            || op == "book_vp" && what == "Workshop"
            || goods(f[13]).lock > 0;
        if op.starts_with("pick_")
            || matches!(op, "first" | "plays" | "select" | "area_tile" | "order" | "bowls" | "final" | "final_convert" | "concede" | "no_project")
            || op == "phase" && matches!(what, "last" | "boards" | "final_science" | "final_area")
        {
            continue;
        }
        let gain = goods(f[13]);
        let now: Row = if f[14] == "-" {
            [0; 15]
        } else {
            f[14].split(',').map(|x| x.parse().unwrap()).collect::<Vec<i16>>().try_into().unwrap()
        };
        let ev = Ev {
            op: op.into(),
            mv: f[2].parse().unwrap(),
            hex: spot(f[4]),
            a: nth(f[5]),
            b: nth(f[6]),
            n: num(f[7]),
            disc: num(f[8]).max(0) as usize,
            what: what.into(),
            label: label.into(),
            jump: f[11].into(),
            cost: goods(f[12]),
            gain,
            now,
            // with spades that are there already land is changed within an action, never as one
            class: if op == "terraform" && (num(f[7]) > 0 || label != "-") { Sub } else { class_of(op, label, &gain) },
        };
        if op == "phase" {
            let r: usize = f[3].parse().unwrap();
            for s in 0..g.n {
                let mut e = ev.clone();
                e.now = g.q[s].last().map_or([0; 15], |x| x.now);
                let k = g.q[s].len();
                match what {
                    "income" => g.income[s][r] = k,
                    "action" => g.action[s][r] = k,
                    "science" => g.science[s][r] = k,
                    _ => {}
                }
                g.q[s].push(e);
            }
        } else {
            g.q[seat as usize].push(ev);
        }
    }
    for g in &mut out {
        // a choice that was taken back stays in the log without what it brings
        for q in &mut g.q {
            for i in 0..q.len() {
                if q[i].op != "comp" {
                    continue;
                }
                let some = q[i + 1..]
                    .iter()
                    .take_while(|e| !matches!(e.class, Start | Leech | Phase | Decline) && e.op != "comp" && e.op != "comp_own")
                    .any(|e| e.label == "Competency_Tile" && (e.op == "levels" || e.gain.books != [0; 4]) || e.op == "decline_benefit");
                // with a full track and no books a tile brings nothing either
                let again = q[i + 1..].iter().take_while(|e| !matches!(e.class, Start | Phase)).any(|e| e.op == "comp");
                if !some && again {
                    (q[i].op, q[i].class) = ("comp_back".into(), Info);
                }
            }
        }
        // the side of the board on which the first buildings stand on home terrain
        let sides: &[u8] = match g.n {
            2 => &[1, 0],
            3 => &[0, 1],
            _ => &[0],
        };
        g.side = sides.iter().copied().find(|&s| {
            (0..g.n).all(|q| {
                let end = g.income[q][1].min(g.q[q].len());
                g.q[q][..end].iter().filter(|e| e.op == "place").all(|e| {
                    let x = on_side(e.hex, s);
                    x < N && map(s).terrain[x] == g.homes[q]
                })
            })
        });
        if let Some(s) = g.side {
            g.q.iter_mut().flatten().for_each(|e| e.hex = on_side(e.hex, s));
        }
    }
    out
}

/// Conversions of a line in the numbers of the engine.
fn codes(e: &Ev, q: usize) -> Vec<usize> {
    let mut out = vec![];
    let mut add = |kind: usize, n: i16| {
        if n > 0 {
            out.push(patch_code(q, kind, n as usize, false));
        }
    };
    if e.op == "burn" {
        add(P_BURN, e.n);
        return out;
    }
    let (c, g) = (&e.cost, &e.gain);
    let power = c.power - 5 * (g.scholars + g.books.iter().sum::<i16>());
    let books: i16 = c.books.iter().sum();
    // the line tells what tools remain: those from power follow from the coins
    let t = (power + c.scholars - g.tools + c.tools + books - g.coins) / 2;
    add(C_PW_SCHOLAR, g.scholars);
    for d in 0..4 {
        add(C_PW_BOOK + d, g.books[d]);
    }
    add(C_PW_TOOL, t);
    add(C_PW_COIN, power - 3 * t);
    add(C_SCHOLAR_TOOL, c.scholars);
    add(C_TOOL_COIN, t + c.scholars - g.tools + c.tools);
    for d in 0..4 {
        add(C_BOOK_COIN + d, c.books[d]);
    }
    out
}

// ------------------------------------------------------------- what is known ----
/// How often a faction, colour or Palace was on offer in a draft and nobody took it: how often it should have
/// been there by chance less how often it was taken, in 127 tables of four players and 112 of two (December
/// 2026). Those that always go still have a little. The Moles count little, too: the strongest tables hardly
/// ever have them, probably by agreement, and nobody is to learn from that that they are weak.
const BEHIND: [[&[f32]; 3]; 2] = [
    [
        &[16.0, 6.0, 10.0, 14.0, 2.0, 15.0, 25.0, 19.0, 9.0, 7.0, 1.5, 1.5],
        &[94.0, 94.0, 6.0, 96.0, 80.0, 76.0, 3.0],
        &[8.0, 14.0, 4.0, 4.0, 4.0, 14.0, 1.5, 19.0, 16.0, 4.0, 1.5, 12.0, 7.0, 3.0, 9.0, 1.5],
    ],
    [
        &[41.0, 13.0, 3.0, 2.0, 7.0, 25.0, 2.0, 26.0, 2.0, 2.0, 2.0, 2.0],
        &[17.0, 78.0, 3.0, 87.0, 9.0, 70.0, 5.0],
        &[20.0, 24.0, 3.0, 6.0, 3.0, 14.0, 4.0, 32.0, 2.0, 2.0, 6.0, 26.0, 6.0, 2.0, 2.0, 4.0],
    ],
];

/// Tiles whose names have been worked out. The others in the setup are stand-ins.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug)]
struct Known {
    comps: u32,
    innov: u32,
    bonus: u16,
    palaces: u32,
    /// A bit for each round.
    rounds: u8,
}

#[derive(Clone)]
struct World {
    setup: Setup,
    st: State,
    acts: Vec<u16>,
    /// Lines of each seat that are settled.
    at: [usize; MAXP],
    /// Lines used up already.
    done: [[u64; 14]; MAXP],
    known: Known,
    /// Books still to be paid.
    pay: [i16; 4],
    /// Hexes built on in this turn.
    built: Mask,
    /// Turns played, those at the last halt, and the round whose actions have begun.
    turns: u16,
    halt: u16,
    round: u8,
    /// The last line used in this turn, and whose turn it is.
    last: usize,
    player: usize,
    /// The bridge of the action is still to be built.
    span: bool,
    /// Terrain a hex is to have after spades that go only part of the way.
    want: (usize, u8),
    /// Actions that were guessed, to be weighed at the end.
    guess: Vec<u16>,
}

impl World {
    fn is_done(&self, q: usize, i: usize) -> bool {
        self.done[q][i / 64] >> (i % 64) & 1 == 1
    }
    fn use_up(&mut self, q: usize, i: usize) {
        self.done[q][i / 64] |= 1 << (i % 64);
        self.last = self.last.max(i);
    }

    // ---- names of tiles ----
    fn fix_comp(&mut self, place: usize, c: usize) -> bool {
        let x = self.setup.competencies[place] as usize;
        if x == c {
            self.known.comps |= 1 << c;
            return true;
        }
        if (self.known.comps >> x | self.known.comps >> c) & 1 == 1 {
            return false;
        }
        let other = self.setup.competencies.iter().position(|&t| t as usize == c);
        self.setup.competencies[place] = c as u8;
        (self.st.comp_at[c], self.st.comp_left[c]) = (place as u8, 4);
        if let Some(p) = other {
            self.setup.competencies[p] = x as u8;
            self.st.comp_at[x] = p as u8;
        } else {
            (self.st.comp_at[x], self.st.comp_left[x]) = (NONE, 0);
        }
        self.known.comps |= 1 << c;
        true
    }

    fn fix_innov(&mut self, class: u8, c: usize) -> bool {
        if self.known.innov >> c & 1 == 1 {
            return self.st.innov_at[c] == class;
        }
        let n = self.setup.cfg.players;
        let at = |p: usize| innovation_cost_class(n, p);
        let here = self.setup.innovations.iter().position(|&t| t as usize == c);
        if here.map_or(false, |p| at(p) == class) {
            self.known.innov |= 1 << c;
            return true;
        }
        let Some(p) = (0..self.setup.innovations.len())
            .find(|&p| at(p) == class && self.known.innov >> self.setup.innovations[p] & 1 == 0)
        else {
            return false;
        };
        let x = self.setup.innovations[p] as usize;
        self.setup.innovations[p] = c as u8;
        self.st.innov_at[c] = class;
        if let Some(o) = here {
            self.setup.innovations[o] = x as u8;
            self.st.innov_at[x] = at(o);
        } else {
            self.st.innov_at[x] = NONE;
        }
        self.known.innov |= 1 << c;
        true
    }

    /// The bonus tile `b` lies there with so many coins.
    fn fix_bonus(&mut self, b: usize, coins: i16) -> bool {
        let there = |w: &World, x: usize| w.st.bonus >> x & 1 == 1 && w.st.bonus_coins[x] as i16 == coins;
        if self.known.bonus >> b & 1 == 1 {
            return there(self, b);
        }
        if !there(self, b) {
            let Some(x) = (0..XBONUS).find(|&x| self.known.bonus >> x & 1 == 0 && there(self, x)) else { return false };
            let p = self.setup.bonus.iter().position(|&t| t as usize == x).unwrap();
            let other = self.setup.bonus.iter().position(|&t| t as usize == b);
            self.setup.bonus[p] = b as u8;
            self.st.bonus_coins.swap(b, x);
            if let Some(o) = other {
                self.setup.bonus[o] = x as u8;
            } else {
                self.st.bonus = self.st.bonus & !(1 << x) | 1 << b;
            }
        }
        self.known.bonus |= 1 << b;
        true
    }

    fn fix_palace(&mut self, tile: usize) -> bool {
        if self.known.palaces >> tile & 1 == 1 {
            return self.st.palaces >> tile & 1 == 1;
        }
        if self.st.palaces >> tile & 1 == 0 {
            let Some(x) = (1..=XPALACES).find(|&x| self.st.palaces >> x & 1 == 1 && self.known.palaces >> x & 1 == 0) else {
                return false;
            };
            let p = self.setup.palaces.iter().position(|&t| t as usize == x).unwrap();
            self.setup.palaces[p] = tile as u8;
            self.st.palaces = self.st.palaces & !(1 << x) | 1 << tile;
        }
        self.known.palaces |= 1 << tile;
        true
    }

    fn fix_round(&mut self, r: usize, t: u8) -> bool {
        let x = self.setup.round_tiles[r];
        if x != t {
            if self.known.rounds >> r & 1 == 1 {
                return false;
            }
            if let Some(o) = self.setup.round_tiles.iter().position(|&y| y == t) {
                if self.known.rounds >> o & 1 == 1 {
                    return false;
                }
                self.setup.round_tiles[o] = x;
            }
            self.setup.round_tiles[r] = t;
            self.st.round_tiles = self.setup.round_tiles;
            if self.setup.cfg.players == 2 {
                self.st.ghost = [2; 4];
                for r in 0..5 {
                    let t = &ROUND_TILES[self.setup.round_tiles[r] as usize];
                    self.st.ghost[t.disc] += t.per;
                }
            }
        }
        self.known.rounds |= 1 << r;
        true
    }

    /// The same in the middle of a turn.
    fn key_now(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.key(), self.done, self.pay, self.span, self.want, self.last, self.turns).hash(&mut h);
        (self.st.set_bonus, self.st.set_faction, self.st.colors, self.st.factions).hash(&mut h);
        for t in self.st.tasks() {
            (t.kind, t.who, t.a, t.b, t.c, t.d).hash(&mut h);
        }
        h.finish()
    }

    /// Everything that will matter from here on.
    fn key(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let s = &self.st;
        (s.terr, s.kinds, s.neutral, s.annex, s.city).hash(&mut h);
        let mut bridges: Vec<_> = (0..s.n_bridge as usize).map(|i| (s.bridge[i], s.bridge_owner[i])).collect();
        bridges.sort_unstable();
        (bridges, s.white, s.fresh).hash(&mut h);
        (s.order, s.next_order, s.n_passed, s.round, s.phase, s.used_power, s.used_book).hash(&mut h);
        (s.innov_at, s.comp_at, s.comp_left, s.palaces, s.bonus, s.bonus_coins, s.city_left, s.slots, s.top12).hash(&mut h);
        (s.round_tiles, s.final_tile, self.known, self.at).hash(&mut h);
        for p in &s.p[..s.n()] {
            (p.occ, p.vp, p.coins, p.tools, p.books, p.scholars, p.deployed, p.bowl, p.sail, p.tf, p.sci).hash(&mut h);
            (p.keys, p.cities, p.cnt, p.palace, p.palace_on, p.bonus, p.comps, p.innov, p.annex, p.bridges).hash(&mut h);
            (p.used, p.locks, p.chrono, p.libella, p.future, p.profit, p.passed).hash(&mut h);
        }
        h.finish()
    }
}

/// Why the worlds that came furthest were given up.
#[derive(Default)]
struct Fail {
    /// Look at them closely: the world being followed, and how those that were given up
    /// at the furthest move came there.
    debug: bool,
    trace: bool,
    /// Only what is certain speaks against a tile.
    sure: bool,
    last: usize,
    now: Option<Box<World>>,
    tail: Vec<String>,
    /// Turns played in the world at hand, and most of all.
    turn: u16,
    turns: u16,
    mv: u16,
    why: BTreeMap<String, usize>,
    most: usize,
    cut: usize,
}

impl Fail {
    /// How this world came here.
    fn look(&mut self, w: &World) {
        let mut st = State::from_setup(&w.setup);
        for (i, &a) in w.acts.iter().enumerate() {
            let a = a as usize;
            let who = if a >= PATCH { a >> 10 & 7 } else { st.to_move() };
            let what = if a >= PATCH { format!("convert {} x{} late {}", a >> 5 & 31, a & 31, a >> 13 & 1) } else { describe(&st, a) };
            if i + self.last.max(14) > w.acts.len() {
                self.tail.push(format!("   {i} s{who} {what}  {:?}", row_of(&st, who)));
            }
            if st.over() || a < PATCH && { let mut l = vec![]; st.legal(&mut l); !l.contains(&(a as u16)) } {
                self.tail.push("   which is not legal here".into());
                return;
            }
            if a >= PATCH && !st.clone().patch(a) {
                self.tail.push("   which is not possible here".into());
                return;
            }
            st.apply(a);
        }
        if !st.over() {
            let mut l = vec![];
            st.legal(&mut l);
            let t = st.top();
            self.tail.push(format!("   now s{} {:?} {:?}", t.who, t, row_of(&st, t.who as usize)));
            let names = |m: Mask| Bits(m).map(name).collect::<Vec<_>>().join(" ");
            for q in 0..st.n() {
                let p = &st.p[q];
                let kinds: Vec<String> = Bits(p.occ).map(|x| format!("{}{}", name(x), st.kind_at(x).map_or("?", |k| ["w", "g", "s", "u", "P", "t", "m"][k]))).collect();
                let bridges: Vec<String> =
                    (0..st.n_bridge as usize).filter(|&i| st.bridge_owner[i] as usize == q).map(|i| format!("{}-{}", name(st.bridge[i].0 as usize), name(st.bridge[i].1 as usize))).collect();
                self.tail.push(format!(
                    "   s{q} {}: {} | bridges {} | projections {} | sailing {} | reach {}",
                    FACTION_NAMES[p.faction as usize],
                    kinds.join(" "),
                    bridges.join(" "),
                    names(p.chrono),
                    p.sail,
                    names(st.reach(q))
                ));
            }
            self.tail.push(format!("   {}", l.iter().map(|&a| describe(&st, a as usize)).collect::<Vec<_>>().join(", ")));
        }
    }

    fn note(&mut self, mv: u16, why: String) {
        if self.trace {
            let last = self.now.as_ref().map_or(vec![], |w| {
                let mut st = State::from_setup(&w.setup);
                w.acts
                    .iter()
                    .map(|&a| {
                        let s = if a as usize >= PATCH { "convert".into() } else { format!("s{} {}", st.to_move(), describe(&st, a as usize)) };
                        st.apply(a as usize);
                        s
                    })
                    .collect::<Vec<_>>()
            });
            println!("turn {} move {mv}: {why}   <- {}", self.turn, last[last.len().saturating_sub(6)..].join(", "));
        }
        if (self.turn, mv) > (self.turns, self.mv) {
            (self.turns, self.mv) = (self.turn, mv);
            self.why.clear();
            self.tail.clear();
        }
        let mv = if self.turn == self.turns { mv } else { 0 };
        if self.debug && mv == self.mv && !self.why.contains_key(&why) && self.why.len() < 3 {
            if let Some(w) = self.now.take() {
                self.tail.push(format!(" --- {why}"));
                self.look(&w);
                self.now = Some(w);
            }
        }
        if mv == self.mv && (self.why.len() < 12 || self.why.contains_key(&why)) {
            *self.why.entry(why).or_default() += 1;
        }
    }
}

fn row_of(st: &State, q: usize) -> Row {
    let p = &st.p[q];
    let mut r = [0; 15];
    (r[0], r[1], r[2], r[3]) = (p.vp, p.coins, p.tools, p.scholars as i16);
    for d in 0..4 {
        r[4 + d] = p.books[d] as i16;
        r[11 + d] = p.sci[d] as i16;
    }
    for k in 0..3 {
        r[8 + k] = p.bowl[k] as i16;
    }
    r
}

const ROW: [&str; 15] = ["vp", "coins", "tools", "scholars", "b0", "b1", "b2", "b3", "I", "II", "III", "l0", "l1", "l2", "l3"];

/// What the engine has more or less than the log.
fn differ(st: &State, q: usize, now: &Row) -> Option<String> {
    let r = row_of(st, q);
    (r != *now).then(|| {
        let mut s = format!("seat {q}:");
        for k in 0..15 {
            if r[k] != now[k] {
                s += &format!(" {} {:+}", ROW[k], r[k] - now[k]);
            }
        }
        s
    })
}

const BUILDINGS: [&str; 5] = ["Workshop", "Guild", "School", "University", "Palace"];

impl Game {
    /// The end of what can belong to the turn of `q`: the next power from a neighbour, or the next phase.
    fn bound(&self, q: usize, from: usize) -> usize {
        (from..self.q[q].len()).find(|&i| matches!(self.q[q][i].class, Leech | Phase)).unwrap_or(self.q[q].len())
    }

    /// Lines that may tell of the decision at hand.
    fn range(&self, w: &World, q: usize) -> (usize, usize) {
        let r = w.st.round as usize;
        let end = self.q[q].len();
        match w.st.phase {
            PH_SETUP => (w.at[q], self.income[q][1].min(end)),
            PH_INCOME => (self.income[q][r].min(end), self.action[q][r].min(end)),
            PH_SCIENCE => (self.science[q][r].min(end), self.income[q][r + 1].min(end)),
            _ => (w.at[q], self.bound(q, w.at[q])),
        }
    }

    /// The first line that is not used up and tells of the decision at hand.
    fn find(&self, w: &World, q: usize, fits: impl Fn(&Ev) -> bool) -> Option<usize> {
        let (lo, hi) = self.range(w, q);
        for i in lo..hi {
            let e = &self.q[q][i];
            if w.is_done(q, i) {
                continue;
            }
            if fits(e) {
                return Some(i);
            }
            // a city over the river may be founded before what the action itself brings
            if e.class == Start && !matches!(e.op.as_str(), "build" | "terraform" | "city_river") {
                return None;
            }
        }
        None
    }

    fn find_op(&self, w: &World, q: usize, ops: &[&str]) -> Option<usize> {
        self.find(w, q, |e| ops.contains(&e.op.as_str()))
    }

    /// Is there a line still to come in which somebody changes or builds on this land?
    fn later_use(&self, w: &World, x: usize) -> bool {
        (0..self.n).any(|q| {
            (w.at[q]..self.q[q].len()).any(|i| {
                let e = &self.q[q][i];
                e.hex == x && !w.is_done(q, i) && matches!(e.op.as_str(), "build" | "place" | "terraform" | "place_guild" | "book_home")
            })
        })
    }

    /// Bridges between land that is the player's already or will be; all if there are none.
    fn likely_bridges(&self, w: &World, q: usize, acts: Vec<usize>) -> Vec<usize> {
        let mut own = w.st.p[q].occ;
        for e in &self.q[q] {
            if e.hex < N && matches!(e.op.as_str(), "build" | "place" | "place_guild" | "book_home" | "terraform") {
                own |= bit(e.hex);
            }
        }
        let good: Vec<usize> = acts
            .iter()
            .copied()
            .filter(|&a| {
                let i = a % N;
                own >> i & 1 == 1 && bridge_target(i, a / N - H_BRIDGE).map_or(false, |j| own >> j & 1 == 1)
            })
            .collect();
        if good.is_empty() { acts } else { good }
    }

    /// Make the conversions told before line `i`.
    fn convert_until(&self, w: &mut World, q: usize, i: usize) -> bool {
        for k in w.at[q]..i {
            if self.q[q][k].class == Conv && !w.is_done(q, k) {
                w.use_up(q, k);
                for code in codes(&self.q[q][k], q) {
                    if !w.st.patch(code) {
                        return false;
                    }
                    w.acts.push(code as u16);
                }
            }
        }
        true
    }

    /// Levels the player has at the end of these lines.
    fn target(&self, w: &World, q: usize) -> [i16; 4] {
        let (lo, hi) = self.range(w, q);
        let r = &self.q[q][hi.max(lo + 1).min(self.q[q].len()) - 1].now;
        [r[11], r[12], r[13], r[14]]
    }

    // ---- what the later lines tell of a tile ----
    /// All that the income phase of round `r` brought a seat, and whether a level was among it.
    fn income_line(&self, q: usize, r: usize) -> Option<(Goods, bool)> {
        let (a, b) = (self.income[q][r], self.action[q][r]);
        if a == usize::MAX || b == usize::MAX {
            return None;
        }
        let (mut g, mut level) = (Goods::default(), false);
        for e in self.q[q][a..b].iter().filter(|e| e.label == "Income_Phase") {
            // books without `any` are what was chosen for it
            g.vp += e.gain.vp;
            g.coins += e.gain.coins;
            g.tools += e.gain.tools;
            g.scholars += e.gain.scholars;
            g.power += e.gain.power;
            g.any += e.gain.any;
            level |= e.op == "gain_levels";
        }
        Some((g, level))
    }

    /// The lines that belong to the action of line `i`.
    fn after(&self, q: usize, i: usize) -> impl Iterator<Item = &Ev> {
        self.q[q][i + 1..].iter().take_while(|e| !matches!(e.class, Start | Decline | Phase))
    }

    /// Can the competency taken with line `i` be `c`, after all that comes later? `sure`: only
    /// what follows for certain; otherwise an action never used speaks against the tile.
    fn fits_comp(&self, q: usize, i: usize, c: usize, sure: bool) -> bool {
        let lines = &self.q[q];
        let rounds = || (1..=6).filter(|&r| self.income[q][r] != usize::MAX && self.income[q][r] > i).filter_map(|r| self.income_line(q, r));
        let tile = |k: usize, vp: i16| self.after(q, k).any(|e| e.label == "Competency_Tile" && e.gain.vp >= vp);
        let used = |f: &dyn Fn(&Goods) -> bool| lines[i..].iter().any(|e| e.label == "Competency_Action" && f(&e.gain));
        let mut later = i + 1..lines.len();
        match c {
            CP_TOOL_LEVEL => rounds().all(|(g, level)| level && g.tools >= 1),
            CP_VP_COINS => rounds().all(|(g, _)| g.vp >= 3 && g.coins >= 2),
            CP_BOOK_POWER => rounds().all(|(g, _)| g.any >= 1),
            CP_POWER => sure || used(&|g| g.power > 0),
            CP_GUILDS => sure || used(&|g| g.vp > 0),
            CP_SEND => later.all(|k| !matches!(lines[k].op.as_str(), "scholar" | "scholar_back") || tile(k, 2)),
            CP_CITY => later.all(|k| {
                let cities = lines[..k].iter().filter(|e| e.op == "city").count() as i16;
                lines[k].op != "pass" || tile(k, 2 * cities)  || cities == 0
            }),
            CP_LOWEST => later.all(|k| {
                let low = lines[k - 1].now[11..].iter().copied().min().unwrap();
                lines[k].op != "pass" || low == 0 || tile(k, low)
            }),
            CP_BORDER => later.all(|k| {
                !matches!(lines[k].op.as_str(), "build" | "place") || lines[k].hex >= N || map(self.side.unwrap()).border >> lines[k].hex & 1 == 0 || tile(k, 3)
            }),
            _ => true,
        }
    }

    /// Can the bonus tile that seat `q` has from line `i` on be `b`?
    fn fits_bonus(&self, q: usize, i: usize, b: usize, sure: bool) -> bool {
        let lines = &self.q[q];
        let Some(r) = (1..=6).find(|&r| self.income[q][r] != usize::MAX && self.income[q][r] > i) else { return true };
        let Some((g, level)) = self.income_line(q, r) else { return true };
        let a = self.action[q][r];
        let pass = (a..lines.len()).find(|&k| lines[k].op == "pass").unwrap_or(lines.len() - 1);
        let end = (pass + 1..lines.len()).find(|&k| matches!(lines[k].class, Start | Phase | Decline)).unwrap_or(lines.len());
        // the tiles that show themselves in use
        let mut shown = None;
        for k in a..end {
            let e = &lines[k];
            shown = match (e.op.as_str(), e.label.as_str()) {
                ("gain", "Bonus_Card") if e.gain.spades > 0 => Some(RB_SPADE),
                ("gain", "Bonus_Card") if e.gain.bridges > 0 => Some(RB_BRIDGE),
                ("levels", "Bonus_card_action") => Some(RB_LEVEL),
                ("gain_levels", "Bonus_Card") => Some(RB_SCHOOL),
                ("project", "Bonus_Card") => Some(RB_CHRONO),
                _ => shown,
            };
        }
        if let Some(x) = shown {
            return b == x as usize;
        }
        let tile = |k: usize, vp: i16| self.after(q, k).any(|e| e.label == "Bonus_Card" && e.gain.vp == vp);
        let points = |op: &str, what: &str, vp: i16| (a..end).all(|k| lines[k].op != op || !what.is_empty() && lines[k].what != what || tile(k, vp));
        let (c, t, s, _, k) = BONUS_INCOME[b];
        if g.coins < c || g.tools < t || g.any < k as i16 || g.scholars < s as i16 && lines[a].now[3] + 1 < 7 && !sure {
            return false;
        }
        match b as u8 {
            RB_SPADE | RB_BRIDGE | RB_LEVEL | RB_CHRONO => sure,
            RB_SCHOOL => sure,
            RB_SEND => points("scholar", "", 2) && points("scholar_back", "", 2),
            RB_GUILD => points("upgrade", "Guild", 3),
            RB_WORKSHOPS => level,
            _ => true,
        }
    }

    /// Can the innovation bought with line `i` be `c`?
    fn fits_innov(&self, q: usize, i: usize, c: usize, sure: bool) -> bool {
        let lines = &self.q[q];
        let rounds = || (1..=6).filter(|&r| self.income[q][r] != usize::MAX && self.income[q][r] > i).filter_map(|r| self.income_line(q, r));
        let used = |f: &dyn Fn(&Goods) -> bool| lines[i + 1..].iter().any(|e| e.class == Start && e.label == "Innovation_Tile" && f(&e.gain));
        let neutral = self.same_spades(q, i + 1).any(|k| matches!(lines[k].op.as_str(), "neutral" | "decline_neutral"));
        match c {
            IN_WORKSHOP => neutral && rounds().all(|(g, _)| g.tools >= 3),
            IN_GUILD => neutral && rounds().all(|(g, _)| g.coins >= 5),
            IN_UNIVERSITY => neutral && rounds().all(|(g, _)| g.vp >= 2),
            IN_SCHOOL | IN_PALACE | IN_MONUMENT => neutral,
            IN_DEUS => (sure || used(&|g| g.spades > 0)) && !neutral,
            IN_PROF => (sure || used(&|g| g.scholars > 0)) && !neutral,
            _ => !neutral,
        }
    }

    // ---- the beginning ----
    fn mode(&self) -> Option<u8> {
        if self.standard {
            return Some(DRAFT_STANDARD);
        }
        [DRAFT_REVERSE, DRAFT_DRAFTING, DRAFT_SNAKE_LAST, DRAFT_SNAKE].into_iter().find(|&m| {
            let cfg = Config::base(self.n as u8, m, 0);
            self.picks.len() == 4 * self.n
                && self.picks.iter().enumerate().all(|(i, &(q, kind, _))| {
                    let (s, stage) = draft_picker(cfg, i).unwrap();
                    s as usize == q && (stage == STAGE_ANY || (stage == STAGE_BONUS) == (kind == 3))
                })
        })
    }

    /// Round tiles that agree with the science bonuses of round `r` (1..=5).
    fn round_tiles(&self, r: usize) -> Vec<u8> {
        (0..NROUND as u8)
            .filter(|&t| {
                let tile = &ROUND_TILES[t as usize];
                (0..self.n).all(|q| {
                    let at = self.science[q][r];
                    if at == usize::MAX {
                        return true;
                    }
                    let end = self.income[q][r + 1].min(self.q[q].len());
                    let mut got = Goods::default();
                    for e in &self.q[q][at..end] {
                        if e.label == "Science_Bonuses" {
                            let g = &e.gain;
                            got.scholars += g.scholars;
                            got.power += g.power;
                            got.coins += g.coins;
                            got.tools += g.tools;
                            got.any += g.any;
                            got.spades += g.spades;
                        }
                    }
                    let level = self.q[q][at].now[11 + tile.disc] + if self.factions[q] == BLESSED { 3 } else { 0 };
                    let k = level / tile.per as i16;
                    let mut due = Goods::default();
                    match tile.reward {
                        RW_SCHOLAR => {
                            // the supply may have run out
                            due.scholars = got.scholars;
                            if got.scholars > k {
                                return false;
                            }
                            if got.scholars < k && got != due {
                                return false;
                            }
                            if got.scholars < k && self.q[q][at].now[3] < 1 {
                                return false;
                            }
                        }
                        RW_POWER4 => due.power = 4 * k,
                        RW_POWER3 => due.power = 3 * k,
                        RW_BOOK => due.any = k,
                        RW_SPADE => due.spades = k,
                        RW_COIN => due.coins = k,
                        _ => due.tools = k,
                    }
                    got == due
                })
            })
            .collect()
    }

    /// Do the points for the tile of round `r` agree with these events?
    fn scored(&self, r: usize, tiles: &[(u8, i16)]) -> bool {
        (0..self.n).all(|q| {
            let a = self.action[q][r];
            if a == usize::MAX {
                return true;
            }
            let end = self.science[q][r].min(self.q[q].len());
            let lines = &self.q[q][a..end];
            let got: i16 = lines.iter().filter(|e| e.label == "Scoring_Tile").map(|e| e.gain.vp).sum();
            // points for certain, and for buildings of unknown kind
            let (mut due, mut more) = (0, 0);
            for e in lines {
                let op = e.op.as_str();
                for &(ev, vp) in tiles {
                    let k = match ev {
                        EV_WORKSHOP => matches!(op, "build" | "place" | "book_home") as i16,
                        EV_GUILD => (matches!(op, "upgrade" | "upgrade_free") && e.what == "Guild" || matches!(op, "place_guild" | "down" | "book_guild")) as i16,
                        EV_SCHOOL => (op == "upgrade" && e.what == "School") as i16,
                        EV_BIG => (op == "upgrade" && matches!(e.what.as_str(), "Palace" | "University")) as i16,
                        EV_CITY => (e.label == "City_tile" && op == "gain") as i16,
                        EV_TRACK => matches!(op, "sail" | "terra" | "sail_free" | "terra_free") as i16,
                        EV_INNOVATION => (op == "innovation") as i16,
                        EV_BORDER => (matches!(op, "build" | "place" | "book_home") && e.hex < N && map(self.side.unwrap()).border >> e.hex & 1 == 1) as i16,
                        EV_SPADE if op == "terraform" => spades_between(e.a, e.b) as i16,
                        _ => 0,
                    };
                    // a free Guild of the book action has a line of its own as well
                    due += if op == "book_guild" { 0 } else { k * vp };
                    if op == "neutral" && !matches!(ev, EV_SPADE | EV_CITY | EV_TRACK | EV_INNOVATION | EV_LEVEL) {
                        more += vp;
                    }
                }
            }
            for &(ev, vp) in tiles {
                if ev == EV_LEVEL {
                    let sum = |e: &Ev| e.now[11..].iter().sum::<i16>();
                    due += vp * (sum(lines.last().unwrap()) - sum(&lines[0]));
                }
            }
            due <= got && got <= due + more
        })
    }

    fn start(&self, seed: u64) -> Result<Vec<World>, String> {
        let mode = self.mode().ok_or("the order of the draft is not known")?;
        let n = self.n;
        let mut rng = Rng::new(seed);
        let side = self.side.ok_or("first buildings fit neither side of the map")?;
        let exp = self.exp as u8;
        let cfg = Config { players: n as u8, draft: mode, map: side, exp };
        let mut s = Setup::random(cfg, &mut rng);
        s.area_tile = self.area_tile;
        let picked = |kind: u8| -> Vec<u8> { self.picks.iter().filter(|p| p.1 == kind).map(|p| p.2).collect() };
        let fill = |rng: &mut Rng, mut v: Vec<u8>, from: Vec<u8>, k: usize| -> Vec<u8> {
            for i in rng.sample(from.len(), from.len()) {
                if v.len() < k && !v.contains(&from[i]) {
                    v.push(from[i]);
                }
            }
            v
        };
        // the same for what is on offer in the draft; `first` is the number of the first weight
        let behind = &BEHIND[(n > 2) as usize];
        let left = |rng: &mut Rng, mut v: Vec<u8>, from: Vec<u8>, k: usize, w: &[f32], first: usize| -> Vec<u8> {
            let of = |x: u8| w.get(x as usize - first).copied().unwrap_or(15.0);
            while v.len() < k {
                let open: Vec<u8> = from.iter().copied().filter(|x| !v.contains(x)).collect();
                let mut at = rng.unit() * open.iter().map(|&x| of(x)).sum::<f32>();
                let x = open.iter().copied().find(|&x| {
                    at -= of(x);
                    at < 0.0
                });
                v.push(x.unwrap_or(open[0]));
            }
            v
        };
        let upto = |k: usize| (0..k as u8).collect::<Vec<u8>>();
        let (factions, bonus, books) = if self.exp { (XFACTIONS, XBONUS, XBOOKACT) } else { (NFACTIONS, NBONUS, NBOOKACT) };
        let palaces: Vec<u8> = (1..=if self.exp { XPALACES as u8 } else { 16 }).filter(|&p| p != 17).collect();
        let mut used: Vec<u8> = vec![];
        for e in self.q.iter().flatten() {
            if let Some(k) = book_of(e) {
                if !used.contains(&(k as u8)) {
                    used.push(k as u8);
                }
            }
        }
        if used.len() > 3 {
            return Err("more than three kinds of book actions".into());
        }
        s.book_actions = fill(&mut rng, used, upto(books), 3).try_into().unwrap();
        let mut known = Known::default();
        let mut setups = vec![];
        if mode == DRAFT_STANDARD {
            let mut f = [NONE; 7];
            for q in 0..n {
                f[self.homes[q] as usize] = self.factions[q];
            }
            let rest = fill(&mut rng, vec![], upto(factions).into_iter().filter(|x| !f.contains(x)).collect(), 7);
            let mut rest = rest.into_iter();
            s.factions = f.iter().map(|&x| if x == NONE { rest.next().unwrap() } else { x }).collect();
            // the bonus tile of a set shows in the first income
            let mut sets: Vec<Vec<u8>> = vec![vec![]];
            for q in 0..n {
                let ok = |b: u8| self.fits_bonus(q, 0, b as usize, true);
                sets = sets
                    .iter()
                    .flat_map(|v| {
                        (0..bonus as u8).filter(|&b| ok(b) && !v.contains(&b)).map(|b| [v.clone(), vec![b]].concat()).collect::<Vec<_>>()
                    })
                    .collect();
            }
            for v in sets {
                let mut b = [NONE; 7];
                for q in 0..n {
                    b[self.homes[q] as usize] = v[q];
                }
                let rest = fill(&mut rng, vec![], upto(bonus).into_iter().filter(|x| !b.contains(x)).collect(), NBONUS);
                let mut rest = rest.into_iter();
                let mut all: Vec<u8> = b.iter().map(|&x| if x == NONE { rest.next().unwrap() } else { x }).collect();
                while all.len() < NBONUS {
                    all.push(rest.next().unwrap());
                }
                let mut s = s.clone();
                s.bonus = all;
                let mut k = known;
                k.bonus = v.iter().fold(0, |m, &x| m | 1 << x);
                k.palaces = 1 << 17;
                setups.push((s, k));
            }
        } else {
            s.factions = left(&mut rng, picked(1), upto(factions), n + 1, behind[0], 0);
            s.colors = left(&mut rng, picked(0), upto(7), 6, behind[1], 0);
            s.palaces = left(&mut rng, picked(2), palaces, n + 1, behind[2], 1);
            s.bonus = fill(&mut rng, picked(3), upto(bonus), n + 3);
            known.bonus = picked(3).iter().fold(0, |m, &x| m | 1 << x);
            known.palaces = picked(2).iter().fold(0, |m, &x| m | 1 << x);
            setups.push((s, known));
        }
        Ok(setups
            .into_iter()
            .map(|(setup, known)| {
                let st = State::from_setup(&setup);
                let mut w = World {
                    setup,
                    st,
                    acts: vec![],
                    at: [0; MAXP],
                    done: [[0; 14]; MAXP],
                    known,
                    pay: [0; 4],
                    built: 0,
                    turns: 0,
                    halt: u16::MAX,
                    round: 0,
                    last: 0,
                    player: 0,
                    span: false,
                    want: (N, 0),
                    guess: vec![],
                };
                for r in 1..=5 {
                    if let [t] = self.round_tiles(r)[..] {
                        w.fix_round(r - 1, t);
                    }
                }
                w
            })
            .collect())
    }

    /// The move of the next action of anybody.
    fn next_start(&self, w: &World) -> u16 {
        (0..self.n)
            .filter_map(|q| (w.at[q]..self.q[q].len()).find(|&i| self.q[q][i].class == Start && !w.is_done(q, i)).map(|i| self.q[q][i].mv))
            .min()
            .unwrap_or(u16::MAX)
    }

    // ---- a halt: the next turn begins, or the game is over ----
    fn halt(&self, mut w: World, out: &mut Vec<World>, fail: &mut Fail) {
        fail.turn = w.turns;
        if fail.debug {
            fail.now = Some(Box::new(w.clone()));
        }
        let n = self.n;
        if w.st.over() {
            for q in 0..n {
                if w.st.p[q].vp != self.scores[q] {
                    let v: Vec<i16> = (0..n).map(|q| w.st.p[q].vp - self.scores[q]).collect();
                    let parts: Vec<_> = (0..n).map(|q| w.st.final_parts[q]).collect();
                    let areas: Vec<_> = (0..n).map(|q| w.st.area(q)).collect();
                    return fail.note(u16::MAX, format!("final points {v:?} parts {parts:?} areas {areas:?} in the log {:?}", self.areas));
                }
                if self.areas[q] >= 0 && self.areas[q] != w.st.area(q) as i16 {
                    return fail.note(u16::MAX, format!("area of seat {q}: {} in the log {}", w.st.area(q), self.areas[q]));
                }
            }
            out.push(w);
            return;
        }
        w.halt = w.turns;
        let r = w.st.round;
        let who = w.st.to_move();
        if w.round != r {
            for q in 0..n {
                let a = self.action[q][r as usize];
                if a == usize::MAX {
                    return fail.note(self.q[q].last().map_or(0, |e| e.mv), format!("round {r} is not in the log"));
                }
                let mv = self.q[q][a].mv;
                for i in w.at[q]..a {
                    let e = &self.q[q][i];
                    if !w.is_done(q, i) && matches!(e.class, Start | Sub | Conv) && !(e.op == "take_bonus") {
                        return fail.note(e.mv, format!("before round {r}: {} {} is left over", e.op, e.label));
                    }
                }
                if let Some(d) = differ(&w.st, q, &self.q[q][a].now) {
                    return fail.note(mv, format!("at the start of round {r}: {d}"));
                }
                w.at[q] = a + 1;
            }
            w.round = r;
        } else {
            let next = self.next_start(&w);
            for q in (0..n).filter(|&q| q != w.player) {
                let mut end = w.at[q];
                for i in w.at[q]..self.q[q].len() {
                    let e = &self.q[q][i];
                    match e.class {
                        Leech if e.mv < next && e.hex < N && w.built >> e.hex & 1 == 1 => {
                            if !w.is_done(q, i) && !(e.op == "leech" && e.gain.power == 1) {
                                return fail.note(e.mv, format!("seat {q} was not asked: {} {} power", e.op, e.gain.power));
                            }
                            end = i + 1;
                        }
                        Info | Decline => {}
                        _ => break,
                    }
                }
                w.at[q] = end;
                if end > 0 {
                    let e = &self.q[q][end - 1];
                    if let Some(d) = differ(&w.st, q, &e.now) {
                        return fail.note(e.mv, format!("power for a neighbour: {d}"));
                    }
                }
            }
        }
        (w.built, w.player, w.last, w.want) = (0, who, w.at[who], (N, 0));
        if w.known.rounds >> (r - 1) & 1 == 1 {
            return out.push(w);
        }
        // the tile of this round is not known yet
        if r < 6 {
            let all = self.round_tiles(r as usize);
            let fit: Vec<u8> = all.iter().copied().filter(|&t| self.scored(r as usize, &[(ROUND_TILES[t as usize].event, ROUND_TILES[t as usize].vp)])).collect();
            if all.is_empty() {
                fail.note(self.q[who].get(w.at[who]).map_or(0, |e| e.mv), format!("no tile fits the science bonuses of round {r}"));
            }
            for t in if fit.is_empty() { all } else { fit } {
                let mut v = w.clone();
                if v.fix_round(r as usize - 1, t) {
                    out.push(v);
                }
            }
        } else {
            let pair = |t: u8, f: u8| self.scored(6, &[(ROUND_TILES[t as usize].event, ROUND_TILES[t as usize].vp), FINAL_TILES[f as usize]]);
            let any = (0..NROUND as u8).any(|t| (0..NFINAL as u8).any(|f| pair(t, f)));
            let mut seen = vec![];
            for t in 0..NROUND as u8 {
                let e = ROUND_TILES[t as usize].event;
                let mut v = w.clone();
                if seen.contains(&e) || !v.fix_round(5, t) {
                    continue;
                }
                seen.push(e);
                for f in 0..NFINAL as u8 {
                    let ev = FINAL_TILES[f as usize].0;
                    if (if ev == EV_BORDER { EV_WORKSHOP } else { ev }) == e || any && !pair(t, f) {
                        continue;
                    }
                    let mut v = v.clone();
                    (v.setup.final_tile, v.st.final_tile) = (f, f);
                    out.push(v);
                }
            }
        }
    }

    // ---- one decision ----
    fn step(&self, w: World, out: &mut Vec<World>, fail: &mut Fail) {
        fail.turn = w.turns;
        if fail.debug {
            fail.now = Some(Box::new(w.clone()));
        }
        let t = w.st.top();
        let q = t.who as usize;
        let mv = |w: &World| self.q[q].get(w.at[q].max(if q == w.player { w.last } else { 0 })).map_or(0, |e| e.mv);
        let mut legal = vec![];
        w.st.legal(&mut legal);
        let can = |a: usize| legal.contains(&(a as u16));
        let all = |f: &dyn Fn(usize) -> bool| legal.iter().map(|&a| a as usize).filter(|&a| f(a)).collect::<Vec<usize>>();
        // take these actions, with these lines used up; `guess`: nothing tells which it is
        let mut go = |w: &World, acts: Vec<usize>, lines: &[usize], guess: bool, fail: &mut Fail| {
            if acts.is_empty() {
                fail.note(lines.first().map_or(0, |&i| self.q[q][i].mv), format!("nothing left to choose in task {}", t.kind));
            }
            let many = guess && acts.len() > 1;
            for a in acts {
                let mut v = w.clone();
                for &i in lines {
                    if !self.convert_until(&mut v, q, i) {
                        fail.note(self.q[q][i].mv, "conversion not possible".into());
                        return;
                    }
                    v.use_up(q, i);
                }
                if many {
                    v.guess.push(v.acts.len() as u16);
                }
                self.act(v, a, out, fail);
            }
        };
        match t.kind {
            T_DRAFT => {
                let Some(&(s, kind, x)) = self.picks.get(t.a as usize) else { return fail.note(0, "a pick is missing".into()) };
                let a = match kind {
                    0 => A_COLOR + x as usize,
                    1 => FACTIONS.act(x as usize),
                    2 => PALACES.act(x as usize - 1),
                    _ => BONUSES.act(x as usize),
                };
                if s != q || !can(a) {
                    return fail.note(0, format!("pick {} of seat {s} is not possible for seat {q}", t.a));
                }
                go(&w, vec![a], &[], false, fail);
            }
            T_PLACE => match self.find_op(&w, q, &["place"]) {
                Some(i) => {
                    let e = &self.q[q][i];
                    let a = if e.what == "Workshop" { H_TB } else { H_PLACE } * N + e.hex;
                    go(&w, vec![a], &[i], false, fail);
                }
                None => fail.note(0, "a first building is missing".into()),
            },
            T_MAIN => self.main_turn(w, out, fail),
            T_LEECH => {
                let next = self.next_start(&w);
                for i in w.at[q]..self.q[q].len() {
                    let e = &self.q[q][i];
                    if w.is_done(q, i) || matches!(e.class, Info | Decline) {
                        continue;
                    }
                    if e.class != Leech || e.mv >= next || e.hex >= N || w.built >> e.hex & 1 == 0 {
                        break;
                    }
                    if e.op == "leech" && e.gain.power == t.a as i16 || e.op == "leech_no" {
                        let a = if e.op == "leech" { A_YES } else { A_SKIP };
                        return go(&w, vec![a], &[i], false, fail);
                    }
                    if e.gain.power != 1 {
                        return fail.note(e.mv, format!("seat {q} is offered {} power, in the log {}", t.a, e.gain.power));
                    }
                }
                fail.note(mv(&w), format!("seat {q} is offered {} power, not in the log", t.a));
            }
            T_KEY => {
                let up = self.target(&w, q)[t.a as usize] >= 8;
                go(&w, vec![if up { A_YES } else { A_SKIP }], &[], false, fail);
            }
            T_GAINBOOK => {
                let (lo, hi) = self.range(&w, q);
                let mut some = [false; 4];
                for e in &self.q[q][lo..hi] {
                    if e.class == Info && !matches!(e.label.as_str(), "Competency_Tile" | "Philosophers_Ability") {
                        (0..4).for_each(|d| some[d] |= e.gain.books[d] > 0);
                    }
                }
                let acts = all(&|a| some[a - A_GAIN]);
                if acts.is_empty() {
                    if let Some(i) = self.find_op(&w, q, &["decline_benefit"]) {
                        return go(&w, vec![drop_code(q)], &[i], false, fail);
                    }
                    return fail.note(mv(&w), "a book is gained that is not in the log".into());
                }
                go(&w, acts, &[], false, fail);
            }
            T_PAYBOOK => {
                let Some(d) = (0..4).find(|&d| w.pay[d] > 0) else {
                    return fail.note(mv(&w), "more books to pay than in the log".into());
                };
                if !can(A_PAY + d) {
                    return fail.note(mv(&w), "books cannot be paid as in the log".into());
                }
                let mut v = w.clone();
                v.pay[d] -= 1;
                go(&v, vec![A_PAY + d], &[], false, fail);
            }
            T_ADVANCE | T_ADVONE => {
                let to = self.target(&w, q);
                let acts = all(&|a| w.st.p[q].sci[a - A_DISC] < to[a - A_DISC] as u8);
                if acts.is_empty() {
                    if let Some(i) = self.find_op(&w, q, &["decline_benefit"]) {
                        return go(&w, vec![drop_code(q)], &[i], false, fail);
                    }
                    // a level that led nowhere is not in the log
                    let idle = all(&|a| {
                        let mut v = w.st.clone();
                        v.apply_held(a);
                        v.p[q].sci == w.st.p[q].sci
                    });
                    if let Some(&a) = idle.first() {
                        return go(&w, vec![a], &[], false, fail);
                    }
                    if w.st.phase == PH_INCOME && self.income_line(q, w.st.round as usize).map_or(false, |x| x.1) {
                        return go(&w, vec![drop_code(q)], &[], false, fail);
                    }
                    return fail.note(mv(&w), "a level is gained that is not in the log".into());
                }
                go(&w, acts, &[], false, fail);
            }
            T_CITY => match self.find(&w, q, |e| e.label == "City_tile") {
                Some(i) if self.find_op(&w, q, &["comp", "choose_palace"]).map_or(false, |k| k < i) && w.st.clone().patch(swap_code(q)) => {
                    go(&w, vec![swap_code(q)], &[], false, fail)
                }
                Some(i) => {
                    let g = &self.q[q][i].gain;
                    let c = match g.vp {
                        4 => CT_TOOLS,
                        5 if g.spades > 0 => CT_SPADES,
                        5 => CT_BOOKS,
                        6 if g.lock > 0 => CT_LOCK,
                        6 => CT_COINS,
                        7 => CT_LEVELS,
                        8 if g.power > 0 => CT_POWER,
                        _ => CT_SCHOLAR,
                    };
                    if !can(CITIES.act(c)) {
                        return fail.note(self.q[q][i].mv, format!("city tile {} is gone", CITY_NAMES[c]));
                    }
                    go(&w, vec![CITIES.act(c)], &[i], false, fail);
                }
                None => fail.note(mv(&w), "a city that is not in the log".into()),
            },
            T_COMP => match self.find_op(&w, q, &["comp"]) {
                Some(i) => self.competency(w, q, i, out, fail),
                None => fail.note(mv(&w), "a competency that is not in the log".into()),
            },
            T_LIBELLA => match self.find_op(&w, q, &["comp_own"]) {
                Some(i) => go(&w, legal.iter().map(|&a| a as usize).collect(), &[i], false, fail),
                None => fail.note(mv(&w), "a tile of the Libellas that is not in the log".into()),
            },
            T_PALACE => match self.find_op(&w, q, &["choose_palace"]) {
                Some(i) => {
                    for tile in 1..=if self.exp { XPALACES } else { NPALACES } {
                        let mut v = w.clone();
                        if v.fix_palace(tile) {
                            go(&v, vec![PALACES.act(tile - 1)], &[i], false, fail);
                        }
                    }
                }
                None => fail.note(mv(&w), "a palace tile that is not in the log".into()),
            },
            T_SPADES if self.tile_first(&w, q) => go(&w, vec![swap_code(q)], &[], false, fail),
            T_SPADES => self.spades(w, &legal, out, fail),
            T_NEUTRAL => match self.find_op(&w, q, &["neutral", "decline_neutral"]) {
                Some(i) => {
                    let e = &self.q[q][i];
                    if e.op != "neutral" {
                        return go(&w, vec![A_SKIP], &[i], false, fail);
                    }
                    let land = (w.at[q]..i).rfind(|&k| !w.is_done(q, k) && self.q[q][k].op == "terraform");
                    let jump = land.map(|k| self.q[q][k].jump.as_str()).filter(|j| *j != "-").unwrap_or(&e.jump);
                    if t.d == MODE_NORMAL && jump != "-" {
                        let a = if jump == "Flight" { A_FLIGHT } else { A_TUNNEL };
                        return if can(a) { go(&w, vec![a], &[], false, fail) } else { fail.note(e.mv, format!("{jump} is not possible")) };
                    }
                    match land {
                        Some(k) => {
                            let x = self.q[q][k].hex;
                            if !can(H_PLACE * N + x) {
                                return fail.note(e.mv, format!("no neutral building is possible at {}", name(x)));
                            }
                            go(&w, vec![H_PLACE * N + x], &[k, i], false, fail);
                        }
                        // on home terrain, or else the land would have changed
                        None => {
                            let home = w.st.p[q].home;
                            go(&w, all(&|a| a / N == H_PLACE && w.st.terrain_at(a % N) == home && !self.later_use(&w, a % N)), &[i], true, fail)
                        }
                    }
                }
                None => fail.note(mv(&w), "a neutral building that is not in the log".into()),
            },
            T_FREEGUILD | T_PLACEGUILD | T_CHRONO | T_LIZBUILD => {
                let (ops, plane): (&[&str], usize) = match t.kind {
                    T_FREEGUILD => (&["upgrade_free"], H_GUILD),
                    T_PLACEGUILD => (&["place_guild"], H_PLACE),
                    T_CHRONO => (&["project"], H_PLACE),
                    _ => (&["place", "book_home"], H_TB),
                };
                match self.find_op(&w, q, ops) {
                    Some(i) => {
                        let e = &self.q[q][i];
                        if e.jump == "Flight" && t.d == MODE_NORMAL && can(A_FLIGHT) {
                            return go(&w, vec![A_FLIGHT], &[], false, fail);
                        }
                        if !can(plane * N + e.hex) {
                            return fail.note(e.mv, format!("{} {} is not possible", e.op, if e.hex < N { name(e.hex) } else { "?".into() }));
                        }
                        go(&w, vec![plane * N + e.hex], &[i], false, fail);
                    }
                    None if can(A_SKIP) => go(&w, vec![A_SKIP], &[], false, fail),
                    None => fail.note(mv(&w), format!("task {} is not in the log", t.kind)),
                }
            }
            T_DOWN => match self.find_op(&w, q, &["down"]) {
                Some(i) => go(&w, legal.iter().map(|&a| a as usize).collect(), &[i], true, fail),
                None => fail.note(mv(&w), "a School is taken down that is not in the log".into()),
            },
            // the line of the action tells of the bridge as well
            T_BRIDGE if w.span => {
                let mut v = w.clone();
                v.span = false;
                let acts = all(&|a| a != A_SKIP);
                go(&v, if fail.sure { acts } else { self.likely_bridges(&w, q, acts) }, &[], true, fail);
            }
            T_BRIDGE => match self.find_op(&w, q, &["bridge", "white_bridge"]) {
                Some(i) => {
                    let acts = all(&|a| a != A_SKIP);
                    go(&w, if fail.sure { acts } else { self.likely_bridges(&w, q, acts) }, &[i], true, fail)
                }
                None if can(A_SKIP) => go(&w, vec![A_SKIP], &[], false, fail),
                None => fail.note(mv(&w), "a bridge that is not in the log".into()),
            },
            T_ORDER15 if t.a == 2 && self.tile_first(&w, q) => go(&w, vec![swap_code(q)], &[], false, fail),
            T_ORDER15 if t.a == 3 || t.a == 4 => {
                // what they brought later tells which side is up
                let told = |f: &dyn Fn(&Ev) -> bool| self.q[q].iter().any(|e| e.label == "Futurists_Profit_tile" && f(e));
                let (goods, other) = match t.a {
                    3 => (told(&|e| e.gain.coins > 0), told(&|e| e.gain.lock > 0)),
                    _ => (told(&|e| e.gain.tools > 0), told(&|e| e.op == "gain_levels")),
                };
                let acts = all(&|a| if a == A_FIRST { goods || !other } else { other || !goods });
                go(&w, acts, &[], true, fail)
            }
            T_ORDER15 | T_FUTURE => go(&w, legal.iter().map(|&a| a as usize).collect(), &[], true, fail),
            k => fail.note(mv(&w), format!("task {k}")),
        }
    }

    /// Which tile it is shows in what it brings; its place is told by levels and books.
    fn competency(&self, w: World, q: usize, i: usize, out: &mut Vec<World>, fail: &mut Fail) {
        let (_, hi) = self.range(&w, q);
        let (mut books, mut levels) = ([0i16; 4], None);
        // what the tile brings at once
        let mut seen = Goods::default();
        let mut own_seen = Goods::default();
        let (mut annexes, mut neutral) = (false, false);
        let mut mine = true;
        for k in i + 1..hi {
            let e = &self.q[q][k];
            if e.op == "comp" || e.class == Start && e.op != "terraform" && e.op != "build" {
                break;
            }
            // what follows here in levels and books belongs to the Libellas' own tile
            mine &= e.op != "comp_own";
            if e.op == "levels" && e.label == "Competency_Tile" && levels.is_none() && mine {
                levels = Some((e.disc, e.n));
            }
            annexes |= e.op == "annexes";
            neutral |= e.op == "neutral" || e.op == "decline_neutral";
            if e.op == "gain" && e.label == "Competency_Tile" {
                let g = &e.gain;
                if g.books != [0; 4] {
                    if books == [0; 4] && mine {
                        books = g.books;
                    }
                } else if g.any == 1 && g.vp == 4 {
                    // C14, for a city founded in the same turn
                } else if g.vp > 0 && g.tools == 0 {
                    // points of tiles the player has
                } else if mine {
                    seen = *g;
                } else {
                    own_seen = *g;
                }
            }
        }
        // the goods of the Libellas' own tile may stand in one line with those of the other
        let mut own = vec![Goods::default()];
        if !mine {
            let g = Goods::default();
            let four = [Goods { tools: 1, ..g }, Goods { tools: 1, coins: 3, ..g }, Goods { scholars: 1, ..g }, Goods { power: 4, ..g }];
            (own_seen.lock, own_seen.bridges) = (0, 0);
            if !four.contains(&own_seen) && seen == g {
                (seen, own) = (own_seen, four.to_vec());
            }
        }
        // a Lock Breaker and a projection look alike in the log
        (seen.lock, seen.bridges) = (0, 0);
        let row = books.iter().sum::<i16>() as usize;
        let disc = levels.map(|l| l.0).or((0..4).find(|&d| books[d] > 0));
        let places: Vec<usize> = match disc {
            Some(d) => vec![3 * d + row.min(2)],
            None => (0..4).map(|d| 3 * d).collect(),
        };
        let fits = |c: usize| {
            let g = Goods::default();
            let due = match c {
                CP_ONCE => Goods { tools: 1, vp: 5, coins: 2, ..g },
                CP_SPADES => Goods { spades: 2, ..g },
                CP_LOCK => Goods { any: 1, ..g },
                CP_CHRONO => Goods { power: 6, tools: 1, ..g },
                CP_REACH => Goods { tools: 1, ..g },
                // told by lines of their own
                CP_ANNEX if !annexes => return false,
                CP_TOWER => return neutral,
                _ => g,
            };
            own.iter().any(|o| {
                seen == Goods {
                    vp: due.vp + o.vp,
                    coins: due.coins + o.coins,
                    tools: due.tools + o.tools,
                    scholars: due.scholars + o.scholars,
                    power: due.power + o.power,
                    any: due.any + o.any,
                    spades: due.spades + o.spades,
                    ..g
                }
            }) || c == CP_ANNEX
        };
        let (mut some, mut not) = (false, vec![]);
        for place in places {
            for c in (0..if self.exp { XCOMP } else { NCOMP }).filter(|&c| fits(c)) {
                let mut v = w.clone();
                if v.st.p[q].has_comp(c) || !v.fix_comp(place, c) || !self.fits_comp(q, i, c, fail.sure) {
                    let why = if v.st.p[q].has_comp(c) { "had" } else if !w.clone().fix_comp(place, c) { "elsewhere" } else { "later lines" };
                    not.push(format!("{} at {place}: {why}", COMP_NAMES[c]));
                    continue;
                }
                some = true;
                if !self.convert_until(&mut v, q, i) {
                    return fail.note(self.q[q][i].mv, "conversion not possible".into());
                }
                v.use_up(q, i);
                self.act(v, COMPS.act(c), out, fail);
            }
        }
        if !some {
            fail.note(self.q[q][i].mv, format!("no competency fits: {}", not.join(", ")));
        }
    }

    fn spades(&self, w: World, legal: &[u16], out: &mut Vec<World>, fail: &mut Fail) {
        let t = w.st.top();
        let q = t.who as usize;
        let can = |a: usize| legal.contains(&(a as u16));
        if t.d == MODE_NORMAL && w.want.0 == t.c as usize && w.st.terrain_at(w.want.0) != w.want.1 && can(H_TP * N + w.want.0) {
            return self.act(w.clone(), H_TP * N + w.want.0, out, fail);
        }
        if t.d == MODE_NORMAL && can(A_SKIP) {
            self.act(w.clone(), A_SKIP, out, fail);
        }
        // the free Workshop of the Lizards may come before their spade
        if let Some(i) = self.find_op(&w, q, &["place"]).filter(|_| self.factions[q] == LIZARDS && t.b & SP_BUILD == 0 && t.d == MODE_NORMAL) {
            let a = H_TB * N + self.q[q][i].hex;
            if can(a) {
                let mut v = w.clone();
                if self.convert_until(&mut v, q, i) {
                    v.use_up(q, i);
                    self.act(v, a, out, fail);
                }
            }
        }
        if let Some(i) = self.find_op(&w, q, &["terraform", "build"]) {
            // the land with the Workshop comes first in the engine, whatever the order here
            if let Some(k) = self.dug_and_built(&w, q, i).filter(|&k| k != i) {
                self.earth(w.clone(), k, &can, out, &mut Fail::default());
            }
            self.other_land(&w, q, i, &can, out);
            self.earth(w, i, &can, out, fail);
        }
    }

    /// Land that is not brought home takes all free spades in the engine: what
    /// got one of them besides comes first then.
    fn other_land(&self, w: &World, q: usize, i: usize, can: &dyn Fn(usize) -> bool, out: &mut Vec<World>) {
        let e = &self.q[q][i];
        if e.op != "terraform" || e.b == w.st.p[q].home && self.factions[q] != LIZARDS {
            return;
        }
        if let Some(k) = self.same_spades(q, i).find(|&k| self.q[q][k].op == "terraform" && self.q[q][k].hex != e.hex && !w.is_done(q, k)) {
            self.earth(w.clone(), k, can, out, &mut Fail::default());
        }
    }

    /// Does the log tell of a tile first that waits behind the spades of a city?
    fn tile_first(&self, w: &World, q: usize) -> bool {
        let t = w.st.tasks();
        let waits = |kind: u8, op: &str| t.iter().any(|t| t.kind == kind && t.who as usize == q).then(|| self.find_op(w, q, &[op])).flatten();
        let Some(i) = waits(T_COMP, "comp").or(waits(T_PALACE, "choose_palace")) else { return false };
        self.find_op(w, q, &["terraform", "build", "place"]).map_or(false, |k| i < k)
    }

    /// The lines from `i` on that belong to the same spades.
    fn same_spades(&self, q: usize, i: usize) -> impl Iterator<Item = usize> + '_ {
        (i..self.q[q].len()).take_while(move |&k| {
            let e = &self.q[q][k];
            !matches!(e.class, Decline | Phase)
                && !matches!(e.op.as_str(), "decline_build" | "city")
                && (e.class != Start || matches!(e.op.as_str(), "build" | "terraform") && !self.others_play(q, self.q[q][i].mv, e.mv))
        })
    }

    /// Does another seat begin a turn between these moves?
    fn others_play(&self, q: usize, from: u16, to: u16) -> bool {
        (0..self.n).filter(|&p| p != q).any(|p| {
            let v = &self.q[p];
            v[v.partition_point(|e| e.mv <= from)..].iter().take_while(|e| e.mv < to).any(|e| e.class == Start)
        })
    }

    /// The line on which the land for a Workshop of this action becomes home terrain.
    fn dug_and_built(&self, w: &World, q: usize, i: usize) -> Option<usize> {
        let home = w.st.p[q].home;
        let k = self.same_spades(q, i).find(|&k| self.q[q][k].op == "build" && !w.is_done(q, k))?;
        let x = self.q[q][k].hex;
        self.same_spades(q, i).find(|&j| {
            let e = &self.q[q][j];
            e.op == "terraform" && e.hex == x && e.b == home && !w.is_done(q, j)
        })
    }

    /// Spades and Workshops as line `i` tells them.
    fn earth(&self, w: World, i: usize, can: &dyn Fn(usize) -> bool, out: &mut Vec<World>, fail: &mut Fail) {
        if fail.debug {
            fail.now = Some(Box::new(w.clone()));
        }
        let t = w.st.top();
        let q = t.who as usize;
        let e = &self.q[q][i];
        let normal = t.kind == T_MAIN || t.d == MODE_NORMAL;
        for (word, a) in [("Tunneling", A_TUNNEL), ("Flight", A_FLIGHT)] {
            if e.jump == word && normal {
                if can(a) {
                    let mut v = w;
                    if !self.convert_until(&mut v, q, i) {
                        return fail.note(e.mv, "conversion not possible".into());
                    }
                    return self.act(v, a, out, fail);
                }
                return fail.note(e.mv, format!("{word} is not possible"));
            }
        }
        let x = e.hex;
        let mut some = false;
        let mut take = |plane: usize, lines: &[usize], out: &mut Vec<World>, fail: &mut Fail| {
            let mut v = w.clone();
            for &i in lines {
                if !self.convert_until(&mut v, q, i) {
                    return fail.note(e.mv, "conversion not possible".into());
                }
                v.use_up(q, i);
            }
            // what is converted before the Workshop may be needed for it
            let mut legal = vec![];
            v.st.legal(&mut legal);
            if !legal.contains(&((plane * N + x) as u16)) {
                return;
            }
            some = true;
            if plane == H_TP {
                v.want = (x, self.q[q][lines[lines.len() - 1]].b);
            }
            self.act(v, plane * N + x, out, fail);
        };
        // spades one by one on the same land
        let dug: Vec<usize> = self.same_spades(q, i).filter(|&k| self.q[q][k].op == "terraform" && self.q[q][k].hex == x && !w.is_done(q, k)).collect();
        let home = w.st.p[q].home;
        if e.op == "build" {
            take(H_TB, &[i], out, fail);
        } else if e.b != home && dug.last().map_or(false, |&k| k != i && self.q[q][k].b == home) {
            let k = dug[dug.len() - 1];
            if let Some(b) = self.same_spades(q, k + 1).find(|&b| self.q[q][b].op == "build" && self.q[q][b].hex == x && !w.is_done(q, b)) {
                take(H_TB, &[&dug[..], &[b]].concat(), out, fail);
            }
            take(H_T, &dug, out, fail);
        } else if e.b == home {
            // a Workshop on the same hex with the same spades
            let later = self.same_spades(q, i + 1).find(|&k| self.q[q][k].op == "build" && self.q[q][k].hex == x && !w.is_done(q, k));
            if let Some(k) = later {
                // its conversions come before the Workshop, so they are made now
                take(H_TB, &[i, k], out, fail);
            }
            take(H_T, &[i], out, fail);
        } else {
            // all free spades at once
            take(H_TP, &dug, out, fail);
            if dug.len() > 1 {
                take(H_TP, &[i], out, fail);
            }
        }
        if !some {
            fail.note(e.mv, format!("{} {} is not possible", e.op, name(x)));
        }
    }

    fn main_turn(&self, mut w: World, out: &mut Vec<World>, fail: &mut Fail) {
        let q = w.st.to_move();
        let hi = self.bound(q, w.at[q]);
        let Some(i) = (w.at[q]..hi).find(|&i| !w.is_done(q, i) && matches!(self.q[q][i].class, Start | Sub)) else {
            let mv = self.q[q].get(hi).map_or(0, |e| e.mv);
            return fail.note(mv, format!("seat {q} has no action in the log"));
        };
        let e = &self.q[q][i];
        if !self.convert_until(&mut w, q, i) {
            return fail.note(e.mv, "conversion not possible".into());
        }
        let mut legal = vec![];
        w.st.legal(&mut legal);
        let can = |a: usize| legal.contains(&(a as u16));
        let special = |s: usize| SPECIALS.act(s);
        let g = &e.gain;
        // actions, and is the line used up with them?
        let mut acts: Vec<usize> = vec![];
        let mut used = true;
        match e.op.as_str() {
            "build" | "terraform" => {
                if let Some(k) = self.dug_and_built(&w, q, i).filter(|&k| k != i) {
                    self.earth(w.clone(), k, &can, out, &mut Fail::default());
                }
                self.other_land(&w, q, i, &can, out);
                return self.earth(w.clone(), i, &can, out, fail);
            }
            "power_action" => acts.push(
                A_POWER
                    + match (g.scholars, g.tools, g.coins, g.spades) {
                        (1, _, _, _) => PA_SCHOLAR,
                        (_, 2, _, _) => PA_TOOLS,
                        (_, _, 7, _) => PA_COINS,
                        (_, _, _, 1) => PA_SPADE1,
                        _ => PA_SPADE2,
                    },
            ),
            "power_bridge" => {
                acts.push(A_POWER + PA_BRIDGE);
                w.span = true;
            }
            "power_block" => acts.push(A_POWER + PA_BRIDGE),
            "mole_bridge" => {
                acts.push(special(S_MOLE_BRIDGE));
                w.span = true;
            }
            "book_levels" | "book_action" | "book_guild" | "book_vp" | "book_home" => {
                acts.push(BOOKS.act(book_of(e).unwrap()));
                w.pay = e.cost.books;
                used = e.op != "book_home";
            }
            "scholar" => {
                // the levels tell the space, unless the way up is blocked
                let next = self.q[q][i + 1..hi].iter().find(|x| x.op == "levels" && x.disc == e.disc && x.label == "-");
                acts.push(A_SCHOLAR + 3 * e.disc);
                if next.map_or(true, |x| x.n < 3) {
                    acts.push(A_SCHOLAR + 3 * e.disc + 1);
                }
            }
            "scholar_back" => acts.push(A_SCHOLAR + 3 * e.disc + 2),
            "sail" => acts.push(A_SAIL),
            "terra" => acts.push(A_TERRA),
            "upgrade" => {
                let plane = match e.what.as_str() {
                    "Guild" => H_GUILD,
                    "School" => H_SCHOOL,
                    "Palace" => H_PALACE,
                    _ => H_UNIV,
                };
                acts.push(plane * N + e.hex);
            }
            "annex" => acts.push(H_ANNEX * N + e.hex),
            "city_river" => acts.extend(legal.iter().map(|&a| a as usize).filter(|a| a / N == H_PLACE)),
            "psychics" => acts.push(special(S_PSYCH)),
            "levels" if e.label == "Bonus_card_action" => acts.push(special(S_BONUS_LEVEL)),
            "levels" => acts.push(special(S_PAL_LEVELS)),
            "upgrade_free" if e.label == "Palace_ability" => {
                acts.push(special(S_PAL_GUILD));
                used = false;
            }
            "project" if e.label == "Bonus_Card" => {
                acts.push(special(S_BONUS_CHRONO));
                used = false;
            }
            "gain" => acts.push(special(match e.label.as_str() {
                "Palace_Action" if g.spades > 0 => S_PAL_SPADES,
                "Palace_Action" if g.any > 0 => S_PAL_BOOK,
                "Palace_Action" if g.vp > 0 => S_PAL_DOWN,
                "Palace_Action" => S_PAL_TOOLS,
                "Competency_Action" if g.power > 0 => S_COMP_POWER,
                "Competency_Action" => S_GUILDS,
                "Philosophers_ability" => S_PHILO,
                "Bonus_Card" if g.spades > 0 => S_BONUS_SPADE,
                "Bonus_Card" => S_BONUS_BRIDGE,
                "Innovation_Tile" if g.spades > 0 => S_DEUS,
                _ => S_PROF,
            })),
            "innovation" => return self.innovation(w.clone(), q, i, out, fail),
            "pass" => return self.pass(w.clone(), q, i, out, fail),
            _ => return fail.note(e.mv, format!("seat {q} begins with {} {}", e.op, e.label)),
        }
        let guess = e.op == "city_river" && acts.len() > 1;
        let mut some = false;
        for a in acts {
            if !can(a) {
                continue;
            }
            some = true;
            let mut v = w.clone();
            if used {
                v.use_up(q, i);
            }
            if guess {
                v.guess.push(v.acts.len() as u16);
            }
            self.act(v, a, out, fail);
        }
        if !some {
            let at = if e.hex < N { name(e.hex) } else { String::new() };
            fail.note(e.mv, format!("seat {q} cannot do {} {} {} {at}", e.op, e.label, e.what));
        }
    }

    fn innovation(&self, w: World, q: usize, i: usize, out: &mut Vec<World>, fail: &mut Fail) {
        let e = &self.q[q][i];
        let paid = e.cost.books;
        let mut some = false;
        for class in 0..INNOV_CLASSES as u8 {
            for c in 0..if self.exp { XINNOV } else { NINNOV } {
                let mut v = w.clone();
                if !v.fix_innov(class, c) || !self.fits_innov(q, i, c, fail.sure) {
                    continue;
                }
                let Some((fixed, any, _)) = v.st.innovation_cost(q, c) else { continue };
                if (0..4).any(|d| paid[d] < fixed[d] as i16) || paid.iter().sum::<i16>() != fixed.iter().sum::<u8>() as i16 + any as i16 {
                    continue;
                }
                let mut legal = vec![];
                v.st.legal(&mut legal);
                if !legal.contains(&(INNOVS.act(c) as u16)) {
                    continue;
                }
                some = true;
                (0..4).for_each(|d| v.pay[d] = paid[d] - fixed[d] as i16);
                v.use_up(q, i);
                self.act(v, INNOVS.act(c), out, fail);
            }
        }
        if !some {
            fail.note(e.mv, format!("seat {q} cannot buy an innovation for {paid:?}"));
        }
    }

    fn pass(&self, w: World, q: usize, i: usize, out: &mut Vec<World>, fail: &mut Fail) {
        let mv = self.q[q][i].mv;
        if w.st.round == 6 {
            let mut v = w;
            v.use_up(q, i);
            return self.act(v, A_LAST, out, fail);
        }
        let Some(k) = self.find_after(&w, q, i, "take_bonus") else { return fail.note(mv, "no bonus tile is taken".into()) };
        let mut some = false;
        for b in 0..if self.exp { XBONUS } else { NBONUS } {
            let mut v = w.clone();
            if !v.fix_bonus(b, self.q[q][k].gain.coins) || !self.fits_bonus(q, k, b, fail.sure) {
                continue;
            }
            some = true;
            v.use_up(q, i);
            v.use_up(q, k);
            self.act(v, PASSES.act(b), out, fail);
        }
        if !some {
            fail.note(mv, format!("no bonus tile with {} coins", self.q[q][k].gain.coins));
        }
    }

    fn find_after(&self, w: &World, q: usize, i: usize, op: &str) -> Option<usize> {
        let (_, hi) = self.range(w, q);
        (i + 1..hi).find(|&k| self.q[q][k].op == op && !w.is_done(q, k))
    }

    /// Do it, and end the turn if it is over.
    fn act(&self, mut w: World, a: usize, out: &mut Vec<World>, fail: &mut Fail) {
        let t = w.st.top();
        let q = t.who as usize;
        w.acts.push(a as u16);
        if fail.debug && !fail.trace {
            fail.now = Some(Box::new(w.clone()));
        }
        if t.kind == T_LEECH {
            w.st.apply(a);
            out.push(w);
            return;
        }
        let before = w.st.kinds;
        let ended = w.st.apply_held(a);
        for k in 0..KINDS {
            w.built |= before[k] ^ w.st.kinds[k];
        }
        if !ended {
            out.push(w);
            return;
        }
        // where the turn ends in the log
        let lines = &self.q[q];
        let hi = self.bound(q, w.at[q]);
        let from = (w.last + 1).min(hi);
        let next = (from..hi).find(|&i| lines[i].class == Start && !w.is_done(q, i));
        // Palace 14: a city over the river after the action, before the turn is over
        let river = next.filter(|&s| lines[s].op == "city_river" && !(from..s).any(|i| lines[i].class == Decline));
        let river = river.or((w.at[q]..from).find(|&s| lines[s].op == "city_river" && !w.is_done(q, s)));
        if let Some(s) = river {
            let last = w.acts.len() - 1;
            let mut v = w.clone();
            let mut late = vec![];
            for i in w.at[q]..s {
                if lines[i].class == Conv && !v.is_done(q, i) {
                    v.use_up(q, i);
                    for code in codes(&lines[i], q) {
                        if !v.st.patch(code) {
                            return fail.note(lines[i].mv, "conversion after the action not possible".into());
                        }
                        late.push((code | 1 << 13) as u16);
                    }
                }
            }
            v.use_up(q, s);
            let mut some = false;
            for x in 0..N {
                let code = river_code(q, x);
                let mut v = v.clone();
                if !v.st.patch(code & !(1 << 13)) {
                    continue;
                }
                some = true;
                let mut late = late.clone();
                late.push(code as u16);
                let k = late.len() as u16;
                for g in v.guess.iter_mut().filter(|g| **g as usize == last) {
                    *g += k;
                }
                v.acts.splice(last..last, late);
                out.push(v);
            }
            if some {
                return;
            }
        }
        let end = match next {
            Some(s) => match (from..s).rfind(|&i| lines[i].class == Decline) {
                Some(d) => d + 1,
                // a projection that is taken back belongs to the building on its land
                None => (from..s).find(|&i| lines[i].class == Conv || lines[i].class == Info && lines[i].mv == lines[s].mv).unwrap_or(s),
            },
            None => hi,
        };
        // books of choice may come after the last question
        let more = (end..next.unwrap_or(hi))
            .take_while(|&i| lines[i].class == Info && !matches!(lines[i].op.as_str(), "unlock" | "cancel") && next.map_or(true, |s| lines[i].mv != lines[s].mv))
            .last();
        let end = more.map_or(end, |i| i + 1);
        let last = w.acts.len() - 1;
        let mut late = vec![];
        for i in w.at[q]..end {
            if w.is_done(q, i) {
                continue;
            }
            match lines[i].class {
                Conv => {
                    w.use_up(q, i);
                    for code in codes(&lines[i], q) {
                        if !w.st.patch(code) {
                            return fail.note(lines[i].mv, "conversion after the action not possible".into());
                        }
                        late.push((code | 1 << 13) as u16);
                    }
                }
                Start | Sub => return fail.note(lines[i].mv, format!("seat {q}: {} {} is left over", lines[i].op, lines[i].label)),
                _ => {}
            }
        }
        if late.len() > 8 {
            return fail.note(lines[end - 1].mv, "too many conversions after the action".into());
        }
        let k = late.len() as u16;
        for g in w.guess.iter_mut().filter(|g| **g as usize == last) {
            *g += k;
        }
        w.acts.splice(last..last, late);
        let e = &lines[end.max(1) - 1];
        if let Some(d) = differ(&w.st, q, &e.now) {
            return fail.note(e.mv, format!("after {}: {d}", describe_kind(a)));
        }
        for i in w.at[q]..end {
            let e = &lines[i];
            let over = (i + 1..end).any(|k| lines[k].op == "terraform" && lines[k].hex == e.hex);
            if e.op == "terraform" && !over && w.st.terrain_at(e.hex) != e.b {
                return fail.note(e.mv, format!("the terrain of {} is another", name(e.hex)));
            }
        }
        w.at[q] = end;
        w.turns += 1;
        w.st.go_on();
        out.push(w);
    }

    /// Follow the game. The worlds that agree with the log to the end; `fill` chooses the tiles nobody took.
    fn play(&self, fill: u64, cap: usize, fail: &mut Fail) -> Vec<World> {
        let mut worlds = match self.start(self.id.parse::<u64>().unwrap_or(0) << 8 | fill) {
            Ok(w) => w,
            Err(e) => {
                fail.note(0, e);
                return vec![];
            }
        };
        loop {
            let mut next: Vec<World> = vec![];
            let mut seen = HashSet::new();
            let mut middle = HashSet::new();
            let mut stack = worlds;
            let mut steps = 0usize;
            while let Some(w) = stack.pop() {
                if w.st.over() || w.st.top().kind == T_MAIN && w.turns != w.halt {
                    let k = next.len();
                    self.halt(w, &mut next, fail);
                    let mut j = k;
                    while j < next.len() {
                        if seen.insert(next[j].key()) {
                            j += 1;
                        } else {
                            next.swap_remove(j);
                        }
                    }
                    continue;
                }
                if !middle.insert(w.key_now()) {
                    continue;
                }
                steps += 1;
                if steps > 3_000_000 {
                    fail.turn = u16::MAX;
                    fail.note(u16::MAX, "too many possibilities".into());
                    return vec![];
                }
                self.step(w, &mut stack, fail);
            }
            if fail.trace {
                // how many ways there are for each thing that is not known
                let count = |f: &dyn Fn(&World) -> u64| next.iter().map(f).collect::<HashSet<u64>>().len();
                let hash = |x: &dyn Fn(&mut std::collections::hash_map::DefaultHasher)| {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    x(&mut h);
                    h.finish()
                };
                println!(
                    "== {} worlds at turn {} move {}: comps {} innovations {} bonus {} palaces {} rounds {} bridges {} neutral {} city {} goods {}",
                    next.len(),
                    next.first().map_or(0, |w| w.turns),
                    next.first().map_or(0, |w| self.next_start(w)),
                    count(&|w| hash(&|h| (w.st.comp_at, w.known.comps).hash(h))),
                    count(&|w| hash(&|h| (w.st.innov_at, w.known.innov).hash(h))),
                    count(&|w| hash(&|h| (w.st.bonus, w.st.p.iter().map(|p| p.bonus).collect::<Vec<_>>(), w.known.bonus).hash(h))),
                    count(&|w| hash(&|h| (w.st.palaces, w.st.p.iter().map(|p| p.palace).collect::<Vec<_>>()).hash(h))),
                    count(&|w| hash(&|h| (w.st.round_tiles, w.st.final_tile, w.known.rounds).hash(h))),
                    count(&|w| hash(&|h| {
                        let mut b: Vec<_> = (0..w.st.n_bridge as usize).map(|i| (w.st.bridge[i], w.st.bridge_owner[i])).collect();
                        b.sort_unstable();
                        b.hash(h)
                    })),
                    count(&|w| hash(&|h| (w.st.neutral, w.st.kinds, w.st.annex).hash(h))),
                    count(&|w| hash(&|h| w.st.city.hash(h))),
                    count(&|w| hash(&|h| w.st.p.iter().map(|p| (p.vp, p.coins, p.tools, p.books, p.bowl, p.sci, p.scholars)).collect::<Vec<_>>().hash(h))),
                );
            }
            fail.most = fail.most.max(next.len());
            if next.is_empty() || next[0].st.over() {
                return next;
            }
            if next.len() > cap {
                fail.cut += next.len() - cap;
                // an even choice among them
                let k = next.len();
                next = next.into_iter().enumerate().filter(|(i, _)| i * cap / k != (i + 1) * cap / k).map(|x| x.1).collect();
            }
            worlds = next;
        }
    }
}

fn describe_kind(a: usize) -> String {
    if a < G0 {
        return format!("{} {}", ["build", "terraform", "partial", "guild", "school", "palace", "university", "place", "annex", "down", "bridge", "bridge", "bridge"][a / N], name(a % N));
    }
    if let Some(i) = INNOVS.of(a) {
        return format!("innovation {}", INNOV_NAMES[i]);
    }
    if let Some(i) = COMPS.of(a) {
        return format!("competency {}", COMP_NAMES[i]);
    }
    if let Some(i) = PASSES.of(a) {
        return format!("pass for {}", BONUS_NAMES[i]);
    }
    if let Some(i) = SPECIALS.of(a) {
        return format!("special {}", SPECIAL_NAMES[i]);
    }
    if let Some(i) = BOOKS.of(a) {
        return format!("book action {}", BOOK_NAMES[i]);
    }
    match a {
        A_SAIL => "sailing".into(),
        A_TERRA => "terraforming".into(),
        A_SCHOLAR..A_POWER => "scholar".into(),
        A_POWER..A_BOOK => format!("power action {}", POWER_NAMES[a - A_POWER]),
        A_LAST => "last pass".into(),
        A_SKIP => "skip".into(),
        _ => format!("action {a}"),
    }
}

/// The game as a file holds it. What players with a rating in `taught` did stands there as the policy
/// of a quick search would, everything else says only how the game ended.
fn record(g: &Game, w: &World, taught: &std::ops::Range<f32>) -> Result<GameRec, String> {
    let mut st = State::from_setup(&w.setup);
    let mut legal = vec![];
    let mut recs = vec![];
    for (i, &a) in w.acts.iter().enumerate() {
        if (a as usize) < PATCH {
            st.legal(&mut legal);
            if !legal.contains(&a) {
                return Err(format!("action {i} {} is not legal", describe(&st, a as usize)));
            }
            if legal.len() > 1 {
                let by = g.elo.get(st.to_move()).map_or(false, |e| taught.contains(e));
                recs.push(Rec {
                    step: i as u16,
                    flags: if by { QUICK | SEARCHED } else { 0 },
                    value: Default::default(),
                    policy: if by { vec![(a, 1.0)] } else { vec![] },
                    looks: vec![],
                });
            }
        }
        st.apply(a as usize);
    }
    if !st.over() || (0..g.n).any(|q| st.p[q].vp != g.scores[q]) {
        return Err("the end is another".into());
    }
    Ok(GameRec { setup: w.setup.clone(), actions: w.acts.clone(), recs, vp: g.scores.clone() })
}

fn show(w: &World) {
    let mut st = State::from_setup(&w.setup);
    println!("{:?}", w.setup);
    for (i, &a) in w.acts.iter().enumerate() {
        let a = a as usize;
        let who = if a >= PATCH { a >> 10 & 7 } else { st.to_move() };
        let what = if a >= PATCH {
            format!("convert kind {} x{}{}", a >> 5 & 31, a & 31, if a >> 13 & 1 == 1 { " at the end" } else { "" })
        } else {
            describe(&st, a)
        };
        println!("{i:4} r{} s{who} {what}{}", st.round, if w.guess.contains(&(i as u16)) { "   (guessed)" } else { "" });
        st.apply(a);
    }
    println!("{:?}", (0..st.n()).map(|q| st.p[q].vp).collect::<Vec<_>>());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: &str| args.iter().find_map(|a| a.strip_prefix(&format!("{k}="))).unwrap_or(d).to_string();
    let games = read(&args[0]);
    let only = get("only", "");
    let cap: usize = get("cap", "3000").parse().unwrap();
    let threads: usize = get("threads", "8").parse().unwrap();
    let games: Vec<Game> = games.into_iter().filter(|g| only.is_empty() || g.id == only).collect();
    let rating = |k: &str, d: &str| get(k, d).parse::<f32>().unwrap();
    let taught = rating("from", "0")..rating("to", "0");
    let next = AtomicUsize::new(0);
    let fills: u64 = get("fills", "1").parse().unwrap();
    let done: Vec<Mutex<Option<(String, Vec<GameRec>)>>> = games.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(g) = games.get(i) else { break };
                let mut fail = Fail { debug: !only.is_empty(), trace: get("trace", "0") == "1", last: get("last", "14").parse().unwrap(), ..Fail::default() };
                let begun = std::time::Instant::now();
                let mut worlds = if g.conceded { vec![] } else { g.play(0, cap.min(300), &mut fail) };
                let mut how = (false, cap.min(300));
                // with more worlds where some were left out, then without what only seems likely
                'tries: for sure in [false, true] {
                    for k in [300, 4000, 30000] {
                        if !worlds.is_empty() || g.conceded {
                            break 'tries;
                        }
                        if k > cap || !sure && k == 300 {
                            continue;
                        }
                        let mut again = Fail { sure, debug: fail.debug, last: fail.last, ..Fail::default() };
                        worlds = g.play(0, k, &mut again);
                        how = (sure, k);
                        let whole = again.cut == 0;
                        if !worlds.is_empty() || (again.turns, again.mv) > (fail.turns, fail.mv) {
                            fail = again;
                        }
                        if whole {
                            break;
                        }
                    }
                }
                let head = format!(
                    "{} {}p {} {}{:5.1}s most {:5}{}",
                    g.id,
                    g.n,
                    g.mode().map_or("?", |m| DRAFT_NAMES[m as usize]),
                    if g.exp { "expansion " } else { "" },
                    begun.elapsed().as_secs_f32(),
                    fail.most,
                    if fail.cut > 0 { format!(" cut {}", fail.cut) } else { String::new() }
                );
                let mut recs = vec![];
                let line = if g.conceded {
                    format!("{head} conceded")
                } else if let Some(w) = worlds.first() {
                    match record(g, w, &taught) {
                        Ok(r) => {
                            recs.push(r);
                            if get("show", "0") == "1" {
                                show(w);
                            }
                            for fill in 1..fills {
                                let mut again = Fail { sure: how.0, last: fail.last, ..Fail::default() };
                                let other = g.play(fill, how.1, &mut again);
                                recs.extend(other.first().and_then(|w| record(g, w, &taught).ok()));
                            }
                            format!("{head} RIGHT, {} worlds, {} guesses", worlds.len(), w.guess.len())
                        }
                        Err(e) => format!("{head} NOT THE SAME AGAIN: {e}"),
                    }
                } else {
                    let why: Vec<String> = fail.why.iter().map(|(k, v)| format!("{v}x {k}")).collect();
                    format!("{head} STOPS at move {} turn {}: {}{}{}", fail.mv, fail.turns, why.join(" | "), if fail.tail.is_empty() { "" } else { "\n" }, fail.tail.join("\n"))
                };
                *done[i].lock().unwrap() = Some((line, recs));
            });
        }
    });
    let (mut right, mut wrong) = (0, 0);
    let (out, each) = (get("out", ""), get("each", ""));
    let mut file = (!out.is_empty()).then(|| Writer::create(&out).unwrap());
    for (g, d) in games.iter().zip(done) {
        let (line, recs) = d.into_inner().unwrap().unwrap();
        println!("{line}{}", if recs.len() > 1 { format!(", {} fills", recs.len()) } else { String::new() });
        if recs.is_empty() {
            wrong += !g.conceded as usize;
            continue;
        }
        right += 1;
        if !each.is_empty() {
            let mut f = Writer::create(&format!("{each}/{}.aog", g.id)).unwrap();
            recs.iter().for_each(|r| f.push(r).unwrap());
            f.finish().unwrap();
        }
        if let Some(f) = &mut file {
            recs.iter().for_each(|r| f.push(r).unwrap());
        }
    }
    if let Some(f) = file {
        f.finish().unwrap();
    }
    println!("{right} right, {wrong} not");
    let _ = BUILDINGS;
}
