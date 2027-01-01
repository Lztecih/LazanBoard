//! Names for every action, and a full JSON trace of games for the independent
//! reference engine in `tests/reference` (format: docs/PROTOCOL.md).
//!
//! Tiles carry the ids of docs/components.json: round tiles RS1..12, final
//! tiles FS1..4, power actions P1..6, book actions B1..6, city tiles CT1..7,
//! competencies C1..12, innovations I1..18, bonus tiles a..j. The expansion
//! goes on from there: B7..9, CT8, C13..17, I19..21, k..m, Palaces 18..20.

use crate::data::*;
use crate::heur::{Heuristic, Weights};
use crate::hex::*;
use crate::map::map;
use crate::record::{GameRec, VALUED};
use crate::rng::Rng;
use crate::state::*;
use std::fmt::Write;

pub const TERRAIN_IDS: [&str; 7] = ["desert", "plains", "swamp", "lake", "forest", "mountain", "wasteland"];
pub const DISC_IDS: [&str; 4] = ["banking", "law", "engineering", "medicine"];
pub const FACTION_IDS: [&str; XFACTIONS] = [
    "blessed", "felines", "goblins", "illusionists", "inventors", "lizards", "moles", "monks", "navigators", "omar",
    "philosophers", "psychics", "aristocrats", "futurists", "libellas", "mechas", "river guards", "urbaneers",
];
pub const KIND_IDS: [&str; KINDS] = ["workshop", "guild", "school", "university", "palace", "tower", "monument"];
pub const FINAL_IDS: [u8; NFINAL] = [1, 2, 4, 3];
pub const BOOK_IDS: [u8; XBOOKACT] = [1, 2, 5, 4, 3, 6, 7, 8, 9];
pub const CITY_IDS: [u8; XCITY] = [1, 3, 2, 4, 5, 6, 7, 8];
/// Goods of the Futurists' income tiles.
pub const FUTURE_IDS: [&str; 3] = ["tools", "books", "lock"];
pub const SIDE_IDS: [&str; 2] = ["first", "second"];
pub const SPECIAL_IDS: [&str; NSPECIAL] = [
    "special e", "special f", "special g", "special palace 1", "special palace 2", "special palace 3",
    "special palace 4", "special palace 6", "special palace 13", "special I1", "special I3", "special C7",
    "special philosophers", "special psychics", "moles bridge", "special m", "special C17",
];

pub fn bonus_id(b: usize) -> char {
    (b'a' + b as u8) as char
}

/// What is being asked.
pub fn ask(t: Task) -> &'static str {
    match t.kind {
        T_DRAFT => "draft",
        T_PLACE => "place",
        T_MAIN => "main",
        T_LEECH => "power",
        T_GAINBOOK => "gain book",
        T_PAYBOOK => "pay book",
        T_ADVANCE => "levels",
        T_ADVONE => "levels in one",
        T_KEY => "key",
        T_CITY => "city",
        T_COMP => "competency",
        T_PALACE => "palace",
        T_SPADES => "spades",
        T_NEUTRAL => "neutral",
        T_FREEGUILD => "free guild",
        T_DOWN => "downgrade",
        T_PLACEGUILD => "place guild",
        T_BRIDGE => "bridge",
        T_ORDER15 if t.a >= 5 => "tile order",
        T_ORDER15 if t.a >= 3 => "profit side",
        T_ORDER15 => "order",
        T_LIZBUILD if t.a == 1 => "free workshop",
        T_LIZBUILD => "lizard workshop",
        T_CHRONO => "projection",
        T_LIBELLA => "libella tile",
        T_FUTURE => "future income",
        _ => "?",
    }
}

/// Name of a legal action in the current state.
pub fn describe(st: &State, act: usize) -> String {
    let t = st.top();
    if act < G0 {
        let (plane, x) = (act / N, act % N);
        let h = name(x);
        return match plane {
            H_TB if t.kind == T_PLACE => format!("workshop {h}"),
            H_TB => format!("build {h}"),
            H_T => format!("terraform {h}"),
            H_TP => format!("partial {h}"),
            H_GUILD => format!("guild {h}"),
            H_SCHOOL => format!("school {h}"),
            H_PALACE => format!("palace {h}"),
            H_UNIV => format!("university {h}"),
            H_PLACE => match t.kind {
                T_PLACE if t.a == 1 => format!("university {h}"),
                T_PLACE => format!("tower {h}"),
                T_MAIN => format!("river city {h}"),
                _ => format!("put {h}"),
            },
            H_ANNEX => format!("annex {h}"),
            H_DOWN => format!("downgrade {h}"),
            _ => format!("bridge {h}-{}", name(bridge_target(x, plane - H_BRIDGE).unwrap())),
        };
    }
    if let Some(i) = INNOVS.of(act) {
        return format!("innovation I{}", i + 1);
    }
    if let Some(k) = BOOKS.of(act) {
        return format!("book B{}", BOOK_IDS[k]);
    }
    if let Some(s) = SPECIALS.of(act) {
        return SPECIAL_IDS.get(s).copied().unwrap_or("-").into();
    }
    if let Some(b) = PASSES.of(act) {
        return format!("pass {}", bonus_id(b));
    }
    if let Some(i) = CITIES.of(act) {
        return format!("city CT{}", CITY_IDS[i]);
    }
    if let Some(c) = COMPS.of(act) {
        return format!("competency C{}", c + 1);
    }
    if let Some(i) = PALACES.of(act) {
        return format!("palace tile {}", i + 1);
    }
    if let Some(f) = FACTIONS.of(act) {
        return format!("faction {}", FACTION_IDS[f]);
    }
    if let Some(b) = BONUSES.of(act) {
        return format!("bonus {}", bonus_id(b));
    }
    match act {
        A_SAIL => "sail".into(),
        A_TERRA => "terra".into(),
        A_SCHOLAR..A_POWER => format!("scholar {} {}", DISC_IDS[(act - A_SCHOLAR) / 3], 3 - (act - A_SCHOLAR) % 3),
        A_POWER..A_BOOK => format!("power P{}", act - A_POWER + 1),
        A_LAST => "pass".into(),
        A_CONV..A_TUNNEL => match act - A_CONV {
            C_PW_SCHOLAR => "convert power scholar".into(),
            c @ C_PW_BOOK..C_PW_TOOL => format!("convert power book {}", DISC_IDS[c - C_PW_BOOK]),
            C_PW_TOOL => "convert power tool".into(),
            C_PW_COIN => "convert power coin".into(),
            C_SCHOLAR_TOOL => "convert scholar tool".into(),
            C_TOOL_COIN => "convert tool coin".into(),
            c => format!("convert book {} coin", DISC_IDS[c - C_BOOK_COIN]),
        },
        A_TUNNEL => "tunnel".into(),
        A_FLIGHT => "flight".into(),
        A_SKIP => "skip".into(),
        A_YES => "yes".into(),
        A_FIRST..A_DISC => SIDE_IDS[act - A_FIRST].into(),
        A_DISC..A_GAIN => format!("level {}", DISC_IDS[act - A_DISC]),
        A_GAIN..A_PAY => format!("gain {}", DISC_IDS[act - A_GAIN]),
        A_PAY..A_CITY => format!("pay {}", DISC_IDS[act - A_PAY]),
        A_COLOR..A_BONUS => format!("display {}", TERRAIN_IDS[act - A_COLOR]),
        A_LIBELLA.. if act < A_LIBELLA + NLIBELLA => format!("libella L{}", act - A_LIBELLA + 1),
        A_FUTURE.. if act < NACT => format!("future {}", FUTURE_IDS[act - A_FUTURE]),
        _ => unreachable!("no action {act}"),
    }
}

fn list<T: AsRef<str>>(v: impl IntoIterator<Item = T>) -> String {
    let v: Vec<String> = v.into_iter().map(|x| format!("\"{}\"", x.as_ref())).collect();
    format!("[{}]", v.join(","))
}

fn hexes(m: Mask) -> String {
    list(Bits(m).map(name))
}

pub fn setup_json(s: &Setup) -> String {
    setup_json_with_area(s, true)
}

pub(crate) fn setup_json_with_area(s: &Setup, revealed: bool) -> String {
    let standard = s.cfg.draft == DRAFT_STANDARD;
    let mut o = String::from("{");
    let _ = write!(
        o,
        "\"players\":{},\"draft\":\"{}\",\"side\":\"{}\",",
        s.cfg.players,
        ["standard", "drafting", "snake_any", "reverse_snake", "snake_bonus_last"][s.cfg.draft as usize],
        crate::map::MAP_NAMES[s.cfg.map as usize]
    );
    if s.cfg.exp > 0 {
        let _ = write!(o, "\"expansion\":{},", s.cfg.exp);
    }
    let rounds: Vec<String> = s.round_tiles.iter().map(|&t| {
        if t == NONE { "null".into() } else { format!("\"RS{}\"", t + 1) }
    }).collect();
    let _ = write!(o, "\"round_tiles\":[{}],", rounds.join(","));
    let _ = write!(o, "\"final_tile\":\"FS{}\",", FINAL_IDS[s.final_tile as usize]);
    let _ = write!(o, "\"book_actions\":{},", list(s.book_actions.iter().map(|&b| format!("B{}", BOOK_IDS[b as usize]))));
    let slots = ["column_banking", "column_law", "column_engineering", "column_medicine", "split_banking_law", "split_engineering_medicine"];
    let inn: Vec<String> = s
        .innovations
        .iter()
        .enumerate()
        .map(|(p, t)| format!("\"I{}\":\"{}\"", t + 1, slots[innovation_cost_class(s.cfg.players, p) as usize]))
        .collect();
    let _ = write!(o, "\"innovations\":{{{}}},", inn.join(","));
    let comp: Vec<String> = s
        .competencies
        .iter()
        .enumerate()
        .map(|(p, c)| format!("\"C{}\":[\"{}\",{}]", c + 1, DISC_IDS[p / 3], p % 3))
        .collect();
    let _ = write!(o, "\"competencies\":{{{}}},", comp.join(","));
    let mut pal = s.palaces.clone();
    pal.sort_unstable();
    let _ = write!(o, "\"palaces\":{pal:?},");
    // Once the initial sets were removed, a snapshot only knows the
    // remaining bonus pool and current assignments, not the original sets.
    if standard && s.colors.len() == 7 {
        let sets: Vec<String> = (0..7)
            .map(|i| {
                format!(
                    "{{\"display\":\"{}\",\"faction\":\"{}\",\"bonus\":{}}}",
                    TERRAIN_IDS[s.colors[i] as usize],
                    FACTION_IDS[s.factions[i] as usize],
                    if s.bonus[i] == NONE { "null".into() } else { format!("\"{}\"", bonus_id(s.bonus[i] as usize)) }
                )
            })
            .collect();
        let _ = write!(o, "\"sets\":[{}],", sets.join(","));
        let _ = write!(o, "\"spare_bonus\":{},", list(s.bonus[7..].iter().map(|&b| bonus_id(b as usize).to_string())));
    } else {
        let _ = write!(o, "\"displays\":{},", list(s.colors.iter().map(|&c| TERRAIN_IDS[c as usize])));
        let _ = write!(o, "\"factions\":{},", list(s.factions.iter().map(|&f| FACTION_IDS[f as usize])));
        let _ = write!(o, "\"bonus\":{},", list(s.bonus.iter().map(|&b| bonus_id(b as usize).to_string())));
    }
    let _ = write!(o, "\"area_tile\":{}}}", if revealed { s.area_tile.to_string() } else { "null".into() });
    o
}

pub fn state_json(st: &State) -> String {
    let n = st.n();
    let mut o = String::from("{");
    let phase = ["draft", "setup", "income", "action", "science", "over"][st.phase as usize];
    let _ = write!(o, "\"phase\":\"{phase}\",\"round\":{},\"order\":{:?},", st.round, &st.order[..n]);
    let _ = write!(o, "\"passed\":{:?},", &st.next_order[..st.n_passed as usize]);
    o.push_str("\"players\":[");
    for q in 0..n {
        let p = &st.p[q];
        if q > 0 {
            o.push(',');
        }
        let opt = |x: u8, f: &dyn Fn(usize) -> String| {
            if x == NONE {
                "null".to_string()
            } else {
                format!("\"{}\"", f(x as usize))
            }
        };
        let cities = (0..XCITY).flat_map(|i| (0..p.cities[i]).map(move |_| format!("CT{}", CITY_IDS[i])));
        let mut cities: Vec<String> = cities.collect();
        cities.sort();
        let buildings: Vec<String> = Bits(p.occ)
            .map(|x| {
                let k = st.kind_at(x).unwrap();
                let neutral = if st.neutral >> x & 1 == 1 { " neutral" } else { "" };
                format!("\"{}\":\"{}{}\"", name(x), KIND_IDS[k], neutral)
            })
            .collect();
        let bridges = (0..st.n_bridge as usize)
            .filter(|&b| st.bridge_owner[b] as usize == q)
            .map(|b| format!("{}-{}", name(st.bridge[b].0 as usize), name(st.bridge[b].1 as usize)));
        let mut bridges: Vec<String> = bridges.collect();
        bridges.sort();
        let used = (0..NSPECIAL).filter(|s| p.used >> s & 1 == 1).map(|s| SPECIAL_IDS[s]);
        let _ = write!(
            o,
            "{{\"vp\":{},\"coins\":{},\"tools\":{},\"books\":{:?},\"scholars\":{},\"deployed\":{},\"bowls\":{:?},\
             \"sail\":{},\"terra\":{},\"levels\":{:?},\"keys\":{},\"cities\":{},\"display\":{},\"faction\":{},\
             \"palace\":{},\"palace_active\":{},\"bonus\":{},\"competencies\":{},\"innovations\":{},\"annexes\":{},\
             \"buildings\":{{{}}},\"bridges\":{},\"used\":{},\"passed\":{}",
            p.vp,
            p.coins,
            p.tools,
            p.books,
            p.scholars,
            p.deployed,
            p.bowl,
            p.sail,
            p.tf,
            p.sci,
            p.keys,
            list(cities),
            opt(p.home, &|x| TERRAIN_IDS[x].into()),
            opt(p.faction, &|x| FACTION_IDS[x].into()),
            if p.palace == 0 { "null".to_string() } else { p.palace.to_string() },
            p.palace_on,
            opt(p.bonus, &|x| bonus_id(x).to_string()),
            list((0..XCOMP).filter(|&c| p.has_comp(c)).map(|c| format!("C{}", c + 1))),
            list((0..XINNOV).filter(|&c| p.has_innov(c)).map(|c| format!("I{}", c + 1))),
            p.annex,
            buildings.join(","),
            list(bridges),
            list(used),
            p.passed
        );
        if st.cfg.exp > 0 {
            let names = |tiles: &[u8], ids: &[&str]| -> String {
                let v: Vec<String> = tiles.iter().map(|&t| opt(t, &|i| ids[i].into())).collect();
                v.join(",")
            };
            let _ = write!(
                o,
                ",\"locks\":{},\"projections\":{},\"libella\":{},\"future\":[{}],\"profit\":[{}]",
                p.locks,
                hexes(p.chrono),
                list((0..NLIBELLA).filter(|i| p.libella >> i & 1 == 1).map(|i| format!("L{}", i + 1))),
                names(&p.future, &FUTURE_IDS),
                names(&p.profit, &SIDE_IDS)
            );
        }
        o.push('}');
    }
    o.push_str("],");
    if st.cfg.exp > 0 {
        let white = if st.white == NONE { "null".to_string() } else { st.white.to_string() };
        let _ = write!(o, "\"placed_now\":{},\"white_bridge\":{white},", hexes(st.fresh));
    }
    let m = map(st.cfg.map);
    let changed: Vec<String> = Bits(m.land)
        .filter(|&x| st.terrain_at(x) != m.terrain[x])
        .map(|x| format!("\"{}\":\"{}\"", name(x), TERRAIN_IDS[st.terrain_at(x) as usize]))
        .collect();
    let _ = write!(o, "\"terrain\":{{{}}},", changed.join(","));
    let _ = write!(o, "\"annexed\":{},\"in_city\":{},", hexes(st.annex), hexes(st.city));
    let _ = write!(o, "\"used_power\":{},", list((0..6).filter(|k| st.used_power >> k & 1 == 1).map(|k| format!("P{}", k + 1))));
    let mut book: Vec<String> =
        (0..XBOOKACT).filter(|k| st.used_book >> k & 1 == 1).map(|k| format!("B{}", BOOK_IDS[k])).collect();
    book.sort();
    let _ = write!(o, "\"used_book\":{},", list(book));
    let open: Vec<String> = (0..XBONUS)
        .filter(|&b| st.bonus >> b & 1 == 1)
        .map(|b| format!("\"{}\":{}", bonus_id(b), st.bonus_coins[b]))
        .collect();
    let _ = write!(o, "\"open_bonus\":{{{}}},", open.join(","));
    let kinds = if st.cfg.exp > 0 { XCITY } else { NCITY };
    let left: Vec<String> = (0..kinds).map(|i| format!("\"CT{}\":{}", CITY_IDS[i], st.city_left[i])).collect();
    let _ = write!(o, "\"cities_left\":{{{}}},", left.join(","));
    let dealt = (0..XCOMP).filter(|&i| st.comp_at[i] != NONE);
    let left: Vec<String> = dealt.map(|i| format!("\"C{}\":{}", i + 1, st.comp_left[i])).collect();
    let _ = write!(o, "\"competencies_left\":{{{}}},", left.join(","));
    let _ = write!(
        o,
        "\"innovations_left\":{},",
        list((0..XINNOV).filter(|&i| st.innov_at[i] != NONE).map(|i| format!("I{}", i + 1)))
    );
    let _ = write!(o, "\"palaces_left\":{:?},", (1..=XPALACES).filter(|&i| st.palaces >> i & 1 == 1).collect::<Vec<_>>());
    let slots: Vec<String> = st
        .slots
        .iter()
        .map(|s| format!("[{},{}]", s & 1, (s >> 1).count_ones()))
        .collect();
    let _ = write!(o, "\"scholars_placed\":[{}],", slots.join(","));
    let top: Vec<String> = st.top12.iter().map(|&t| if t == NONE { "null".into() } else { t.to_string() }).collect();
    let _ = write!(o, "\"level12\":[{}],", top.join(","));
    let _ = write!(o, "\"neutral_levels\":{:?},", if n == 2 { &st.ghost[..] } else { &[] });
    let offers: Vec<String> = st.pending_power().map(|(q, w)| format!("[{q},{w}]")).collect();
    let _ = write!(o, "\"power_queue\":[{}]}}", offers.join(","));
    o
}

/// A stored game in words, one line per decision: round, seat, question, what
/// was done, goods of the player afterwards, points won or lost, and what the
/// search expected before the decision (final points of every seat). `sums`
/// collects the points by what earned them.
pub fn story(g: &GameRec, sums: &mut std::collections::BTreeMap<String, f64>) -> Option<String> {
    let mut st = State::from_setup(&g.setup);
    let n = st.n();
    let mut o = format!("{}\n", setup_json(&g.setup));
    let mut legal = Vec::new();
    let mut recs = g.recs.iter().peekable();
    let mut round = 99;
    for (i, &a) in g.actions.iter().enumerate() {
        st.legal(&mut legal);
        if st.over() || !legal.contains(&a) {
            return None;
        }
        if st.round != round {
            round = st.round;
            let _ = writeln!(o, "--- round {round}, turn order {:?}", &st.order[..n]);
        }
        let expected = match recs.next_if(|r| r.step as usize == i) {
            Some(r) if r.flags & VALUED != 0 => {
                format!("  expects {:?}", (0..n).map(|q| r.value[10 + q].round() as i32).collect::<Vec<_>>())
            }
            _ => String::new(),
        };
        let t = st.top();
        let act = describe(&st, a as usize);
        let before: Vec<i16> = (0..n).map(|q| st.p[q].vp).collect();
        st.apply(a as usize);
        let end = st.over();
        let mut won = String::new();
        for q in 0..n {
            let mut d = st.p[q].vp - before[q];
            if end {
                let f = st.final_parts[q];
                *sums.entry("end: area".into()).or_default() += f[0] as f64;
                *sums.entry("end: science".into()).or_default() += f[1] as f64;
                d -= f[0] as i16 + f[1] as i16;
                let _ = write!(won, "  seat {q} area +{} science +{}", f[0], f[1]);
            }
            if d != 0 {
                let what = if q == t.who as usize {
                    format!("{}: {}", ask(t), act.split(' ').next().unwrap())
                } else {
                    "on another's move".into()
                };
                *sums.entry(what).or_default() += d as f64;
                let _ = write!(won, "  seat {q} {d:+}");
            }
        }
        let p = &st.p[t.who as usize];
        let _ = writeln!(
            o,
            "R{} seat {} {:12} | {}: {} | vp {} coins {} tools {} books {:?} scholars {} power {:?} sci {:?}{}{}",
            round,
            t.who,
            if p.faction != NONE { FACTION_IDS[p.faction as usize] } else { "-" },
            ask(t),
            act,
            p.vp,
            p.coins,
            p.tools,
            p.books,
            p.scholars,
            p.bowl,
            p.sci,
            won,
            expected
        );
    }
    let _ = writeln!(o, "final points {:?}", g.vp);
    Some(o)
}

/// Play one game and write it down with every decision, its options and the
/// state after it. `style` 0: random moves; 1: heuristic with some random moves.
pub fn game(cfg: Config, style: usize, rng: &mut Rng) -> String {
    let setup = Setup::random(cfg, rng);
    let mut st = State::from_setup(&setup);
    let mut bot = Heuristic::new(Weights::default(), 200, 1.0);
    let mut legal = Vec::new();
    let mut o = format!("{{\"setup\":{},\"start\":{},\"steps\":[", setup_json(&setup), state_json(&st));
    let mut first = true;
    let wild = [0.03, 0.15, 0.4][rng.below(3)];
    while !st.over() {
        st.legal(&mut legal);
        let a = if style == 0 || rng.unit() < wild {
            // passing at random would end the rounds too soon
            let stay: Vec<u16> =
                legal.iter().copied().filter(|&a| !is_pass(a as usize) || rng.unit() < 0.1).collect();
            let pool = if stay.is_empty() { &legal } else { &stay };
            pool[rng.below(pool.len())] as usize
        } else {
            bot.choose(&st, &legal, rng)
        };
        let t = st.top();
        let names = list(legal.iter().map(|&a| describe(&st, a as usize)));
        let act = describe(&st, a);
        st.apply(a);
        if !first {
            o.push(',');
        }
        first = false;
        let _ = write!(
            o,
            "\n{{\"seat\":{},\"ask\":\"{}\",\"legal\":{names},\"act\":\"{act}\",\"after\":{}}}",
            t.who,
            ask(t),
            state_json(&st)
        );
    }
    let area: Vec<u8> = (0..st.n()).map(|q| st.area(q)).collect();
    let vp: Vec<i16> = (0..st.n()).map(|q| st.p[q].vp).collect();
    let _ = write!(o, "\n],\"area\":{area:?},\"vp\":{vp:?}}}");
    o
}
