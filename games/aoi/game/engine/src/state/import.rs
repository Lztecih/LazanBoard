//! Import a public position from a local observer. The input uses the names in
//! trace::state_json, with comma-separated lists and key:value pairs. No Rust
//! memory or unchecked task stack is accepted from the page. Prefer a replay
//! from the start of the turn whenever available: a snapshot alone cannot
//! reveal conversions made earlier in the same action or a hidden follow-up.
use super::*;
use crate::trace::{ask, BOOK_IDS, CITY_IDS, FACTION_IDS, FUTURE_IDS, KIND_IDS, SIDE_IDS, SPECIAL_IDS, TERRAIN_IDS};
use std::collections::HashMap;

type Query = HashMap<String, String>;
type Checked<T> = Result<T, String>;

fn check(ok: bool, field: &str) -> Checked<()> {
    if ok {
        Ok(())
    } else {
        Err(format!("inconsistent snapshot: {field}"))
    }
}

fn get<'a>(q: &'a Query, name: &str) -> Checked<&'a str> {
    q.get(name).map(String::as_str).ok_or_else(|| format!("missing {name}"))
}

fn number(s: &str, max: u8, what: &str) -> Checked<u8> {
    s.parse::<u8>().ok().filter(|&k| k <= max).ok_or_else(|| format!("invalid {what}"))
}

fn opt(q: &Query, key: &str, max: u8, fallback: u8) -> Checked<u8> {
    q.get(key).map_or(Ok(fallback), |s| number(s, max, key))
}

fn list(s: &str) -> impl Iterator<Item = &str> {
    s.split_terminator(',')
}

fn pair(s: &str) -> Checked<(&str, &str)> {
    s.split_once(':').ok_or_else(|| "expected key:value".into())
}

fn index(s: &str, ids: &[&str]) -> Checked<u8> {
    ids.iter().position(|&id| id == s).map(|i| i as u8).ok_or_else(|| format!("unknown id: {s}"))
}

fn tile(s: &str, prefix: &str, n: usize) -> Checked<usize> {
    let id = s.strip_prefix(prefix).ok_or_else(|| format!("expected {prefix} tile"))?;
    let k = number(id, n as u8, prefix)?;
    check(k > 0, prefix)?;
    Ok((k - 1) as usize)
}

fn printed(s: &str, prefix: &str, ids: &[u8]) -> Checked<usize> {
    let k = tile(s, prefix, ids.len())? as u8 + 1;
    ids.iter().position(|&v| v == k).ok_or_else(|| format!("unknown {prefix} tile"))
}

fn bonus(s: &str) -> Checked<u8> {
    index(s, &["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"])
}

/// A tile that may be gone, or not be there yet.
fn maybe(s: &str, ids: &[&str]) -> Checked<u8> {
    if nullable(s) {
        Ok(NONE)
    } else {
        index(s, ids)
    }
}

fn nullable(s: &str) -> bool {
    matches!(s, "" | "null")
}

fn array<const K: usize>(s: &str, max: u8, field: &str) -> Checked<[u8; K]> {
    let a = list(s).map(|k| number(k, max, field)).collect::<Checked<Vec<_>>>()?;
    a.try_into().map_err(|_| format!("expected {K} values in {field}"))
}

fn mask(s: &str, id: impl Fn(&str) -> Checked<usize>) -> Checked<u32> {
    let mut m = 0;
    for t in list(s) {
        let flag = 1 << id(t)?;
        check(m & flag == 0, "duplicate tile")?;
        m |= flag;
    }
    Ok(m)
}

fn cell(s: &str, valid: Mask) -> Checked<usize> {
    let i = s.is_ascii().then(|| parse(s)).flatten().filter(|&x| bit(x) & valid != 0);
    i.ok_or_else(|| format!("invalid hex: {s}"))
}

fn cells(s: &str, valid: Mask) -> Checked<Mask> {
    let mut m = 0;
    for name in list(s) {
        m |= bit(cell(name, valid & !m)?);
    }
    Ok(m)
}

fn choices(q: &Query, k: usize) -> Checked<Player> {
    let f = |key: &str| get(q, &format!("state.players.{k}.{key}"));
    let mut p = Player::new();
    let h = f("display")?;
    let fac = f("faction")?;
    let pal = f("palace")?;
    let b = f("bonus")?;
    if !nullable(h) {
        p.home = index(h, &TERRAIN_IDS)?;
    }
    if !nullable(fac) {
        p.faction = index(fac, &FACTION_IDS)?;
    }
    if !nullable(pal) {
        p.palace = (tile(pal, "", XPALACES)? + 1) as u8;
    }
    if !nullable(b) {
        p.bonus = bonus(b)?;
    }
    Ok(p)
}

// Each draft choice locks one category. Replaying in a different order within
// the allowed categories gives the same state, including remaining picks.
fn draft(mut st: State, q: &Query, picks: &[Player], who: u8) -> Checked<State> {
    let mut legal = Vec::new();
    while st.phase == PH_DRAFT {
        let p = &picks[st.to_move()];
        st.legal(&mut legal);
        let act = legal.iter().copied().find(|&a| {
            let a = a as usize;
            a == A_COLOR + p.home as usize
                || FACTIONS.of(a) == Some(p.faction as usize)
                || BONUSES.of(a) == Some(p.bonus as usize)
                || PALACES.of(a).is_some_and(|i| i + 1 == p.palace as usize)
        });
        let Some(a) = act else { break };
        st.apply(a as usize);
    }
    check(st.phase == PH_DRAFT && st.top().who == who && get(q, "ask")? == "draft", "draft pick")?;
    if let Some(v) = q.get("amount") {
        check(number(v, 20, "amount")? == st.top().a, "draft pick index")?;
    }
    for (p, want) in st.p.iter().zip(picks) {
        check(
            (p.home, p.faction, p.bonus, p.palace) == (want.home, want.faction, want.bonus, want.palace),
            "draft choices",
        )?;
    }
    Ok(st)
}

fn load_player(st: &mut State, q: &Query, k: usize, mut p: Player, changed: Mask) -> Checked<()> {
    let path = format!("state.players.{k}.");
    let f = |key: &str| get(q, &format!("{path}{key}"));
    let num = |key: &str, max: u8| number(f(key)?, max, key);
    let standard = st.cfg.draft == DRAFT_STANDARD;
    check(p.home != NONE && p.faction != NONE && p.bonus != NONE, "unfinished draft")?;
    check(st.colors & (1 << p.home) != 0, "display")?;
    st.colors &= !(1 << p.home);
    if standard {
        check(st.set_faction[p.home as usize] == p.faction, "standard faction")?;
    } else {
        check(st.factions & (1 << p.faction) != 0 && p.palace != 0, "faction or palace")?;
        st.factions &= !(1 << p.faction);
    }
    if p.palace != 0 {
        check(st.palaces & (1 << p.palace) != 0, "unavailable palace")?;
        st.palaces &= !(1 << p.palace);
    }
    p.vp = f("vp")?.parse::<i16>().ok().filter(|x| (0..=4000).contains(x)).ok_or("invalid vp")?;
    p.coins = num("coins", 255)? as i16;
    p.tools = num("tools", 200)? as i16;
    p.scholars = num("scholars", 7)?;
    p.deployed = num("deployed", 7 - p.scholars)?;
    p.bowl = array(f("bowls")?, 14, "bowls")?;
    check(p.bowl.iter().sum::<u8>() <= 14, "power token count")?;
    p.books = array(f("books")?, 32, "books")?;
    p.sci = array(f("levels")?, 12, "levels")?;
    for (d, &level) in p.sci.iter().enumerate() {
        if level == 12 {
            check(st.top12[d] == NONE, "two players at level 12")?;
            st.top12[d] = k as u8;
        }
    }
    p.sail = num("sail", 3)?;
    p.tf = num("terra", 2)?;
    p.annex = num("annexes", 2)?;
    p.comps = mask(f("competencies")?, |t| tile(t, "C", XCOMP))?;
    for i in 0..XCOMP {
        if p.has_comp(i) {
            check(st.comp_left[i] != 0, "competency supply")?;
            st.comp_left[i] -= 1;
        }
    }
    p.innov = mask(f("innovations")?, |t| tile(t, "I", XINNOV))?;
    p.n_innov = p.innov.count_ones() as u8;
    check(p.n_innov <= 3, "innovation limit")?;
    for i in 0..XINNOV {
        if p.has_innov(i) {
            check(st.innov_at[i] != NONE, "unavailable innovation")?;
            st.innov_at[i] = NONE;
        }
    }
    for t in list(f("cities")?) {
        let i = printed(t, "CT", &CITY_IDS)?;
        check(st.city_left[i] > 0, "city supply")?;
        p.cities[i] += 1;
        st.city_left[i] -= 1;
    }
    let (own, used) = (p.city_count() + key_first(q, k, &p) as u8, used_keys(&p));
    p.keys = match f("keys").ok().and_then(|n| number(n, NCITY as u8, "keys").ok()) {
        // more than there are tiles: several cities at once, or one whose tile waits below the question
        Some(told) if st.phase == PH_ACTION && get(q, "who")? == k.to_string() && told + used > own => told,
        _ => own.checked_sub(used).ok_or("not enough city keys")?,
    };
    p.used = mask(f("used")?, |t| index(t, &SPECIAL_IDS).map(usize::from))?;
    if st.cfg.exp > 0 {
        p.locks = num("locks", LOCKS)?;
        p.chrono = cells(f("projections")?, st.m().land)?;
        check(p.chrono.count_ones() <= (7 - p.scholars - p.deployed) as u32, "scholars on projections")?;
        p.libella = mask(f("libella")?, |t| tile(t, "L", NLIBELLA))? as u8;
        check(p.libella == 0 || p.faction == LIBELLAS, "Libella tiles")?;
        for (key, out, ids) in [("future", &mut p.future[..], &FUTURE_IDS[..]), ("profit", &mut p.profit[..], &SIDE_IDS[..])] {
            // an empty list if the player has none
            let raw = f(key)?;
            check(list(raw).count() == out.len() || raw.is_empty(), key)?;
            for (v, s) in out.iter_mut().zip(raw.split(',')) {
                *v = maybe(s, ids)?;
                check(*v == NONE || p.faction == FUTURISTS, key)?;
            }
        }
    }
    p.passed = st.next_order[..st.n_passed as usize].contains(&(k as u8));
    st.p[k] = p;
    for b in list(f("buildings")?) {
        let (hex, kind) = pair(b)?;
        let x = cell(hex, st.m().land & !st.occupied())?;
        if changed & bit(x) == 0 {
            // BGA records the building's terrain implicitly in its owner.
            st.set_terrain(x, p.home);
        }
        check(st.terrain_at(x) == p.home, "terrain at building")?;
        let neutral = kind.ends_with(" neutral");
        let kind = index(kind.strip_suffix(" neutral").unwrap_or(kind), &KIND_IDS)? as usize;
        if neutral {
            check((st.neutral & st.p[k].occ).count_ones() < 5, "neutral building count")?;
        } else {
            check(kind < SUPPLY.len() && st.p[k].cnt[kind] < SUPPLY[kind], "building supply")?;
        }
        st.put(k, x, kind, neutral);
    }
    for b in list(f("bridges")?) {
        let (a, z) = b.split_once('-').ok_or("invalid bridge")?;
        let (x, d) = bridge_between(cell(a, st.m().land)?, cell(z, st.m().land)?).ok_or("bad bridge geometry")?;
        // Board Game Arena has let others cross land too while the Moles play
        let moles = (0..st.n()).any(|k| get(q, &format!("state.players.{k}.faction")) == Ok(FACTION_IDS[MOLES as usize]));
        check(st.bridge_spots(k, moles)[d] & bit(x) != 0, "bridge location or supply")?;
        let i = st.n_bridge as usize;
        st.bridge[i] = (x as u8, bridge_target(x, d).unwrap() as u8);
        st.bridge_owner[i] = k as u8;
        st.n_bridge += 1;
        st.p[k].bridges += 1;
    }
    let p = &mut st.p[k];
    p.palace_on = p.palace != 0 && p.cnt[PALACE] > 0;
    p.start_ws = p.cnt[WORKSHOP];
    p.start_tower = p.faction == OMAR && st.kinds[TOWER] & p.occ != 0;
    if st.phase == PH_SETUP {
        p.start_spades = (p.home == DESERT) as u8 + 2 * p.has_comp(CP_SPADES) as u8;
    }
    for (name, value) in
        [("passed", p.passed.to_string()), ("keys", p.keys.to_string()), ("palace_active", p.palace_on.to_string())]
    {
        if let Ok(raw) = f(name) {
            let normalized = match (name, raw) {
                ("passed" | "palace_active", "1") => "true",
                ("passed" | "palace_active", "0") => "false",
                _ => raw,
            };
            check(value == normalized, &format!("{path}{name}"))?;
        }
    }
    Ok(())
}

fn public_board(st: &mut State, q: &Query, picks: Vec<Player>, pass_gain: bool) -> Checked<()> {
    let n = st.n();
    let f = |key: &str| get(q, &format!("state.{key}"));
    let mut seen = 0;
    for (i, raw) in list(f("order")?).enumerate() {
        let seat = number(raw, n as u8 - 1, "order")?;
        check(seen & (1 << seat) == 0, "duplicate seat")?;
        seen |= 1 << seat;
        st.order[i] = seat;
    }
    check(seen == (1 << n) - 1, "incomplete order")?;
    for raw in list(f("passed")?) {
        let seat = number(raw, n as u8 - 1, "passed")?;
        check(!st.next_order.contains(&seat), "duplicate pass")?;
        st.next_order[st.n_passed as usize] = seat;
        st.n_passed += 1;
    }
    check(
        match st.phase {
            PH_SETUP | PH_INCOME => st.n_passed == 0,
            // the last one can still be asked what the points for passing bring
            PH_ACTION => {
                let last = st.next_order[st.n_passed.max(1) as usize - 1];
                let late = last != NONE && picks[last as usize].faction == FUTURISTS && get(q, "ask")? != "main";
                st.n_passed < n as u8 || pass_gain || late
            }
            _ => st.n_passed == n as u8,
        },
        "number of passed players",
    )?;
    let mut changed = 0;
    for record in list(f("terrain")?) {
        let (name, t) = pair(record)?;
        let x = cell(name, st.m().land & !changed)?;
        changed |= bit(x);
        st.set_terrain(x, index(t, &TERRAIN_IDS)?);
    }
    if st.cfg.exp > 0 {
        let white = f("white_bridge")?;
        // before the bridges are laid: it is one more than three
        st.white = if nullable(white) { NONE } else { number(white, n as u8 - 1, "white_bridge")? };
    }
    let standard = st.cfg.draft == DRAFT_STANDARD;
    let mut pool = st.bonus;
    let mut taken = 0;
    for (k, p) in picks.into_iter().enumerate() {
        load_player(st, q, k, p, changed)?;
        if standard {
            pool |= 1 << st.set_bonus[p.home as usize];
        }
        check(taken & (1 << p.bonus) == 0, "duplicate bonus")?;
        taken |= 1 << p.bonus;
    }
    if standard {
        st.colors = 0;
    }
    if st.cfg.exp > 0 {
        st.fresh = cells(f("placed_now")?, st.projections())?;
        check(st.white == NONE || st.p[st.white as usize].has_innov(IN_PONTE), "white_bridge")?;
    }
    st.check_future()?;
    st.bonus = 0;
    for record in list(f("open_bonus")?) {
        let (b, c) = pair(record)?;
        let i = bonus(b)?;
        check((st.bonus | taken) & (1 << i) == 0, "bonus already taken")?;
        st.bonus |= 1 << i;
        st.bonus_coins[i as usize] = number(c, 6, "bonus coins")?;
    }
    check(st.bonus | taken == pool, "bonus tile pool")?;
    st.annex = cells(f("annexed")?, st.occupied())?;
    if let Some(seeds) = q.get("city_seeds") {
        let marks = cells(seeds, st.occupied() | st.m().river)?;
        for x in Bits(marks) {
            if st.m().river & bit(x) != 0 {
                let owner = (0..n).find(|&k| st.p[k].palace_is(14)).ok_or("river city needs Palace 14")?;
                let linked = expand(bit(x)) & st.p[owner].occ;
                check(linked != 0, "empty river city")?;
                st.city |= bit(x) | st.group(owner, linked);
            } else {
                let owner = (0..n).find(|&k| st.p[k].occ & bit(x) != 0).ok_or("missing city owner")?;
                st.city |= st.group(owner, bit(x));
            }
        }
        if let Ok(full) = f("in_city") {
            check(st.city == cells(full, st.occupied() | st.m().river)?, "in_city")?;
        }
    } else {
        st.city = cells(f("in_city")?, st.occupied() | st.m().river)?;
    }
    if q.get("bga_start").is_some_and(|v| v == "1") {
        check(st.phase == PH_SETUP, "bga_start is only for starting benefits")?;
        starting_benefits(st)?;
    }
    for p in &st.p[..n] {
        let count = (p.occ & st.annex).count_ones() + p.annex as u32;
        check(count == 2 * p.has_comp(CP_ANNEX) as u32, "annex supply")?;
    }
    st.used_power = mask(f("used_power")?, |s| tile(s, "P", 6))? as u8;
    st.used_book = mask(f("used_book")?, |s| printed(s, "B", &BOOK_IDS))? as u16;
    check(st.used_book & !st.book_actions.iter().fold(0u16, |m, &i| m | 1 << i) == 0, "unavailable book action")?;
    let slots = f("scholars_placed")?;
    check(list(slots).count() == 4, "scholars_placed")?;
    for (d, s) in list(slots).enumerate() {
        let (a, b) = pair(s)?;
        let doubles = number(b, 3, "2-space count")?;
        check(n != 2 || doubles > 0, "missing neutral scholar")?;
        st.slots[d] = number(a, 1, "3-space count")? | ((1 << doubles) - 1) << 1;
    }
    let deployed: u32 = st.p.iter().map(|p| p.deployed as u32).sum();
    check(
        st.slots.iter().map(|s| s.count_ones()).sum::<u32>() == deployed + if n == 2 { 4 } else { 0 },
        "deployed scholars",
    )?;
    if let Ok(values) = f("level12") {
        check(list(values).count() == 4, "level12")?;
        for (v, &seat) in list(values).zip(st.top12.iter()) {
            check(if nullable(v) { seat == NONE } else { number(v, n as u8 - 1, "level12")? == seat }, "level12")?;
        }
    }
    if let Ok(raw) = f("neutral_levels") {
        check(if n == 2 { array(raw, 30, "neutral_levels")? == st.ghost } else { raw.is_empty() }, "neutral_levels")?;
    }
    if let Ok(raw) = f("palaces_left") {
        check(mask(raw, |v| tile(v, "", XPALACES).map(|i| i + 1))? == st.palaces, "palaces_left")?;
    }
    let cities = if st.cfg.exp > 0 { XCITY } else { NCITY };
    let dealt = (0..XCOMP).filter(|&i| st.comp_at[i] != NONE).fold(0u32, |m, i| m | 1 << i);
    for (key, left, pre, all) in
        [("cities_left", &st.city_left[..], "CT", (1u32 << cities) - 1), ("competencies_left", &st.comp_left[..], "C", dealt)]
    {
        if let Ok(raw) = f(key) {
            let mut seen = 0;
            for s in list(raw) {
                let (name, v) = pair(s)?;
                let i = if pre == "CT" { printed(name, pre, &CITY_IDS)? } else { tile(name, pre, XCOMP)? };
                seen |= 1 << i;
                check(number(v, 4, key)? == left[i], key)?;
            }
            check(seen == all, key)?;
        }
    }
    Ok(())
}

fn used_keys(p: &Player) -> u8 {
    p.sci.iter().filter(|&&v| v >= 8).count() as u8
}

/// Is the key of the city whose tile player `k` has to choose there already? It is if something else was
/// taken before the tile. Where nobody says so, a key that has been used without a tile for it shows it.
fn key_first(q: &Query, k: usize, p: &Player) -> bool {
    let is = |name: &str, value: &str| get(q, name).is_ok_and(|v| v == value);
    is("ask", "city") && is("who", &k.to_string()) && (is("amount", "1") || used_keys(p) == p.city_count() + 1)
}

fn decision(st: &State, q: &Query, who: u8) -> Checked<Task> {
    let name = get(q, "ask")?;
    let kind = (T_PLACE..=T_LIZBUILD)
        .chain(T_CHRONO..=T_FUTURE)
        .find(|&kind| kind != T_ENDTURN && ask(Task { kind, ..Task::default() }) == name)
        .or(match name {
            "free workshop" => Some(T_LIZBUILD),
            "profit side" | "tile order" => Some(T_ORDER15),
            _ => None,
        })
        .filter(|&kind| kind < TASK_KINDS as u8 || st.cfg.exp > 0)
        .ok_or_else(|| format!("unknown decision: {name}"))?;
    let p = &st.p[who as usize];
    let a = match kind {
        T_LIZBUILD if name == "free workshop" => 1,
        T_FUTURE => number(get(q, "amount")?, 4, "amount")?,
        T_LEECH | T_GAINBOOK | T_PAYBOOK | T_ADVANCE | T_ADVONE | T_KEY | T_SPADES | T_NEUTRAL | T_ORDER15 => {
            number(get(q, "amount")?, 32, "amount")?
        }
        T_PLACE => opt(q, "amount", 1, (p.faction == MONKS) as u8)?,
        T_BRIDGE => opt(q, "amount", 2, 0)?,
        T_MAIN => opt(q, "amount", 1, 0)?,
        T_CITY => opt(q, "amount", 1, 0)?.max(key_first(q, who as usize, p) as u8),
        _ => opt(q, "amount", 0, 0)?,
    };
    let flags = match kind {
        T_SPADES if st.phase != PH_ACTION => SP_NOBUY,
        T_SPADES => SP_BUILD,
        T_KEY => 1,
        _ => 0,
    };
    let b = opt(q, "b", 31, flags)?;
    let d = opt(q, "d", MODE_FLIGHT, 0)?;
    let c = match q.get("c") {
        Some(s) if !nullable(s) && s != "255" => {
            let river = st.m().river;
            let x = if let Ok(x) = s.parse::<usize>() { x } else { cell(s, st.m().land | river)? };
            // the hex of a new city is one of its buildings, or the river hex in its middle
            let good = if kind == T_CITY { p.occ | river } else { st.m().land & !st.occupied() };
            check(x < N && bit(x) & good != 0, "pending hex")?;
            x as u8
        }
        _ => NONE,
    };
    // the bridges of a new city can be counted
    let count = kind == T_CITY && c != NONE && q.get("b").is_none();
    let b = if count { st.city_bridges(who as usize, c as usize) } else { b };
    if d > 0 {
        let on = st.phase == PH_ACTION && matches!(kind, T_LIZBUILD | T_NEUTRAL) || matches!(st.phase, PH_ACTION | PH_SCIENCE) && kind == T_SPADES;
        check(on, "jump decision")?;
        check(
            if d == MODE_TUNNEL { p.faction == MOLES && kind != T_LIZBUILD } else { p.palace_is(9) && p.scholars > 0 },
            "jump mode",
        )?;
    }
    if c != NONE {
        check(matches!(kind, T_SPADES | T_LIZBUILD) || kind == T_CITY && p.has_innov(IN_PONTE), "unexpected hex")?;
    }
    let valid = match kind {
        // BGA may explicitly offer one power where the simulator auto-accepts.
        T_LEECH => a >= 1 && a <= 2 * p.bowl[0] + p.bowl[1] && a as i16 <= p.vp + 1,
        T_GAINBOOK => (1..=8).contains(&a) && b < 4,
        T_PAYBOOK => (1..=5).contains(&a) && b < 4 && p.books[b as usize..].iter().sum::<u8>() >= a,
        T_ADVANCE | T_ADVONE => (1..=8).contains(&a),
        T_KEY => a < 4 && (1..=4).contains(&b) && p.keys > 0 && p.sci[a as usize] == 7,
        T_NEUTRAL => (a as usize) < KINDS && (st.neutral & p.occ).count_ones() < 5,
        T_ORDER15 if name == "tile order" => {
            p.faction == LIBELLAS && matches!(a, 5 | 6)
                || a == 7 && st.phase == PH_SETUP && p.faction == INVENTORS && p.has_comp(CP_CHRONO)
        }
        T_ORDER15 if name == "profit side" => {
            st.phase == PH_SETUP && p.faction == FUTURISTS && matches!(a, 3 | 4)
        }
        T_ORDER15 => {
            if st.phase == PH_SETUP {
                a == 1
            } else {
                a == 0 || a == 2
            }
        }
        T_FREEGUILD | T_PLACEGUILD | T_DOWN => {
            p.cnt[GUILD] < SUPPLY[GUILD] && (kind != T_FREEGUILD || b == 0 || b == 1 && p.faction == URBANEERS)
        }
        T_PALACE => p.palace == 0 && p.cnt[PALACE] == 1,
        T_BRIDGE => {
            b <= 1
                && match a {
                    0 => true,
                    1 => p.faction == MOLES,
                    _ => p.has_innov(IN_PONTE) && st.white == NONE,
                }
        }
        T_LIBELLA => p.libella != 0,
        T_FUTURE => st.phase == PH_SETUP && p.faction == FUTURISTS && matches!(a, 2 | 4),
        T_LIZBUILD if a == 1 => st.cfg.exp > 0 && st.phase == PH_ACTION && p.cnt[WORKSHOP] < SUPPLY[WORKSHOP],
        T_LIZBUILD => p.faction == LIZARDS && p.cnt[WORKSHOP] < SUPPLY[WORKSHOP],
        // BGA may ask about a Workshop after charging for the transform.
        // This zero-spade case is restricted to a single validated hex below.
        T_SPADES if q.contains_key("after_transform") => {
            a == 0 && b == SP_AFTER_TRANSFORM && !q.contains_key("c") && !q.contains_key("d")
        }
        T_SPADES if b & SP_MORE != 0 => {
            b == SP_MORE
                && a == 0
                && c != NONE
                && d == MODE_NORMAL
                && spades_between(st.terrain_at(c as usize), p.home) == 2
                && p.can_pay(p.spade_rate(), 0, 0, 0)
        }
        T_SPADES => {
            a <= 4
                && (a > 0 || d != MODE_NORMAL)
                // after a tunnel or a flight there is no second one
                && (st.phase == PH_ACTION || b & !SP_NOMODE == SP_NOBUY)
                && (c == NONE
                    || (b & (SP_BUILD | SP_LATE) == 0
                        && st.terrain_at(c as usize) == p.home
                        && p.cnt[WORKSHOP] < SUPPLY[WORKSHOP]))
        }
        _ => true,
    };
    check(valid, name)?;
    Ok(Task { kind, who, a, b, c, d })
}

fn flow(st: &mut State, a: u8, b: u8) {
    st.push(Task { kind: T_FLOW, a, b, ..Task::default() });
}

// BGA credits initial resources only after the first buildings. The network
// trained on positions where they were already present. Derive just the
// guaranteed benefits using the same functions as normal setup. Resolve no
// choices on behalf of the player and never apply an observed reward twice.
fn starting_benefits(st: &mut State) -> Checked<()> {
    let mut scratch = st.clone();
    for i in 0..st.n() {
        let p = &mut st.p[i];
        check(p.comps == 0 || (matches!(p.faction, MONKS | INVENTORS) && p.comps.count_ones() == 1), "starting competency")?;
        scratch.sp = 0;
        scratch.p[i] = Player { home: p.home, faction: p.faction, ..Player::new() };
        scratch.personal_setup(i);
        if p.comps != 0 {
            let c = p.comps.trailing_zeros() as usize;
            scratch.comp_left[c] = 4;
            scratch.take_competency(i, c);
        }
        let base = scratch.p[i];
        p.vp = p.vp.max(base.vp);
        p.coins = p.coins.max(base.coins);
        p.tools = p.tools.max(base.tools);
        p.scholars = p.scholars.max(base.scholars);
        p.sail = p.sail.max(base.sail);
        p.locks = p.locks.max(base.locks);
        check(p.scholars + p.deployed + p.chrono.count_ones() as u8 <= 7, "starting scholars")?;
        // A fixed level may have crossed a power threshold. Keep extra
        // charges that have already been shown for a freely chosen level.
        let charge = |p: &Player| p.bowl[1] + 2 * p.bowl[2];
        if charge(p) < charge(&base) {
            p.bowl = base.bowl;
        }
        for d in 0..4 {
            p.sci[d] = p.sci[d].max(base.sci[d]);
            p.books[d] = p.books[d].max(base.books[d]);
        }
        if p.occ & st.annex == 0 {
            p.annex = p.annex.max(base.annex);
        }
        p.start_spades = base.start_spades;
    }
    for i in 0..XBONUS {
        if st.bonus & (1 << i) != 0 {
            st.bonus_coins[i] = st.bonus_coins[i].max(1);
        }
    }
    Ok(())
}

// The observed active seat and pieces are authoritative: the Monks' placement
// and competency may happen in a different order on BGA. Use the ordinary
// setup queues for the future, subtracting completed choices and the current
// request. The standard simulator's setup order remains unchanged.
fn bga_setup_flow(st: &mut State, t: Task, q: &Query) -> Checked<()> {
    let n = st.n();
    let who = t.who as usize;
    let mut left = st.placement_queue();
    for (i, p) in st.p[..n].iter().enumerate() {
        let monks = p.faction == MONKS;
        check(
            p.cnt[GUILD] == 0
                && p.cnt[SCHOOL] == 0
                && p.cnt[PALACE] == 0
                && p.cnt[UNIVERSITY] <= monks as u8
                && p.start_ws <= if monks { 0 } else { 2 },
            "starting buildings",
        )?;
        for _ in 0..p.start_ws + p.cnt[UNIVERSITY] + p.start_tower as u8 {
            let j = left.iter().position(|&(s, _)| s as usize == i).ok_or("too many starting pieces")?;
            left.remove(j);
        }
        // the Futurists' projection, and the competency that waits for it
        left.retain(|&(s, kind)| s as usize != i || !(kind == 2 && p.chrono != 0 || kind == 3 && p.comps != 0));
    }
    // it is asked for where the queue has it
    let late = left.iter().any(|x| x.1 == 3);
    let p = st.p[who];
    match t.kind {
        T_PLACE => {
            let j = left.iter().position(|&slot| slot == (t.who, t.a)).ok_or("no placement remaining for this player")?;
            left.remove(j);
        }
        T_COMP => {
            check(matches!(p.faction, MONKS | INVENTORS) && p.comps == 0, "starting competency already chosen")?;
            left.retain(|&x| x != (t.who, 3));
        }
        T_CHRONO => {
            check(p.faction == FUTURISTS || p.has_comp(CP_CHRONO), "starting projection")?;
            left.retain(|&x| x != (t.who, 2));
        }
        T_FUTURE => {}
        T_ORDER15 if matches!(t.a, 3 | 4) => {}
        T_ORDER15 if t.a == 7 => check(p.has_comp(CP_CHRONO), "starting projection")?,
        T_BRIDGE => check(p.faction == RIVER_GUARDS || p.libella != 0b1111, "starting bridge")?,
        T_GAINBOOK if p.has_comp(CP_LOCK) => check(t.a == 1, "starting book")?,
        T_ADVANCE => check(p.faction == LIZARDS && t.a <= 2, "starting level")?,
        T_GAINBOOK => check(p.home == WASTELAND && t.a == 1, "starting book")?,
        T_NEUTRAL | T_ORDER15 => check(p.has_comp(CP_TOWER), "starting tower")?,
        T_SPADES => {
            check(t.a <= p.start_spades, "starting spades")?;
            st.p[who].start_spades = 0;
        }
        _ => return Err("invalid starting benefits decision".into()),
    }
    if let Some(v) = q.get("spades_done") {
        for s in list(v) {
            let i = number(s, n as u8 - 1, "spades_done")? as usize;
            check(i != who || t.kind != T_SPADES, "spades already resolved")?;
            st.p[i].start_spades = 0;
        }
    }
    flow(st, F_SETUP_COMP, 0);
    // Personal choices are deferred until after the buildings. Infer the
    // remaining number only from already visible levels and books.
    for k in (0..n).rev() {
        let i = st.order[k] as usize;
        let p = st.p[i];
        if p.home == WASTELAND && !(i == who && t.kind == T_GAINBOOK) {
            let from_tile = if p.comps == 0 { 0 } else { st.comp_at[p.comps.trailing_zeros() as usize] % 3 };
            if p.books_total() == from_tile {
                st.task(T_GAINBOOK, i, 1, 0);
            }
        }
        if p.faction == LIZARDS && !(i == who && t.kind == T_ADVANCE) {
            let base = if p.home == FOREST { 4 } else { 0 };
            let used = p.sci.iter().sum::<u8>().saturating_sub(base);
            if used < 2 {
                st.task(T_ADVANCE, i, 2 - used, 0);
            }
        }
        if p.faction == MONKS && p.cnt[UNIVERSITY] == 1 && p.comps == 0 && !late && !(i == who && t.kind == T_COMP) {
            st.task(T_COMP, i, 0, 0);
        }
    }
    for &(seat, kind) in left.iter().rev() {
        st.setup_task(seat as usize, kind);
    }
    st.future_questions(t);
    if t.kind == T_SPADES && q.get("pending").is_some_and(|v| v == "neutral") {
        check(p.has_comp(CP_TOWER), "pending starting Tower")?;
        st.task(T_NEUTRAL, who, TOWER as u8, 0);
    }
    if t.kind == T_SPADES && q.get("pending").is_some_and(|v| v == "projection") {
        check(p.has_comp(CP_CHRONO), "pending starting projection")?;
        st.task(T_CHRONO, who, 0, 0);
    }
    Ok(())
}

// Reconstruct flow *under* the public request. Income / round bonuses have
// already been deposited. Queue just the remaining decisions, never the income.
fn setup_flow(st: &mut State, t: Task, q: &Query) -> Checked<()> {
    if q.get("bga_start").is_some_and(|v| v == "1") {
        return bga_setup_flow(st, t, q);
    }
    let who = t.who as usize;
    let n = st.n();
    let queue = st.placement_queue();
    // what follows the buildings: the Futurists' projection, the Monks' competency
    let placements: Vec<_> = queue.iter().copied().filter(|x| x.1 < 2).collect();
    let more = queue.len() - placements.len();
    let count: usize =
        st.p[..n].iter().map(|p| p.start_ws as usize + p.start_tower as usize + p.cnt[UNIVERSITY] as usize).sum();
    check(count <= placements.len(), "setup buildings")?;
    for i in 0..n {
        let p = st.p[i];
        let actual = p.start_ws as usize + p.start_tower as usize + p.cnt[UNIVERSITY] as usize;
        check(
            actual == placements[..count].iter().filter(|&&(s, _)| s as usize == i).count()
                && p.start_ws <= 2
                && p.cnt[UNIVERSITY] == (p.faction == MONKS && actual == 1) as u8,
            "placement order",
        )?;
    }
    match t.kind {
        T_ADVANCE | T_GAINBOOK | T_FUTURE | T_ORDER15 if count == 0 => {
            flow(st, F_SETUP_PLACE, 0);
            for i in (who..n).rev() {
                if st.p[i].home == WASTELAND && (i != who || t.kind != T_GAINBOOK) {
                    st.task(T_GAINBOOK, i, 1, 0);
                }
                if st.p[i].faction == LIZARDS && i != who {
                    st.task(T_ADVANCE, i, 2, 0);
                }
                if st.p[i].faction == FUTURISTS && i != who {
                    st.future_setup(i);
                }
            }
            st.future_questions(t);
        }
        T_PLACE => {
            check(placements.get(count) == Some(&(t.who, t.a)), "setup placement")?;
            flow(st, F_SETUP_PLACE, count as u8 + 1);
        }
        T_CHRONO if st.p[who].faction == FUTURISTS => {
            check(count == placements.len(), "starting projection")?;
            flow(st, F_SETUP_PLACE, count as u8 + 1);
        }
        T_COMP | T_NEUTRAL | T_CHRONO | T_GAINBOOK if st.p[who].faction == MONKS => {
            check(count == placements.len(), "Monks placement")?;
            flow(st, F_SETUP_PLACE, (count + more) as u8);
        }
        T_BRIDGE => {
            check(count == placements.len() && st.p[who].faction == RIVER_GUARDS, "starting bridge")?;
            for p in &mut st.p[..who] {
                p.start_spades = 0;
            }
            if who + 1 < n {
                flow(st, F_SETUP_COMP, t.who + 1);
            } else {
                flow(st, F_INCOME, 0);
            }
            st.setup_spades(who);
        }
        T_COMP | T_NEUTRAL | T_ORDER15 | T_SPADES | T_CHRONO | T_GAINBOOK => {
            check(count == placements.len(), "incomplete starting buildings")?;
            for p in &mut st.p[..who] {
                p.start_spades = 0;
            }
            if t.kind == T_SPADES {
                st.p[who].start_spades = 0;
                if q.get("pending").is_some_and(|p| p == "neutral") {
                    flow(st, F_SETUP_SPADES, t.who);
                    st.task(T_NEUTRAL, who, TOWER as u8, 0);
                } else if q.get("pending").is_some_and(|p| p == "projection") {
                    flow(st, F_SETUP_SPADES, t.who);
                    st.task(T_CHRONO, who, 0, 0);
                } else if who + 1 < n {
                    flow(st, F_SETUP_COMP, t.who + 1);
                } else {
                    flow(st, F_INCOME, 0);
                }
            } else {
                check(st.p[who].faction == INVENTORS, "setup faction")?;
                flow(st, F_SETUP_SPADES, t.who);
                if matches!(t.kind, T_NEUTRAL | T_CHRONO) && st.p[who].home == DESERT && q.get("pending").is_some_and(|p| p == "spades done") {
                    st.p[who].start_spades = 0;
                }
            }
        }
        _ => return Err("invalid setup task".into()),
    }
    Ok(())
}

fn income_flow(st: &mut State, t: Task, q: &Query) -> Checked<()> {
    // a level can bring the Futurists to their tiles at 30 and 40 points
    check(
        matches!(t.kind, T_ADVANCE | T_KEY | T_GAINBOOK)
            || t.kind == T_CHRONO && st.p[t.who as usize].faction == FUTURISTS,
        "income task",
    )?;
    flow(st, F_ACTION, 0);
    for k in (0..st.n()).rev() {
        let seat = st.order[k];
        let i = seat as usize;
        let mut books = st.income_of(i).4 + st.future_books(i);
        // BGA can let this player take books before choosing the science step.
        if t.who == seat && t.kind == T_ADVANCE {
            books = opt(q, "income_books", books, books)?;
        }
        if books > 0 && !(t.who == seat && t.kind == T_GAINBOOK) {
            st.task(T_GAINBOOK, i, books, 0);
        }
        if t.who == seat {
            break;
        }
        let levels = st.p[i].income_levels();
        if levels > 0 {
            st.task(T_ADVANCE, i, levels, 0);
        }
    }
    Ok(())
}

fn science_flow(st: &mut State, t: Task) -> Checked<()> {
    let tile = &ROUND_TILES[st.round_tiles[st.round as usize - 1] as usize];
    check(matches!((tile.reward, t.kind), (RW_BOOK, T_GAINBOOK) | (RW_SPADE, T_SPADES)), "science bonus")?;
    flow(st, F_NEXT_ROUND, 0);
    for k in (0..st.n()).rev() {
        let seat = st.next_order[k];
        if seat == t.who {
            break;
        }
        let p = st.p[seat as usize];
        let count = (p.sci[tile.disc] + 3 * (p.faction == BLESSED) as u8) / tile.per;
        if count > 0 {
            st.task(t.kind, seat as usize, count, if t.kind == T_SPADES { SP_NOBUY } else { 0 });
        }
    }
    Ok(())
}

// BGA can register a pass and exchange the bonus before asking for the
// School tile's science steps. Do not replay T_PASS2. Only the observed
// pending C12 award may need to be scored after the levels are chosen.
fn pass_gain_flow(st: &mut State, t: Task, q: &Query) -> Checked<()> {
    let who = t.who as usize;
    let lowest = q.contains_key("bga_pass_lowest");
    let school_bonus = if st.round == 6 {
        st.p[who].bonus == RB_SCHOOL
    } else {
        st.bonus & (1 << RB_SCHOOL) != 0 && st.bonus_coins[RB_SCHOOL as usize] == 0
    };
    check(
        st.next_order[..st.n_passed as usize].last() == Some(&t.who)
            && school_bonus
            && (!lowest || st.p[who].has_comp(CP_LOWEST))
            && t.kind == T_ADVANCE
            && (1..=st.count_kind(who, SCHOOL)).contains(&t.a)
            && t.b == 0
            && opt(q, "turn", st.n() as u8 - 1, t.who)? == t.who
            && opt(q, "conv_min", 0, 0)? == 0
            && get(q, "state.power_queue")?.is_empty()
            && q.get("pending").is_none_or(String::is_empty),
        "post-pass School levels",
    )?;
    st.p[who].begin_action();
    st.task(T_ENDTURN, who, u8::from(lowest), 0);
    Ok(())
}

fn action_flow(st: &mut State, t: Task, q: &Query) -> Checked<()> {
    let who = t.who as usize;
    let max = st.n() as u8 - 1;
    let actor = if t.kind == T_LEECH { number(get(q, "turn")?, max, "turn")? } else { t.who };
    // points for passing can bring the Futurists to their tiles at 30 and 40
    let late = st.p[actor as usize].faction == FUTURISTS && matches!(t.kind, T_CHRONO | T_ADVANCE | T_KEY);
    check(!st.p[actor as usize].passed || late, "active player")?;
    check((t.kind != T_LEECH || actor != t.who) && t.kind != T_PLACE, "active player")?;
    let offers = match q.get("state.power_queue") {
        Some(s) => s.as_str(),
        None if t.kind == T_MAIN => "",
        _ => return Err("missing state.power_queue".into()),
    };
    for record in list(offers) {
        let (seat, power) = pair(record)?;
        let seat = number(seat, max, "power seat")?;
        check(seat != actor && st.leech_len < 20, "power queue")?;
        st.leech[st.leech_len as usize] = (seat, number(power, 48, "power offer")?);
        st.leech_len += 1;
    }
    st.conv_min = opt(q, "conv_min", NCONV as u8 - 1, 0)?;
    let pending = q.get("pending").map(String::as_str).unwrap_or("");
    if t.kind == T_MAIN {
        check(st.leech_len == 0 && pending.is_empty(), "unexpected pending action")?;
        return Ok(());
    }
    if pending == "main" {
        check(st.p[who].palace_is(14), "river city")?;
        st.task(T_MAIN, who, 0, 0);
    } else {
        st.task(T_ENDTURN, actor as usize, 0, 0);
    }
    if t.kind == T_LEECH {
        return Ok(());
    }
    // what a Palace or University of the Aristocrats brings waits for its tile
    if opt(q, "stately", 1, 0)? == 1 {
        let p = &st.p[who];
        check(p.faction == ARISTOCRATS && st.count_kind(who, PALACE) + st.count_kind(who, UNIVERSITY) > 0, "stately building")?;
        st.stately_spades(who);
    }
    st.p[who].begin_action();
    if t.kind == T_PAYBOOK {
        if let Some(s) = pending.strip_prefix("innovation ") {
            let i = tile(s, "I", XINNOV)?;
            check(st.innovation_cost(who, i).is_some_and(|(_, cost, _)| cost >= t.a), "pending innovation")?;
            st.innov_at[i] = NONE;
            st.task(T_INNOV, who, i as u8, 0);
        } else if let Some(s) = pending.strip_prefix("book ") {
            let i = printed(s, "B", &BOOK_IDS)?;
            let p = &st.p[who];
            check(
                st.used_book & (1 << i) != 0
                    && BOOK_COST[i] >= t.a
                    // the Mechas are paid for it even without a Workshop
                    && (i != BA_GUILD || p.faction == MECHAS || (p.cnt[GUILD] < SUPPLY[GUILD] && p.cnt[WORKSHOP] > 0)),
                "pending book action",
            )?;
            st.task(T_BOOKEFF, who, i as u8, 0);
        } else {
            return Err("payment needs pending book or innovation".into());
        }
    } else {
        match pending {
            "pass" if st.round == 6 => st.task(T_PASS2, who, NONE, 0),
            s if s.starts_with("pass ") && st.round < 6 => {
                let b = bonus(&s[5..])?;
                check(st.bonus & (1 << b) != 0, "pass bonus")?;
                st.task(T_PASS2, who, b, 0);
            }
            "competency" => st.task(T_COMP, who, 0, 0),
            "palace" if st.p[who].palace == 0 && st.p[who].cnt[PALACE] == 1 => st.task(T_PALACE, who, 0, 0),
            "lizard workshop" if st.p[who].faction == LIZARDS => st.task(T_LIZBUILD, who, 0, 0),
            "" if t.kind == T_NEUTRAL && t.a == SCHOOL as u8 => st.task(T_COMP, who, 0, 0),
            "" | "main" => {}
            _ => return Err("invalid pending action".into()),
        }
    }
    Ok(())
}

/// The neutral markers start at 2 and advance once for each round 1–5
/// tile. With spent tiles face down, require at least one possible deal.
/// Only the set matters, so at most C(11, 5) sums need checking.
fn neutral_levels_possible(st: &State, levels: [u8; 4]) -> bool {
    let rounds = &st.round_tiles;
    if !rounds[..5].contains(&NONE) {
        return levels == st.ghost;
    }
    let mut visible = 0u16;
    for &tile in &rounds[..5] {
        if tile != NONE {
            visible |= 1 << tile;
        }
    }
    // Round 6 is always visible and cannot also be among the first five.
    // As in deal_round_tiles, the spade tile can only be in rounds 1–4.
    if rounds[5] as usize >= NROUND {
        return false;
    }
    let mut excluded = 1u16 << rounds[5];
    if !rounds[..4].contains(&NONE) && !rounds[..4].contains(&ROUND_SPADE_TILE) {
        excluded |= 1 << ROUND_SPADE_TILE;
    }
    (0..1u16 << NROUND).any(|set| {
        if set & visible != visible || set & excluded != 0 || set.count_ones() != 5 {
            return false;
        }
        let mut counts = [0; 4];
        let mut candidate = [2; 4];
        for (i, tile) in ROUND_TILES.iter().enumerate() {
            if set & (1 << i) != 0 {
                counts[tile.disc] += 1;
                candidate[tile.disc] += tile.per;
            }
        }
        candidate == levels && counts.iter().all(|&n| n <= 2)
    })
}

/// Rebuild one independent, validated game position. Setup IDs must have
/// already passed the same checks as a starting table (serve::bga::setup).
pub fn snapshot(setup: &Setup, q: &Query) -> Checked<State> {
    let mut st = State::from_setup(setup);
    let n = st.n();
    let phase = index(get(q, "state.phase")?, &["draft", "setup", "income", "action", "science", "over"])?;
    let pass_gain = q.contains_key("bga_pass_gain");
    if let Some(lowest) = q.get("bga_pass_lowest") {
        check(pass_gain && lowest == "1", "post-pass C12")?;
    }
    if pass_gain {
        check(
            get(q, "bga_pass_gain")? == "1" && phase == PH_ACTION && get(q, "ask")? == "levels"
                && q.get("history").is_none_or(String::is_empty),
            "post-pass decision",
        )?;
    }
    if q.contains_key("after_transform") {
        check(
            phase == PH_ACTION && get(q, "ask")? == "spades" && q.get("history").is_none_or(String::is_empty),
            "post-transform decision",
        )?;
    }
    let who = if phase == PH_OVER {
        check(get(q, "who")? == "-1" && get(q, "ask")? == "over", "finished table")?;
        0
    } else {
        number(get(q, "who")?, n as u8 - 1, "who")?
    };
    let picks = (0..n).map(|k| choices(q, k)).collect::<Checked<Vec<_>>>()?;
    if phase == PH_DRAFT {
        if let Some(raw) = q.get("state.round") {
            check(raw == "0", "draft round")?;
        }
        return draft(st, q, &picks, who);
    }
    st.phase = phase;
    st.round = number(get(q, "state.round")?, 6, "round")?;
    check(
        match phase {
            PH_SETUP => st.round == 0,
            PH_SCIENCE => (1..=5).contains(&st.round),
            PH_OVER => st.round == 6,
            _ => st.round > 0,
        },
        "phase / round",
    )?;
    if n == 2 {
        let supplied = q.get("ghost").or_else(|| q.get("state.neutral_levels"));
        if let Some(raw) = supplied {
            let levels = array(raw, u8::MAX, "neutral_levels")?;
            check(neutral_levels_possible(&st, levels), "neutral_levels")?;
            st.ghost = levels;
        } else {
            check(!st.round_tiles.contains(&NONE), "missing neutral science levels")?;
        }
    }
    public_board(&mut st, q, picks, pass_gain)?;
    st.sp = 0;
    if !st.over() {
        let t = decision(&st, q, who)?;
        match phase {
            PH_SETUP => setup_flow(&mut st, t, q)?,
            PH_INCOME => income_flow(&mut st, t, q)?,
            PH_SCIENCE => science_flow(&mut st, t)?,
            PH_ACTION if pass_gain => pass_gain_flow(&mut st, t, q)?,
            _ => action_flow(&mut st, t, q)?,
        }
        st.push(t);
        let mut legal = Vec::new();
        st.legal(&mut legal);
        check(!legal.is_empty(), "decision has no legal moves")?;
        if let Some(hex) = q.get("after_transform") {
            // allowed is applied by serve::bga::permitted before MCTS. Verify
            // both branches exist here, so a bad target cannot force "skip".
            let x = cell(hex, st.m().land & !st.occupied())?;
            check(
                name(x) == *hex
                    && st.terrain_at(x) == st.p[who as usize].home
                    && get(q, "allowed")? == format!("build {hex},skip")
                    && legal.contains(&((H_TB * N + x) as u16))
                    && legal.contains(&(A_SKIP as u16)),
                "post-transform Workshop",
            )?;
        }
    }
    if let Some(raw) = q.get("state.innovations_left") {
        let available = mask(raw, |v| tile(v, "I", XINNOV))?;
        let actual = st.innov_at.iter().enumerate().filter(|(_, v)| **v != NONE).fold(0u32, |m, (i, _)| m | 1 << i);
        check(available == actual, "innovations_left")?;
    }
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{bonus_id, state_json};

    // Test only. trace::state_json emits ASCII ids with no quote escapes.
    fn items(s: &str) -> Vec<&str> {
        let mut depth = 0;
        let mut start = 1;
        let mut out = Vec::new();
        for (i, c) in s.char_indices() {
            match c {
                '[' | '{' => depth += 1,
                ']' | '}' => depth -= 1,
                ',' if depth == 1 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        if start < s.len() - 1 {
            out.push(&s[start..s.len() - 1]);
        }
        out
    }
    fn flatten(q: &mut Query, path: &str, s: &str) {
        for part in items(s) {
            let (name, val) = part.split_once(':').unwrap();
            let name = name.trim().trim_matches('"');
            if name == "players" {
                for (k, p) in items(val).into_iter().enumerate() {
                    flatten(q, &format!("{path}.players.{k}"), p.trim());
                }
                continue;
            }
            let flat = if val.starts_with(['[', '{']) {
                items(val)
                    .iter()
                    .map(|x| {
                        let x = x.trim();
                        if x.starts_with('[') {
                            items(x).iter().map(|s| s.trim()).collect::<Vec<_>>().join(":")
                        } else {
                            x.replace('"', "")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            } else {
                val.trim_matches('"').to_owned()
            };
            q.insert(format!("{path}.{name}"), flat);
        }
    }

    fn query(st: &State) -> Query {
        let t = st.top();
        let mut q = Query::new();
        flatten(&mut q, "state", &state_json(st));
        q.insert("ask".into(), if st.over() { "over" } else { ask(t) }.into());
        q.insert("who".into(), if st.over() { "-1".to_owned() } else { t.who.to_string() });
        for (k, v) in [("amount", t.a), ("b", t.b), ("c", t.c), ("d", t.d), ("conv_min", st.conv_min)] {
            q.insert(k.into(), v.to_string());
        }
        if let Some(below) = st.tasks().iter().rev().nth(1) {
            match below.kind {
                T_ENDTURN => {
                    q.insert("turn".into(), below.who.to_string());
                }
                T_BOOKEFF => {
                    q.insert("pending".into(), format!("book B{}", BOOK_IDS[below.a as usize]));
                }
                T_INNOV => {
                    q.insert("pending".into(), format!("innovation I{}", below.a + 1));
                }
                T_PASS2 => {
                    q.insert(
                        "pending".into(),
                        if below.a == NONE { "pass".to_owned() } else { format!("pass {}", bonus_id(below.a as usize)) },
                    );
                }
                // may be placed before the spade of the same bonus
                T_LIZBUILD if below.a == 0 => {
                    q.insert("pending".into(), "lizard workshop".into());
                }
                // C14 may be taken before the city tile
                T_COMP if t.kind == T_CITY => {
                    q.insert("pending".into(), "competency".into());
                }
                _ => {}
            }
        }
        let n = st.tasks().len();
        let spades = |t: &&Task| t.kind == T_SPADES && t.b == SP_BUILD && st.p[t.who as usize].faction == ARISTOCRATS;
        if st.phase == PH_ACTION && st.tasks()[..n.max(1) - 1].iter().any(|t| spades(&t)) {
            q.insert("stately".into(), "1".into());
        }
        q
    }

    #[test]
    fn public_roundtrips() {
        let mut rng = Rng::new(678);
        let mut tasks = std::collections::BTreeSet::new();
        let (mut positions, mut inside) = (0, 0);
        for players in 2..=5 {
            for draft in 0..NDRAFT as u8 {
                for i in 0..12 {
                    // without the expansion, with some of its pieces, with all that fit
                    let exp = (i / 4) as u8;
                    let cfg = Config { players, draft, map: (players == 2 || (players == 3 && i % 2 == 0)) as u8, exp };
                    let setup = Setup::random(cfg, &mut rng);
                    let mut st = State::from_setup(&setup);
                    loop {
                        let q = query(&st);
                        let restored = snapshot(&setup, &q).unwrap_or_else(|err| panic!("{err}: {q:?}"));
                        assert_eq!(state_json(&restored), state_json(&st));
                        assert_eq!(st.top().kind, restored.top().kind);
                        assert_eq!(st.to_move(), restored.to_move());
                        let stately = |t: &&Task| t.kind == T_SPADES && t.b == SP_BUILD && st.p[t.who as usize].faction == ARISTOCRATS;
                        let waits = |st: &State| st.tasks().iter().filter(stately).count();
                        assert_eq!(waits(&restored), waits(&st), "{q:?}");
                        if st.over() {
                            break;
                        }
                        positions += 1;
                        tasks.insert(ask(st.top()));
                        let mut legal = Vec::new();
                        let mut legal2 = Vec::new();
                        st.legal(&mut legal);
                        restored.legal(&mut legal2);
                        let p = &st.p[st.to_move()];
                        let more = p.old[0] != NONE
                            && (p.power_cap() > p.old[0] as i16 || p.scholars > p.old[1] || p.tools > p.old[2] as i16);
                        if more && legal != legal2 {
                            // what the action itself has brought is not on the table to see
                            assert!(legal.iter().all(|a| legal2.contains(a)), "{q:?}");
                            inside += 1;
                        } else {
                            assert_eq!(legal, legal2, "{q:?}");
                        }
                        let options: Vec<_> = legal
                            .iter()
                            .filter(|&&a| !is_pass(a as usize) || rng.unit() < 0.12)
                            .copied()
                            .collect();
                        let pool = if options.is_empty() { &legal } else { &options };
                        let a = pool[rng.below(pool.len())];
                        // Compare the exact inputs to the policy and value
                        // heads and the actual next state at every turn start.
                        if matches!(st.top().kind, T_MAIN | T_DRAFT | T_PLACE | T_LEECH) {
                            let mut observed = restored;
                            let mut x = vec![0; crate::encode::NIN];
                            let mut y = vec![0; crate::encode::NIN];
                            crate::encode::encode(&st, &mut x);
                            crate::encode::encode(&observed, &mut y);
                            assert!(x == y, "network inputs differ at {:?}", st.top());
                            st.apply(a as usize);
                            observed.apply(a as usize);
                            assert_eq!(state_json(&observed), state_json(&st));
                            assert_eq!(observed.top(), st.top());
                        } else {
                            st.apply(a as usize);
                        }
                    }
                }
            }
        }
        eprintln!("{positions} checks, {} tasks: {tasks:?}, {inside} inside an action", tasks.len());
        // most kinds of questions came up, those of the expansion among them
        assert!(tasks.len() >= 22, "{tasks:?}");
        for kind in ["projection", "libella tile", "future income"] {
            assert!(tasks.iter().any(|t| t.contains(kind)), "{kind}: {tasks:?}");
        }
        assert!(inside < positions / 500);
    }

    fn workshop_start(faction: u8) -> (Setup, State) {
        let mut setup = Setup::random(Config { players: 3, draft: DRAFT_STANDARD, map: 0, exp: 0 }, &mut Rng::new(110));
        setup.colors = vec![FOREST, DESERT, PLAINS, SWAMP, WASTELAND, LAKE, MOUNTAIN];
        setup.factions = vec![faction, ILLUSIONISTS, GOBLINS, MONKS, INVENTORS, OMAR, LIZARDS];
        let mut st = State::from_setup(&setup);
        for k in (0..3).rev() {
            st.apply(A_COLOR + setup.colors[k] as usize);
        }
        let mut legal = Vec::new();
        while st.phase == PH_SETUP {
            st.legal(&mut legal);
            let a = if st.to_move() == 0 {
                parse(if st.p[0].start_ws == 0 { "B3" } else { "B5" }).unwrap()
            } else {
                legal[0] as usize
            };
            assert!(legal.contains(&(a as u16)));
            st.apply(a);
        }
        while st.phase == PH_INCOME {
            st.legal(&mut legal);
            st.apply(legal[0] as usize);
        }
        assert_eq!((st.phase, st.to_move()), (PH_ACTION, 0));
        (setup, st)
    }

    #[test]
    fn post_transform_after_tunnel_only_charges_for_the_workshop() {
        let (setup, mut st) = workshop_start(MOLES);
        let normal = st.targets(0, MODE_NORMAL);
        let jumps = st.targets(0, MODE_TUNNEL);
        let x = Bits(jumps & !normal & !st.terr[FOREST as usize]).next().unwrap();
        let far = Bits(st.m().land & !st.occupied() & !(normal | jumps)).next().unwrap();
        st.set_terrain(x, FOREST);
        st.set_terrain(far, FOREST);
        let mut q = query(&st);
        q.remove("c");
        q.remove("d");
        for (k, v) in [("ask", "spades"), ("amount", "0"), ("b", "7")] {
            q.insert(k.into(), v.into());
        }
        for target in [far, x] {
            let hex = name(target);
            q.insert("after_transform".into(), hex.clone());
            q.insert("allowed".into(), format!("build {hex},skip"));
            if target == far {
                assert!(snapshot(&setup, &q).is_err(), "still outside tunneling range");
            }
        }
        let mut built = snapshot(&setup, &q).unwrap();
        let mut skipped = built.clone();
        let mut control = built.clone();
        control.finish_workshop(0, x);
        built.apply(H_TB * N + x);
        assert_eq!(built.kind_at(x), Some(WORKSHOP));
        assert_eq!(built.p[0].tools, st.p[0].tools - 1);
        assert_eq!(built.p[0].coins, st.p[0].coins - 2);
        assert_eq!(built.p[0].vp, control.p[0].vp, "no second tunnel bonus");
        skipped.apply(A_SKIP);
        assert_eq!(skipped.kind_at(x), None);
        assert_eq!(skipped.terrain_at(x), FOREST);
        assert_eq!(skipped.p[0].tools, st.p[0].tools);
        assert_eq!(skipped.p[0].coins, st.p[0].coins);
        assert_eq!(skipped.p[0].vp, st.p[0].vp);
    }

    #[test]
    fn post_transform_workshop_is_optional_and_charged_only_for_building() {
        let (setup, mut st) = workshop_start(BLESSED);
        let x = parse("B4").unwrap();
        st.set_terrain(x, FOREST);
        let mut q = query(&st);
        q.remove("c");
        q.remove("d");
        for (k, v) in
            [("ask", "spades"), ("amount", "0"), ("b", "7"), ("after_transform", "B4"), ("allowed", "build B4,skip")]
        {
            q.insert(k.into(), v.into());
        }
        let mut built = snapshot(&setup, &q).unwrap();
        let mut skipped = built.clone();
        built.apply(H_TB * N + x);
        assert_eq!(built.kind_at(x), Some(WORKSHOP));
        assert_eq!(built.p[0].tools, st.p[0].tools - 1);
        assert_eq!(built.p[0].coins, st.p[0].coins - 2);
        skipped.apply(A_SKIP);
        assert_eq!(skipped.kind_at(x), None);
        assert_eq!(skipped.terrain_at(x), FOREST);
        assert_eq!(skipped.p[0].tools, st.p[0].tools);
        assert_eq!(skipped.p[0].coins, st.p[0].coins);

        for (key, value) in [
            ("allowed", "skip"),
            ("allowed", "build B4,skip,build A0"),
            ("allowed", "build B5,skip"),
            ("ask", "main"),
            ("amount", "1"),
            ("b", "1"),
            ("c", "B4"),
            ("d", "0"),
            ("history", "skip"),
            ("state.phase", "income"),
            ("state.terrain", "B4:lake"),
        ] {
            let mut bad = q.clone();
            bad.insert(key.into(), value.into());
            assert!(snapshot(&setup, &bad).is_err(), "{key}={value}");
        }
        for h in ["B3", "A0", "B04", "D17"] {
            let mut bad = q.clone();
            bad.insert("after_transform".into(), h.into());
            bad.insert("allowed".into(), format!("build {h},skip"));
            assert!(snapshot(&setup, &bad).is_err(), "{h}");
        }
        let mut bad = q.clone();
        bad.remove("after_transform");
        assert!(snapshot(&setup, &bad).is_err());
        for field in ["tools", "scholars", "coins", "bowls"] {
            q.insert(format!("state.players.0.{field}"), if field == "bowls" { "0,0,0" } else { "0" }.into());
        }
        assert!(snapshot(&setup, &q).is_err(), "cannot afford to build");
    }

    fn school_pass_position() -> (Setup, State) {
        let mut setup = Setup::random(Config { players: 3, draft: DRAFT_STANDARD, map: 0, exp: 0 }, &mut Rng::new(207));
        setup.colors = vec![FOREST, PLAINS, SWAMP, WASTELAND, LAKE, DESERT, MOUNTAIN];
        setup.factions = vec![BLESSED, GOBLINS, LIZARDS, ILLUSIONISTS, MONKS, INVENTORS, OMAR];
        setup.bonus = vec![RB_SCHOOL, 0, 1, 2, 3, 4, 5, 6, 8, 9];
        let mut initial = State::from_setup(&setup);
        for k in (0..3).rev() {
            initial.apply(A_COLOR + setup.colors[k] as usize);
        }
        let mut legal = Vec::new();
        while initial.phase != PH_ACTION {
            initial.legal(&mut legal);
            initial.apply(legal[0] as usize);
        }
        for x in Bits(initial.p[0].occ) {
            initial.swap_building(0, x, WORKSHOP, SCHOOL);
        }
        let x = Bits(initial.terr[FOREST as usize] & !initial.occupied()).next().unwrap();
        initial.put(0, x, SCHOOL, false);
        assert_eq!(initial.count_kind(0, SCHOOL), 3);
        (setup, initial)
    }

    #[test]
    fn bga_school_levels_after_an_already_credited_pass() {
        let (setup, initial) = school_pass_position();
        for (round, last) in [(1, false), (1, true), (6, true)] {
            let mut observed = initial.clone();
            observed.round = round;
            let take = if round == 6 { NONE } else { 6 };
            if last {
                observed.finish_pass(1, if round == 6 { NONE } else { 8 });
                observed.finish_pass(2, if round == 6 { NONE } else { 9 });
            }
            // Ordinary engine sequence, with the bonus swapped after all levels.
            let mut expected = observed.clone();
            expected.apply(if round == 6 { A_LAST } else { PASSES.act(take as usize) });
            // BGA observation, with the swap and pass order already recorded.
            observed.finish_pass(0, take);
            observed.sp = 0;
            observed.task(T_ENDTURN, 0, 0, 0);
            observed.task(T_ADVANCE, 0, 3, 0);
            let mut q = query(&observed);
            assert!(snapshot(&setup, &q).is_err(), "ordinary snapshot of an inactive seat");
            q.insert("bga_pass_gain".into(), "1".into());
            let mut restored = snapshot(&setup, &q).unwrap();
            for remaining in (1..=3).rev() {
                assert_eq!(restored.top().kind, T_ADVANCE);
                assert_eq!(restored.top().a, remaining);
                assert_eq!(restored.tasks()[0].kind, T_ENDTURN);
                assert_eq!(state_json(&restored), state_json(&observed));
                let mut mid = query(&restored);
                mid.insert("bga_pass_gain".into(), "1".into());
                restored = snapshot(&setup, &mid).unwrap();
                for state in [&mut observed, &mut restored, &mut expected] {
                    state.apply(A_DISC);
                }
            }
            assert_eq!(state_json(&restored), state_json(&expected));
            assert_eq!(restored.top(), expected.top());
            for (key, value) in [
                ("ask", "main"), ("ask", "levels in one"), ("state.phase", "income"),
                ("bga_pass_gain", "0"), ("bga_pass_lowest", "1"), ("amount", "0"), ("amount", "4"),
                ("b", "1"), ("pending", "pass"), ("history", "level law"),
                ("state.power_queue", "1:1"), ("turn", "1"), ("conv_min", "1"),
                ("state.passed", if last { "0,1,2" } else { "" }),
                ("state.round", if round == 6 { "1" } else { "6" }),
            ] {
                let mut bad = q.clone();
                bad.insert(key.into(), value.into());
                assert!(snapshot(&setup, &bad).is_err(), "{key}={value}");
            }
        }
    }

    #[test]
    fn bga_scores_pending_c12_once_after_the_last_school_level() {
        let (mut setup, mut initial) = school_pass_position();
        let level_tile = ROUND_TILES.iter().position(|t| t.event == EV_LEVEL).unwrap() as u8;
        setup.round_tiles[0] = level_tile;
        initial.round_tiles[0] = level_tile;
        initial.p[0].sci = [3, 5, 3, 8];
        initial.p[0].cities[0] = 1;
        initial.city_left[0] -= 1;
        initial.p[0].comps |= 1 << CP_LOWEST;
        initial.comp_left[CP_LOWEST] -= 1;
        initial.p[0].vp = 46;
        let mut bad = query(&initial);
        bad.insert("bga_pass_lowest".into(), "1".into());
        assert!(snapshot(&setup, &bad).is_err(), "C12 flag outside a post-pass decision");

        let mut ordinary = initial.clone();
        ordinary.apply(A_PASS + 6);
        initial.finish_pass(0, 6);
        initial.p[0].vp = 46; // BGA has not paid C12 yet.
        initial.sp = 0;
        initial.task(T_ENDTURN, 0, 0, 0);
        initial.task(T_ADVANCE, 0, 3, 0);
        let mut q = query(&initial);
        q.insert("bga_pass_gain".into(), "1".into());
        let mut no_award = snapshot(&setup, &q).unwrap();
        q.insert("bga_pass_lowest".into(), "2".into());
        assert!(snapshot(&setup, &q).is_err());
        q.insert("bga_pass_lowest".into(), "1".into());
        let mut restored = snapshot(&setup, &q).unwrap();
        for (step, d) in [BANKING, ENGINEERING, MEDICINE].into_iter().enumerate() {
            assert_eq!(restored.p[0].vp, 46 + step as i16);
            for state in [&mut restored, &mut no_award, &mut ordinary] {
                state.apply(A_DISC + d);
            }
        }
        assert_eq!(restored.p[0].sci, [4, 5, 4, 9]);
        assert_eq!(no_award.p[0].vp, 49);
        assert_eq!(restored.p[0].vp, 53);
        assert_eq!(state_json(&restored), state_json(&ordinary));
        assert_eq!(restored.top(), ordinary.top());
    }

    #[test]
    fn income_levels_only_queue_books_still_due() {
        let mut st = State::new(Config { players: 2, draft: DRAFT_STANDARD, map: 1, exp: 0 }, &mut Rng::new(11));
        st.phase = PH_INCOME;
        st.round = 1;
        st.sp = 0;
        st.p[0].comps = (1 << CP_TOOL_LEVEL) | (1 << CP_BOOK_POWER);
        st.p[0].bonus = RB_SPADE; // Two books for seat 0, one for seat 1.
        st.p[1].bonus = RB_BRIDGE;
        let t = Task { kind: T_ADVANCE, who: 0, a: 1, ..Task::default() };
        let mut q = Query::new();
        for (raw, expected) in [(None, (0, 2)), (Some("1"), (0, 1)), (Some("0"), (1, 1))] {
            let mut position = st.clone();
            if let Some(value) = raw {
                q.insert("income_books".into(), value.into());
            }
            income_flow(&mut position, t, &q).unwrap();
            position.push(t);
            position.apply(A_DISC);
            let next = position.top();
            assert_eq!(next.kind, T_GAINBOOK);
            assert_eq!((next.who, next.a), expected);
        }
        for bad in ["-1", "3", "1.5"] {
            q.insert("income_books".into(), bad.into());
            assert!(income_flow(&mut st.clone(), t, &q).is_err());
        }
    }

    #[test]
    fn delayed_bga_start_and_early_monks() {
        let mut setup = Setup::random(Config { players: 4, draft: DRAFT_STANDARD, map: 0, exp: 0 }, &mut Rng::new(100));
        setup.colors = vec![FOREST, DESERT, SWAMP, WASTELAND, LAKE, PLAINS, MOUNTAIN];
        setup.factions = vec![MONKS, INVENTORS, OMAR, LIZARDS, GOBLINS, MOLES, PSYCHICS];
        let mut st = State::from_setup(&setup);
        for k in (0..4).rev() {
            st.apply(A_COLOR + setup.colors[k] as usize);
        }
        let mut q = query(&st);
        for i in 0..4 {
            for (field, v) in [("coins", "0"), ("tools", "0"), ("scholars", "0"), ("levels", "0,0,0,0")] {
                q.insert(format!("state.players.{i}.{field}"), v.into());
            }
        }
        q.insert("bga_start".into(), "1".into());
        q.insert("ask".into(), "place".into());
        q.insert("who".into(), "0".into());
        q.insert("amount".into(), "1".into());
        let mut observed = snapshot(&setup, &q).unwrap();
        // First BGA placement is the Monks' University, whereas in normal
        // simulated play this comes after all Workshops and Omar's Tower.
        assert_eq!(observed.p[0].sci, [1, 2, 1, 1]);
        assert_eq!(observed.p[0].coins, 15);
        assert_eq!(observed.p[2].scholars, 1);
        assert_eq!(observed.p[3].tools, 4);
        let mut legal = Vec::new();
        observed.legal(&mut legal);
        observed.apply(legal[0] as usize);
        assert_eq!(observed.top().kind, T_COMP);
        observed.apply(A_COMP + CP_ONCE);
        assert_eq!(observed.top().kind, T_PLACE);
        assert_eq!(observed.p[0].vp, 25);
        assert_eq!(observed.p[0].coins, 17);
        let mut q = query(&observed);
        q.insert("bga_start".into(), "1".into());
        // Reload during placement, with some benefits still not shown.
        q.insert("state.players.0.tools".into(), "0".into());
        q.insert("state.players.0.levels".into(), "0,0,0,0".into());
        let mut restored = snapshot(&setup, &q).unwrap();
        assert_eq!(state_json(&restored), state_json(&observed));
        let mut comp = 0;
        let mut count = 0;
        while restored.phase == PH_SETUP {
            count += 1;
            assert!(count <= 22);
            restored.legal(&mut legal);
            match restored.top().kind {
                T_COMP => {
                    assert_eq!(restored.to_move(), 1);
                    comp += 1;
                    restored.apply(A_COMP + CP_SPADES);
                }
                T_SPADES => {
                    assert_eq!(restored.top().a, 3);
                    restored.apply(A_SKIP);
                }
                _ => restored.apply(legal[0] as usize),
            }
        }
        assert_eq!(comp, 1);
        assert_eq!(restored.p[0].cnt[UNIVERSITY], 1);
        assert_eq!(restored.p[2].cnt[WORKSHOP], 2);
        assert!(restored.p[2].start_tower);
        assert_eq!(restored.p[3].sci.iter().sum::<u8>(), 2);
        assert_eq!(restored.p[3].books_total(), 1);
        assert_eq!(restored.round, 1);
    }

    #[test]
    fn neutral_levels_with_spent_tiles() {
        // Reproduce the 2p last-round fields from bga/tests/small.js.
        let mut rng = Rng::new(510);
        let mut setup = Setup::random(Config { players: 2, draft: DRAFT_REVERSE, map: 1, exp: 0 }, &mut rng);
        setup.round_tiles = [1, 0, 10, 3, 5, 6]; // RS2, RS1, RS11, RS4, RS6, RS7
        let mut st = State::from_setup(&setup);
        let mut legal = Vec::new();
        while st.phase != PH_ACTION || st.round < 6 {
            st.legal(&mut legal);
            st.apply(legal[rng.below(legal.len())] as usize);
        }
        assert_eq!(st.ghost, [5, 5, 5, 8]);
        let mut q = query(&st);
        setup.round_tiles[..5].fill(NONE);
        for key in ["state.neutral_levels", "ghost"] {
            q.insert(key.into(), "5,5,5,8".into());
            assert_eq!(snapshot(&setup, &q).unwrap().ghost, st.ghost);
            for bad in ["12,5,5,8", "5,5,5,22", "2,2,2,2", "7,5,5,5"] {
                q.insert(key.into(), bad.into());
                assert_eq!(snapshot(&setup, &q).err().as_deref(), Some("inconsistent snapshot: neutral_levels"));
            }
            q.remove(key);
        }
        // The visible final tile cannot be reused for a missing round.
        setup.round_tiles = [NONE, 1, 4, 2, 0, 9];
        let partial = State::from_setup(&setup);
        assert!(neutral_levels_possible(&partial, [6, 8, 2, 4]));
        assert!(neutral_levels_possible(&partial, [6, 8, 2, 5]));
        assert!(!neutral_levels_possible(&partial, [6, 8, 6, 2]));
        assert!(!neutral_levels_possible(&partial, [6, 8, 2, 3]));
    }

    #[test]
    fn midgame_with_hidden_earlier_tiles() {
        let mut rng = Rng::new(510);
        for draft in [DRAFT_STANDARD, DRAFT_REVERSE] {
            let mut setup = Setup::random(Config { players: 2, draft, map: 1, exp: 0 }, &mut rng);
            let mut st = State::from_setup(&setup);
            let mut legal = Vec::new();
            while st.phase != PH_ACTION || st.round < 4 {
                st.legal(&mut legal);
                st.apply(legal[rng.below(legal.len())] as usize);
            }
            let mut q = query(&st);
            // Mid-game BGA shows the selected sets and remaining bonus pool.
            setup.round_tiles[..3].fill(NONE);
            setup.colors = st.p[..2].iter().map(|p| p.home).collect();
            setup.factions = st.p[..2].iter().map(|p| p.faction).collect();
            setup.bonus = st.p[..2].iter().map(|p| p.bonus).collect();
            setup.bonus.extend((0..10).filter(|&i| st.bonus & (1 << i) != 0));
            q.remove("state.neutral_levels");
            assert!(snapshot(&setup, &q).is_err());
            q.insert("ghost".into(), st.ghost.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
            q.insert(
                "state.terrain".into(),
                Bits(st.m().land & !st.occupied())
                    .filter(|&x| st.terrain_at(x) != st.m().terrain[x])
                    .map(|x| format!("{}:{}", name(x), TERRAIN_IDS[st.terrain_at(x) as usize]))
                    .collect::<Vec<_>>()
                    .join(","),
            );
            q.insert("state.players.0.passed".into(), "0".into());
            let restored = snapshot(&setup, &q).unwrap();
            assert_eq!(state_json(&restored), state_json(&st));
            st.legal(&mut legal);
            let mut actual = Vec::new();
            restored.legal(&mut actual);
            assert_eq!(actual, legal);
            let mut x = vec![0; crate::encode::NIN];
            crate::encode::encode(&restored, &mut x);
        }
    }

    #[test]
    fn rejects_missing_malformed_or_contradictory_fields() {
        let mut rng = Rng::new(2);
        let setup = Setup::random(Config { players: 3, draft: DRAFT_STANDARD, map: 0, exp: 0 }, &mut rng);
        let mut st = State::from_setup(&setup);
        let mut legal = Vec::new();
        while st.phase != PH_ACTION {
            st.legal(&mut legal);
            st.apply(legal[0] as usize);
        }
        let mut q = query(&st);
        q.remove("state.in_city");
        assert!(snapshot(&setup, &q).is_err());
        let seed = Bits(st.p[0].occ).next().unwrap();
        q.insert("city_seeds".into(), name(seed));
        assert_eq!(snapshot(&setup, &q).unwrap().city, st.group(0, bit(seed)));
        for (field, bad) in [
            ("who", "3"),
            ("ask", "draft"),
            ("state.order", "1,0,0"),
            ("state.players.0.scholars", "8"),
            ("state.players.1.bowls", "3,6"),
            ("state.players.1.buildings", "ก2:school"),
            ("state.players.0.bridges", "A0-I12"),
            ("state.players.1.levels", "0,0,0,13"),
            ("state.passed", "1,0,2"),
            ("state.round", "0"),
            ("state.terrain", "A1:lake"),
            ("state.used_power", "P7"),
        ] {
            let mut bad_q = q.clone();
            bad_q.insert(field.into(), bad.into());
            assert!(snapshot(&setup, &bad_q).is_err(), "{field}");
        }
    }
}
