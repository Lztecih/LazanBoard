//! A small local web server to play against the AI and to analyse positions.
//!
//! Everything is a GET request with a query string and a JSON answer; the page
//! itself is `ui/index.html`. Only this computer can reach it.

use crate::{after, amend, goal};
use crate::data::*;
use crate::heur::{Heuristic, Weights as HeurWeights};
use crate::hex::name;
use crate::late;
use crate::mcts::*;
use crate::net::Gpu;
use crate::onward::{self, How, Tried};
use crate::plan::Step;
use crate::play::Gate;
use crate::rng::Rng;
use crate::state::*;
use crate::think::{evaluate, search_for, MOST};
use crate::trace::*;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

pub(crate) mod bga;

// Boardroom embedded assets
const BOARDROOM_MODEL: &str = include_str!("../../../ai/models/aoi2.txt");
fn boardroom_asset(path: &str) -> Option<(&'static str, &'static [u8])> {
    match path {
        "/platform/games.js" | "/games.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../../../../platform/games.js"))),
        "/platform/index.html" | "/" | "/index.html" | "/platform/" => Some(("text/html; charset=utf-8", include_bytes!("../../../../../platform/index.html"))),
        "/platform/language.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../../../../platform/language.js"))),
        "/games/aoi/game/ui/app.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../ui/app.js"))),
        "/games/aoi/game/ui/board.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../ui/board.js"))),
        "/games/aoi/game/ui/browser.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../ui/browser.js"))),
        "/games/aoi/game/ui/effects.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../ui/effects.js"))),
        "/games/aoi/game/ui/game.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../ui/game.js"))),
        "/games/aoi/game/ui/index.html" | "/games/aoi/game/ui/" => Some(("text/html; charset=utf-8", include_bytes!("../../ui/index.html"))),
        "/games/aoi/game/ui/mats.css" => Some(("text/css; charset=utf-8", include_bytes!("../../ui/mats.css"))),
        "/games/aoi/game/ui/mats.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../ui/mats.js"))),
        "/games/aoi/game/ui/portraits.webp" => Some(("image/webp", include_bytes!("../../ui/portraits.webp"))),
        "/games/aoi/game/ui/table.css" => Some(("text/css; charset=utf-8", include_bytes!("../../ui/table.css"))),
        "/games/aoi/game/ui/towers.css" => Some(("text/css; charset=utf-8", include_bytes!("../../ui/towers.css"))),
        "/games/aoi/game/ui/towers.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../ui/towers.js"))),
        "/games/aoi/game/ui/valley.webp" => Some(("image/webp", include_bytes!("../../ui/valley.webp"))),
        "/games/aoi/game/ui/worker.js" => Some(("text/javascript; charset=utf-8", include_bytes!("../../ui/worker.js"))),
        _ => None,
    }
}

type Query = HashMap<String, String>;

/// Read by the person who asks for a game with the expansion.
const UNTAUGHT: &str = "AI ตัวที่เปิดอยู่ยังไม่เคยเรียนภาคเสริม Future & Past จึงเริ่มเกมที่มีภาคเสริมไม่ได้ เล่นได้เฉพาะเกมหลัก";

/// A decision in words. Without the question some answers mean nothing.
#[derive(Clone)]
struct Said {
    id: u16,
    name: String,
    ask: &'static str,
    /// What the question is about, see `Task`.
    amount: u8,
}

impl Said {
    fn new(st: &State, act: usize) -> Said {
        Said { id: act as u16, name: describe(st, act), ask: ask(st.top()), amount: st.top().a }
    }
}

/// The best way found for one player through the rest of the last round.
#[derive(Clone)]
struct Course {
    steps: Vec<Step>,
    /// The steps in words.
    names: Vec<Said>,
    /// How many of them are done.
    at: usize,
    /// The player has done something else since: the rest is only a start for
    /// the next plan.
    left: bool,
    /// Final points if the others act as expected.
    points: f32,
    /// What the best first moves come to.
    ways: Vec<late::Way>,
}

/// Something worth saving up for, see `goal.rs`.
#[derive(Clone)]
struct Aim {
    who: usize,
    wish: after::Wish,
    way: goal::Way,
}

/// How long to think about a decision.
#[derive(Clone, Copy)]
pub enum Effort {
    /// Simulations.
    Sims(usize),
    /// Seconds; less where the answer is clear or known from the last search.
    Time(f32),
}

pub struct Server {
    pub cpu: Option<crate::net::Weights>,
    gpu: Option<Gpu>,
    pub effort: Effort,
    pub top: usize,
    /// Simulations per second in the last search with a time limit.
    rate: f32,
    /// How many times as long a search may take if the choice is close.
    patience: f32,
    /// Training that runs at the same time leaves the GPU to a search.
    pub gate: Option<Gate>,
    pub c_scale: f32,
    /// Courses through the last round to try at once (0: do without a plan).
    pub plan: usize,
    /// Of every seat.
    courses: [Option<Course>; MAXP],
    /// What the player to move had better save up for.
    aim: Option<Aim>,
    /// The best actions of the last search, played on, best first.
    tried: Vec<Tried>,
    /// What the player to move may choose from, if not everything legal: on
    /// another site's page they may be in the middle of an action.
    allowed: Vec<u16>,
    /// Tells whether somebody is waiting for the current search to end.
    pub hurry: Option<fn() -> bool>,
    /// What the network is called, if that is known.
    pub version: String,
    rng: Rng,
    setup: Setup,
    /// Positions so far, for undo; the last one is the current one.
    past: Vec<State>,
    /// Who did what, and whether it took a Lock Breaker.
    moves: Vec<(u8, Said, bool)>,
    tree: Option<Search>,
}

/// Share of the time to think that goes to the plan for the last round.
const PLANNING: f32 = 0.6;
/// Before that round, the most that may go to the question whether to save up
/// for the Palace.
const AIMING: f32 = 0.35;
/// Before that round, the share that goes to playing the best actions on, and
/// how many times as long that may take while they are close.
const ONWARD: f32 = 0.35;
const ROUNDS_ON: std::ops::RangeInclusive<u8> = 3..=5;
const LONGER: f32 = 3.0;
/// The same for the draft and the first buildings: there a longer search
/// brings nothing any more, and nothing in the game is worth as much.
const OPENING: f32 = 0.6;
const OPENING_LONGER: f32 = 2.0;
/// So many actions are played on, if they are no more than so many points
/// behind the best: of those further behind none turned out to be better.
const TRIED: usize = 4;
const OPENING_TRIED: usize = 6;
const BEHIND: f32 = 4.0;

/// Run a few simulations of the search that `tree` has begun, `each` at once
/// through the same candidate. False: the budget is spent.
fn step(gpu: &Gpu, tree: &mut Search, each: usize, rng: &mut Rng) -> bool {
    limited_step(gpu, tree, each, rng, gpu.batch)
}

/// Leave only the `allowed` actions at the root of a new tree (none: all).
fn permit(allowed: &[u16], t: &mut Search) {
    if !allowed.is_empty() {
        t.nodes[0].limit(allowed);
    }
}

fn limited_step(gpu: &Gpu, tree: &mut Search, each: usize, rng: &mut Rng, limit: usize) -> bool {
    let leaves = tree.wave(gpu.batch.min(limit), each, rng);
    if !leaves.is_empty() {
        gpu.fill(0, leaves.len(), &|i, x| tree.write_input(leaves[i], x));
        gpu.submit(0, leaves.len());
        gpu.wait(0);
        tree.land((0..leaves.len()).map(|i| gpu.output(0, i)));
    }
    !leaves.is_empty()
}

fn decode(s: &str) -> String {
    let b = s.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("20");
                out.push(u8::from_str_radix(hex, 16).unwrap_or(b' '));
                i += 2;
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Position of a tile id such as "RS4" in the engine's numbering.
fn tile(id: &str, prefix: &str, order: &[u8]) -> Option<u8> {
    let k: u8 = id.strip_prefix(prefix)?.parse().ok()?;
    order.iter().position(|&x| x == k).map(|i| i as u8)
}

fn plain(n: usize) -> Vec<u8> {
    (1..=n as u8).collect()
}

/// A setup typed in by hand; whatever is missing is drawn at random.
fn read_setup(q: &Query, rng: &mut Rng) -> Result<Setup, String> {
    read_tiles(q, rng, false)
}

/// A snapshot taken after drafting may only show the assigned draft pieces.
fn read_tiles(q: &Query, rng: &mut Rng, after_draft: bool) -> Result<Setup, String> {
    let num = |k: &str, d: usize| q.get(k).and_then(|x| x.parse().ok()).unwrap_or(d);
    let players = num("players", 4);
    let draft = num("draft", 0);
    if !(2..=5).contains(&players) || draft >= NDRAFT {
        return Err("players must be 2-5 and draft 0-4".into());
    }
    let side = num("side", (players == 2) as usize).min(1);
    if side == 1 && players > 3 {
        return Err("the small side is for 2 or 3 players".into());
    }
    // 0 without the expansion, 1 its pieces are mixed in, 2 all of them that fit
    let exp = num("expansion", 0).min(2);
    let cfg = Config { players: players as u8, draft: draft as u8, map: side as u8, exp: exp as u8 };
    let kinds = |old: usize, all: usize| if exp > 0 { all } else { old };
    let mut s = Setup::random(cfg, rng);
    let list = |k: &str| -> Option<Vec<String>> {
        let v: Vec<String> = q.get(k)?.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
        (!v.is_empty()).then_some(v)
    };
    let read = |k: &str, n: usize, f: &dyn Fn(&str) -> Option<u8>| -> Result<Option<Vec<u8>>, String> {
        let Some(v) = list(k) else { return Ok(None) };
        let ids: Vec<u8> = v.iter().map(|x| f(x).ok_or(format!("{k}: unknown tile {x}"))).collect::<Result<_, _>>()?;
        let mut u = ids.clone();
        u.sort_unstable();
        u.dedup();
        if ids.len() != n || u.len() != n {
            return Err(format!("{k}: needs {n} different tiles, got {}", ids.len()));
        }
        Ok(Some(ids))
    };
    let standard = cfg.draft == DRAFT_STANDARD;
    if after_draft && q.get("rounds").is_some_and(|r| r.contains('-')) {
        let round: usize = q.get("state.round").and_then(|r| r.parse().ok()).filter(|r| (1..=6).contains(r))
            .ok_or("invalid snapshot round")?;
        let slots = list("rounds").ok_or("missing round tiles")?;
        if slots.len() != 6 {
            return Err("expected six round tile slots".into());
        }
        for (i, name) in slots.iter().enumerate() {
            s.round_tiles[i] = if name == "-" && i + 1 < round {
                NONE
            } else {
                let t = tile(name, "RS", &plain(NROUND)).ok_or("invalid or missing round tile")?;
                if s.round_tiles[..i].contains(&t) {
                    return Err("duplicate round tile".into());
                }
                t
            };
        }
    } else if let Some(v) = read("rounds", 6, &|x| tile(x, "RS", &plain(NROUND)))? {
        s.round_tiles.copy_from_slice(&v);
    }
    if let Some(v) = read("final", 1, &|x| tile(x, "FS", &FINAL_IDS))? {
        s.final_tile = v[0];
    }
    if let Some(v) = read("books", 3, &|x| tile(x, "B", &BOOK_IDS[..kinds(NBOOKACT, XBOOKACT)]))? {
        s.book_actions.copy_from_slice(&v);
    }
    if let Some(v) = read("innovations", 2 * players + 2, &|x| tile(x, "I", &plain(kinds(NINNOV, XINNOV))))? {
        s.innovations = v;
    }
    if let Some(v) = read("competencies", NCOMP, &|x| tile(x, "C", &plain(kinds(NCOMP, XCOMP))))? {
        s.competencies.copy_from_slice(&v);
    }
    let palaces = if standard { players + 2 } else { players + 1 };
    if let Some(v) = read("palaces", palaces, &|x| x.parse().ok().filter(|&p| (1..=kinds(NPALACES, XPALACES) as u8).contains(&p)))? {
        s.palaces = v;
    }
    let find = |v: &'static [&'static str]| move |x: &str| v.iter().position(|t| *t == x).map(|i| i as u8);
    // BGA removes the unused factions and terrains before the separate
    // first-bonus lap. The snapshot importer also verifies the exact pick
    // index against the completed choices of every player. Never relax
    // the public bonus pool or an earlier pick in the draft.
    let bonus_lap = matches!(cfg.draft, DRAFT_DRAFTING | DRAFT_SNAKE_LAST)
        && q.get("state.phase").map(String::as_str) == Some("draft")
        && q.get("ask").map(String::as_str) == Some("draft")
        && (3 * players..4 * players).contains(&num("amount", 0));
    let reduced = |key: &str| (after_draft || bonus_lap) && list(key).is_some_and(|v| v.len() == players);
    let displays = if reduced("displays") { players } else if standard { 7 } else { 6 };
    let factions = if reduced("factions") { players } else if standard { 7 } else { players + 1 };
    if standard && displays != factions {
        return Err("expected one faction per display".into());
    }
    if let Some(v) = read("displays", displays, &find(&TERRAIN_IDS))? {
        s.colors = v;
    }
    if let Some(v) = read("factions", factions, &find(&FACTION_IDS[..kinds(NFACTIONS, XFACTIONS)]))? {
        s.factions = v;
    }
    let letter = |x: &str| (x.len() == 1).then(|| x.as_bytes()[0].wrapping_sub(b'a')).filter(|&b| (b as usize) < kinds(NBONUS, XBONUS));
    if let Some(v) = read("bonus", if standard { displays + 3 } else { players + 3 }, &letter)? {
        s.bonus = v;
    }
    if let Some(a) = q.get("area").and_then(|x| x.parse().ok()).filter(|a| (12..=15).contains(a)) {
        s.area_tile = a;
    }
    Ok(s)
}

impl Server {
    pub fn new(gpu: Option<Gpu>, effort: Effort, top: usize, seed: u64) -> Server {
        let mut rng = Rng::new(seed);
        if let Some(g) = &gpu {
            Self::warm(g);
        }
        let setup = Setup::random(Config { players: 4, draft: 0, map: 0, exp: 0 }, &mut rng);
        let st = State::from_setup(&setup);
        Server {
            gpu,
            cpu: None,
            effort,
            top,
            rate: 10_000.0,
            patience: 1.0,
            gate: None,
            c_scale: Params::default().c_scale,
            plan: 64,
            courses: Default::default(),
            aim: None,
            tried: Vec::new(),
            allowed: Vec::new(),
            hurry: None,
            version: String::new(),
            rng,
            setup,
            past: vec![st],
            moves: Vec::new(),
            tree: None,
        }
    }

    /// The first run of every batch size takes longer. Chrome can do this
    /// on its loading thread while the CPU handles the first request.
    pub fn warm(g: &Gpu) {
        for rows in (0..).map(|k| g.batch >> k).take_while(|&r| r > 0) {
            (0..rows).for_each(|i| g.input(0, i).fill(0));
            g.submit(0, rows);
            g.wait(0);
        }
    }

    /// Go on with another evaluator.
    pub fn change(&mut self, gpu: Gpu, gate: Option<Gate>) {
        (self.gpu, self.gate) = (Some(gpu), gate);
    }

    fn now(&self) -> &State {
        self.past.last().unwrap()
    }

    /// Why no game with the expansion can begin, if it cannot: this network has
    /// never seen it. The formula that plays without a network knows the rules.
    fn untaught(&self) -> Option<&'static str> {
        self.gpu.as_ref().map(|g| g.arch.exp).or_else(|| self.cpu.as_ref().map(|n| n.arch.exp))
            .filter(|&exp| exp == 0).map(|_| UNTAUGHT)
    }

    /// The White Bridge: the newest one when somebody first had it.
    fn white_bridge(&self) -> Option<String> {
        let st = self.past.iter().find(|st| st.white != NONE)?;
        let (a, b) = st.bridge[st.n_bridge as usize - 1];
        Some(format!("{}-{}", name(a as usize), name(b as usize)))
    }

    fn act(&mut self, a: usize) {
        let mut next = self.now().clone();
        let (who, said) = (next.to_move(), Said::new(&next, a));
        let locks = next.p[who].locks;
        let mut legal = Vec::new();
        next.legal(&mut legal);
        if let Some(c) = self.courses[next.to_move()].as_mut().filter(|_| legal.len() > 1) {
            c.left |= c.steps.get(c.at) != Some(&(next.top().kind, a as u16));
            c.at += !c.left as usize;
        }
        self.allowed.clear();
        self.tried.clear();
        let known = next.n() == 2 && next.round < 6;
        next.apply(a);
        self.moves.push((who as u8, said, next.p[who].locks < locks));
        let known = next.over() || known && next.round == 6;
        self.tree = match self.tree.take() {
            Some(mut t) if !known => t.root().edges.iter().position(|e| e.act as usize == a).map(|e| {
                t.advance(e);
                t
            }),
            _ => None,
        };
        self.past.push(next);
    }

    /// Search the current position. In the last round the rest of the game is
    /// planned as well.
    fn think(&mut self, effort: Effort) {
        self.aim = None;
        self.tried.clear();
        let Effort::Time(t) = effort else {
            self.consider(None);
            self.search(effort, |_| true);
            return self.chart(None);
        };
        let begun = Instant::now();
        self.consider(Some(AIMING * t));
        self.chart(Some(PLANNING * t));
        let left = self.time_left(t, begun);
        let onward = self.for_playing_on(left);
        self.search(Effort::Time(left - onward), |_| true);
        self.play_on(onward);
    }

    /// How the best actions of the position are played on, if at all. In the
    /// draft and at the first buildings for every number of players; later only
    /// choices at the beginning of a turn, and with two players a longer search
    /// is better. The last round has its own plan, and whoever saves up does
    /// not play as the network alone would.
    fn open_end(&self) -> Option<How> {
        let st = self.now();
        if st.over() || self.wish().is_some() || !self.gpu.as_ref().is_some_and(|g| g.arch.acts > 0) {
            return None;
        }
        match st.top().kind {
            T_DRAFT => Some(onward::DRAFT),
            T_PLACE if st.round == 0 => Some(onward::FIRST),
            T_MAIN if st.phase == PH_ACTION && st.n() > 2 && ROUNDS_ON.contains(&st.round) => Some(onward::TURN),
            _ => None,
        }
    }

    /// What of `left` seconds goes to playing on.
    fn for_playing_on(&self, left: f32) -> f32 {
        self.open_end().map_or(0.0, |how| left * if how == onward::TURN { ONWARD } else { OPENING })
    }

    /// Play the best actions of the search on by the network alone, for about
    /// so many `seconds`, see `onward.rs`.
    fn play_on(&mut self, seconds: f32) {
        self.tried.clear();
        let Some(how) = self.open_end().filter(|_| seconds > 0.0) else { return };
        let (longer, most) = if how == onward::TURN { (LONGER, TRIED) } else { (OPENING_LONGER, OPENING_TRIED) };
        let Some(t) = &mut self.tree else { return };
        if !t.root().ready || t.root().edges.len() < 2 {
            return;
        }
        let st = self.past.last().unwrap();
        let (me, n) = (st.to_move(), st.n());
        let pi = t.target().to_vec();
        let pick = if t.rivals() > 0 { t.choose() } else { (0..pi.len()).max_by(|&a, &b| pi[a].total_cmp(&pi[b])).unwrap() };
        let worth = |e: usize| {
            let kid = t.nodes.get(t.root().edges[e].child as usize).filter(|k| k.visits > 0)?;
            Some(t.p.util.of(&kid.mean(), n)[me] / PER_POINT)
        };
        let Some(best) = worth(pick) else { return };
        let mut order: Vec<usize> = (0..pi.len()).filter(|&e| e != pick).collect();
        order.sort_by(|&a, &b| pi[b].total_cmp(&pi[a]));
        order.insert(0, pick);
        let list: Vec<(u16, f32)> = order.iter().filter_map(|&e| Some((t.root().edges[e].act, worth(e)?))).filter(|x| x.1 > best - BEHIND).take(most).collect();
        if list.len() < 2 {
            return;
        }
        let seed = self.rng.next();
        self.tried = self.weigh(&|_| st.clone(), &list, how, longer * seconds, seed);
    }

    /// Play the actions of `list` on for no more than so many `seconds`.
    fn weigh(&self, start: onward::Start, list: &[(u16, f32)], how: How, seconds: f32, seed: u64) -> Vec<Tried> {
        let Some(gpu) = &self.gpu else { return vec![] };
        let begun = Instant::now();
        let left = || seconds - begun.elapsed().as_secs_f32();
        let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| {
            if let Some(g) = &self.gate {
                g.hold(150);
            }
            evaluate(gpu, n, row, seen)
        };
        onward::weigh(&mut net, start, list, how, 6, &|| self.hurry.is_some_and(|f| f()), &left, seed)
    }

    /// For the search, out of `t` seconds since `begun`. Where a plan decides,
    /// it only tells the odds.
    fn time_left(&self, t: f32, begun: Instant) -> f32 {
        let most = if self.next_step().is_some() { 0.3 * t } else { t };
        (t - begun.elapsed().as_secs_f32()).clamp(0.2 * t, most)
    }

    /// `seen` is called again and again, may look at what has been found, and
    /// says whether to go on.
    fn search(&mut self, effort: Effort, mut seen: impl FnMut(&mut Search) -> bool) {
        let Some(gpu) = &self.gpu else { return };
        let sims = match effort {
            Effort::Sims(n) => n,
            Effort::Time(_) => usize::MAX,
        };
        let p = Params { c_scale: self.c_scale, top: self.top, sims, amend: amend::current(), wish: self.wish(), ..Params::default() };
        let mut tree = self.tree.take().unwrap_or_else(|| {
            let mut st = self.past.last().unwrap().clone();
            hide(&mut st, &mut self.rng);
            let mut t = Search::new(st, p);
            permit(&self.allowed, &mut t);
            t
        });
        tree.begin(p);
        match effort {
            Effort::Sims(_) => while step(gpu, &mut tree, 1, &mut self.rng) && seen(&mut tree) {},
            Effort::Time(t) => search_for(gpu, &self.gate, &mut tree, t, self.patience, &mut self.rate, &mut self.rng, seen),
        }
        self.tree = Some(tree);
    }

    /// Would the player to move do better to save up for the Palace than to go
    /// on as usual? Played out both ways, in up to so many `seconds` if there
    /// is a limit.
    fn consider(&mut self, seconds: Option<f32>) {
        self.aim = None;
        let Some(gpu) = self.gpu.as_ref().filter(|g| g.arch.acts > 0 && goal::open_question(self.now())) else { return };
        let mut st = self.now().clone();
        hide(&mut st, &mut self.rng);
        let me = st.to_move();
        let (begun, hurry) = (Instant::now(), self.hurry);
        let enough = || seconds.is_some_and(|s| begun.elapsed().as_secs_f32() >= s) || hurry.is_some_and(|f| f());
        let gate = &self.gate;
        let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| {
            if let Some(g) = gate {
                g.hold(150);
            }
            evaluate(gpu, n, row, seen)
        };
        // a single position: 64 games of each plan take hardly longer than 16
        let how = goal::Effort::palace(64, if seconds.is_some() { 576 } else { 64 });
        let ways = goal::look(&mut net, &[goal::Spot { st, me }], how, &enough, &mut self.rng).remove(0);
        self.aim = goal::wish(self.now(), &ways).map(|(wish, way)| Aim { who: me, wish, way });
    }

    /// What a search for the player to move should take into account.
    fn wish(&self) -> Option<after::Wish> {
        self.aim.as_ref().filter(|a| !self.now().over() && a.who == self.now().to_move()).map(|a| a.wish)
    }

    /// In the last round, plan the rest of the game for the player to move,
    /// in up to so many `seconds` if there is a limit.
    fn chart(&mut self, seconds: Option<f32>) {
        let me = self.now().to_move();
        let Some(gpu) = self.gpu.as_ref().filter(|_| self.plan > 0 && self.now().round == 6) else { return };
        // within a turn the plan it began with is as good as a new one
        if self.now().top().kind != T_MAIN && self.next_step().is_some() {
            return;
        }
        let mut st = self.now().clone();
        let (begun, hurry) = (Instant::now(), self.hurry);
        let enough = || seconds.is_some_and(|s| begun.elapsed().as_secs_f32() >= s) || hurry.is_some_and(|f| f());
        // more than this finds nothing better, see examples/late.rs
        let how = match seconds {
            Some(_) => late::Effort { each: 4 * self.plan, rounds: 12, check: 32, rare: 0.02 },
            None => late::Effort { each: self.plan, rounds: 6, check: 8, rare: 0.02 },
        };
        let old = self.courses[me].as_ref().map_or(&[][..], |c| &c.steps[c.at.min(c.steps.len())..]);
        let gate = &self.gate;
        let mut net = |n: usize, row: &(dyn Fn(usize, &mut [u16]) + Sync), seen: &mut dyn FnMut(usize, &[u16])| {
            if let Some(g) = gate {
                g.hold(150);
            }
            evaluate(gpu, n, row, seen)
        };
        let Some(best) = late::course(&mut net, &st, me, &self.allowed, old, how, &enough, &mut self.rng) else { return };
        let (mut names, mut legal) = (Vec::new(), Vec::new());
        for &(q, _, a) in &best.line {
            st.legal(&mut legal);
            if q as usize == me && names.len() < best.steps.len() && best.steps[names.len()] == (st.top().kind, a) && legal.len() > 1 {
                names.push(Said::new(&st, a as usize));
            }
            st.apply(a as usize);
        }
        self.courses[me] = Some(Course { steps: best.steps, names, at: 0, left: false, points: best.points, ways: best.ways });
    }

    /// The next action of the plan, if there is one for the decision at hand.
    fn next_step(&self) -> Option<u16> {
        let st = self.now();
        if st.over() {
            return None;
        }
        let c = self.courses[st.to_move()].as_ref().filter(|c| !c.left)?;
        let &(kind, a) = c.steps.get(c.at)?;
        let mut legal = Vec::new();
        st.legal(&mut legal);
        let fits = |list: &[u16]| list.contains(&a);
        (kind == st.top().kind && fits(&legal) && (self.allowed.is_empty() || fits(&self.allowed))).then_some(a)
    }

    fn outcome(v: &Outcome, n: usize) -> String {
        let pick = |a: usize, d: usize| (0..n).map(|q| format!("{:.*}", d, v[a + q])).collect::<Vec<_>>().join(",");
        format!("{{\"win\":[{}],\"vp\":[{}]}}", pick(0, 3), pick(10, 1))
    }

    /// What the search found, best actions first.
    fn analysis(&mut self) -> (String, Option<u16>) {
        let next = self.next_step();
        let st = self.past.last().unwrap();
        let Some(t) = &mut self.tree else { return ("null".into(), None) };
        let course = if st.over() { None } else { self.courses[st.to_move()].as_ref() };
        Self::findings(st, t, next, course, self.aim.as_ref(), &self.tried)
    }

    /// The same for a search still under way; `next` is the next step of the
    /// plan for the last round.
    fn findings(st: &State, t: &mut Search, next: Option<u16>, course: Option<&Course>, aim: Option<&Aim>, tried: &[Tried]) -> (String, Option<u16>) {
        let n = st.n();
        if !t.root().ready {
            return ("null".into(), None);
        }
        let pi = t.target().to_vec();
        let prior: Vec<f32> = {
            let top = t.root().edges.iter().fold(f32::NEG_INFINITY, |a, e| a.max(e.logit));
            let x: Vec<f32> = t.root().edges.iter().map(|e| (e.logit - top).exp()).collect();
            let s: f32 = x.iter().sum();
            x.iter().map(|v| v / s).collect()
        };
        let value = t.value();
        let mut order: Vec<usize> = (0..pi.len()).collect();
        order.sort_by(|&a, &b| pi[b].total_cmp(&pi[a]));
        // The better one of the last two, as in matches. One that was dropped before may still
        // look better, but on a third of their visits: in 512 positions with 10,000 simulations
        // taking the best of all lost .016 points more per decision (.012 either way).
        if t.rivals() > 0 {
            let pick = t.choose();
            let i = order.iter().position(|&e| e == pick).unwrap();
            order[..=i].rotate_right(1);
        }
        // the search and what playing on has shown, together
        for x in tried.iter().rev() {
            if let Some(i) = order.iter().position(|&e| t.root().edges[e].act == x.act) {
                order[..=i].rotate_right(1);
            }
        }
        // the plan for the last round goes first
        if let Some(i) = order.iter().position(|&e| Some(t.root().edges[e].act) == next) {
            order[..=i].rotate_right(1);
        }
        let best = t.root().edges[order[0]].act;
        // how much worse than the best an action looks, in points
        let worth = |e: usize| {
            let kid = t.nodes.get(t.root().edges[e].child as usize).filter(|k| k.visits > 0)?;
            Some(t.p.util.of(&kid.mean(), n)[st.to_move()] / PER_POINT + t.amended(e) + t.hoped(e))
        };
        // those played on are measured from the one the search would have taken
        let from = tried.iter().find(|x| x.better == 0.0).and_then(|x| t.root().edges.iter().position(|e| e.act == x.act)).and_then(worth);
        let worth = |e: usize| match (from, tried.iter().find(|x| x.act == t.root().edges[e].act)) {
            (Some(w), Some(x)) => Some(w + x.better),
            _ => worth(e),
        };
        let top = worth(order[0]);
        let mut o = format!("{{\"visits\":{},\"value\":{},\"best\":{best},\"actions\":[", t.root().visits, Self::outcome(&value, n));
        for (i, &e) in order.iter().take(12).enumerate() {
            let ed = &t.root().edges[e];
            let kid = t.nodes.get(ed.child as usize);
            let _ = write!(
                o,
                "{}{{\"id\":{},\"name\":\"{}\",\"p\":{:.4},\"prior\":{:.4},\"visits\":{},\"loss\":{},\"value\":{}}}",
                if i > 0 { "," } else { "" },
                ed.act,
                escape(&describe(st, ed.act as usize)),
                pi[e],
                prior[e],
                kid.map_or(0, |k| k.visits),
                top.zip(worth(e)).map_or("null".into(), |(a, b)| format!("{:.2}", (a - b).max(0.0))),
                kid.filter(|k| k.visits > 0).map_or("null".into(), |k| Self::outcome(&k.mean(), n))
            );
        }
        o.push(']');
        o.push_str(&Self::played_on(tried));
        let aim = aim.filter(|a| !st.over() && a.who == st.to_move() && st.top().kind == T_MAIN);
        if let Some((a, (tools, coins))) = aim.and_then(|a| Some((a, goal::palace_price(st, a.who)?))) {
            // 1: the best action buys it or leads to it, 0: it leaves the goods for it alone, -1: something else is better still
            let fits = goal::fits(st, best, a.wish.class, false);
            let _ = write!(
                o,
                ",\"aim\":{{\"what\":\"{}\",\"points\":{:.1},\"err\":{:.1},\"at_once\":{},\"tools\":{tools},\"coins\":{coins},\"games\":{},\"fits\":{fits:.0}}}",
                after::name_of(a.wish.class),
                a.way.points,
                a.way.err,
                a.way.eager,
                a.way.lines
            );
        }
        if let (Some(_), Some(c)) = (next, course) {
            let names: Vec<String> = c.names[c.at..].iter().map(|x| format!("\"{}\"", escape(&x.name))).collect();
            let asks: Vec<String> = c.names[c.at..].iter().map(|x| format!("[\"{}\",{}]", x.ask, x.amount)).collect();
            let _ = write!(o, ",\"plan\":{{\"vp\":{},\"steps\":[{}],\"asks\":[{}]", c.points, names.join(","), asks.join(","));
            if c.at == 0 && c.ways.len() > 1 {
                let ways = c.ways.iter().map(|w| {
                    let vp: Vec<String> = w.vp.iter().map(|v| format!("{v:.0}")).collect();
                    let [area, science, rest] = w.parts;
                    format!(
                        "{{\"id\":{},\"name\":\"{}\",\"scores\":[{}],\"area\":{area:.0},\"science\":{science:.0},\"leftover\":{rest:.0}}}",
                        w.act,
                        escape(&describe(st, w.act as usize)),
                        vp.join(",")
                    )
                });
                let ways: Vec<String> = ways.collect();
                let _ = write!(o, ",\"width\":{},\"projections\":[{}]", ways.len(), ways.join(","));
            }
            o.push('}');
        }
        o.push('}');
        (o, Some(best))
    }

    /// How the best of the actions played on did against the one the search
    /// would have taken.
    fn played_on(tried: &[Tried]) -> String {
        tried.first().map_or(String::new(), |x| {
            let err = tried.iter().find(|x| x.better == 0.0).map_or(0.0, |x| x.err);
            format!(",\"onward\":{{\"games\":{},\"better\":{:.1},\"err\":{err:.1}}}", x.games, x.better)
        })
    }

    fn view(&mut self) -> String {
        let st = self.now();
        let n = st.n();
        let mut legal = Vec::new();
        if !st.over() {
            st.legal(&mut legal);
        }
        let acts: Vec<String> =
            legal.iter().map(|&a| format!("{{\"id\":{a},\"name\":\"{}\"}}", escape(&describe(st, a as usize)))).collect();
        let ids: Vec<u16> = self.moves.iter().map(|(_, s, _)| s.id).collect();
        let log = self.moves.iter().map(|(q, s, lock)| format!("[{q},\"{}\",\"{}\",{},{lock}]", escape(&s.name), s.ask, s.amount));
        let log: Vec<String> = log.collect();
        let areas: Vec<u8> = (0..n).map(|q| st.area(q)).collect();
        let incomes: Vec<String> = (0..n)
            .map(|q| {
                let (c, t, s, w, b, v) = st.income_of(q);
                let l = st.p[q].income_levels();
                format!("{{\"coins\":{c},\"tools\":{t},\"scholars\":{s},\"power\":{w},\"books\":{b},\"vp\":{v},\"levels\":{l}}}")
            })
            .collect();
        let parts: Vec<String> = (0..n).map(|q| format!("{:?}", st.final_parts[q])).collect();
        let who = if st.over() { -1 } else { st.to_move() as i32 };
        let ask = if st.over() { "over" } else { ask(st.top()) };
        let quoted = |x: Option<&str>| x.map_or("null".into(), |x| format!("\"{}\"", escape(x)));
        let head = format!(
            "\"setup\":{},\"state\":{},\"who\":{who},\"ask\":\"{ask}\",\"amount\":{},\"legal\":[{}],\"log\":[{}],\"ids\":{ids:?},\"areas\":{areas:?},\"incomes\":[{}],\"final_parts\":[{}],\"has_net\":{},\"untaught\":{},\"white\":{}",
            setup_json(&self.setup),
            state_json(st),
            st.top().a,
            acts.join(","),
            log.join(","),
            incomes.join(","),
            parts.join(","),
            self.gpu.is_some() || self.cpu.is_some(),
            quoted(self.untaught()),
            quoted(self.white_bridge().as_deref())
        );
        format!("{{{head}}}")
    }

    /// CPU inference uses the same weights, move encoding and search as the
    /// native CPU evaluator. The accelerator-only final round planner stays off.
    fn cpu_turn(&mut self, effort: Effort) -> usize {
        let net = self.cpu.as_ref().unwrap();
        let (sims, seconds) = match effort {
            Effort::Sims(n) => (n, f32::INFINITY),
            Effort::Time(t) => (((t * 1000.) as usize).clamp(24, MOST), t),
        };
        let params = Params {
            c_scale: self.c_scale,
            top: self.top,
            sims,
            amend: amend::current(),
            ..Params::default()
        };
        let mut state = self.now().clone();
        hide(&mut state, &mut self.rng);
        let mut tree = Search::new(state, params);
        tree.begin(params);
        let start = Instant::now();
        let row_size = net.arch.row();
        loop {
            let leaves = tree.wave(24, 4, &mut self.rng);
            if leaves.is_empty() { break; }
            let mut x = vec![0u16; leaves.len() * row_size];
            for (&id, row) in leaves.iter().zip(x.chunks_exact_mut(row_size)) {
                tree.write_input(id, row);
            }
            let out = bga::cpu::forward(net, &x);
            tree.land(out.chunks_exact(net.arch.out()));
            let elapsed = start.elapsed().as_secs_f32();
            if elapsed >= seconds && tree.root().ready { break; }
            if seconds.is_finite() && elapsed >= 0.05 {
                let estimate = tree.done() as f32 * seconds / elapsed;
                tree.stretch((estimate as usize).max(tree.done() + 1).min(MOST));
            }
        }
        let edge = tree.choose();
        tree.root().edges[edge].act as usize
    }

    fn handle(&mut self, path: &str, q: &Query) -> Result<String, String> {
        let num = |k: &str, d: usize| q.get(k).and_then(|x| x.parse().ok()).unwrap_or(d);
        // `seconds`, or `sims` for the same number of simulations every time
        let effort = match (q.get("seconds").and_then(|x| x.parse().ok()), q.get("sims").and_then(|x| x.parse().ok())) {
            (Some(t), _) => Effort::Time(f32::clamp(t, 0.05, 600.0)),
            (_, Some(n)) => Effort::Sims(usize::clamp(n, 1, MOST)),
            _ => self.effort,
        };
        match path {
            "/api/state" => {}
            "/api/new" | "/api/restore" => {
                if let Some(why) = self.untaught().filter(|_| num("expansion", 0) > 0) {
                    return Err(why.into());
                }
                let restore = path == "/api/restore";
                let seed = q.get("seed").and_then(|x| x.parse().ok());
                if restore && seed.is_none() {
                    return Err("saved game needs a numeric seed".into());
                }
                // A rejected save must not change the game, its search or its RNG.
                let mut rng = seed.map(Rng::new).unwrap_or_else(|| self.rng.clone());
                let setup = read_setup(q, &mut rng)?;
                let initial = State::from_setup(&setup);
                let mut ids = Vec::new();
                if restore {
                    let moves = q.get("moves").ok_or("saved game needs moves")?;
                    let mut probe = initial.clone();
                    let mut legal = Vec::new();
                    if !moves.is_empty() {
                        for (i, value) in moves.split(',').enumerate() {
                            if i >= 4096 || probe.over() {
                                return Err("saved game contains too many moves".into());
                            }
                            let id = value.parse::<u16>().map_err(|_| format!("bad action at move {}", i + 1))?;
                            legal.clear();
                            probe.legal(&mut legal);
                            if !legal.contains(&id) {
                                return Err(format!("illegal action at move {}", i + 1));
                            }
                            probe.apply(id as usize);
                            ids.push(id);
                        }
                    }
                }
                self.rng = rng;
                self.setup = setup;
                self.past = vec![initial];
                self.moves.clear();
                self.tree = None;
                self.tried.clear();
                self.allowed.clear();
                self.aim = None;
                self.courses = Default::default();
                for id in ids {
                    self.act(id as usize);
                }
            }
            "/api/act" => {
                let a = num("id", usize::MAX);
                let mut legal = Vec::new();
                if self.now().over() {
                    return Err("the game is over".into());
                }
                self.now().legal(&mut legal);
                if !legal.iter().any(|&x| x as usize == a) {
                    return Err("this action is not possible now".into());
                }
                self.act(a);
            }
            "/api/undo" => {
                for _ in 0..num("n", 1) {
                    if self.past.len() > 1 {
                        self.past.pop();
                        self.moves.pop();
                    }
                }
                self.tree = None;
                self.tried.clear();
                self.courses = Default::default();
            }
            // the AI makes one decision for whoever is to move
            "/api/ai" => {
                if self.now().over() {
                    return Err("the game is over".into());
                }
                let mut legal = Vec::new();
                self.now().legal(&mut legal);
                let a = if legal.len() == 1 {
                    legal[0] as usize
                } else if self.cpu.is_some() {
                    self.cpu_turn(effort)
                } else if self.gpu.is_some() {
                    self.think(effort);
                    let t = self.tree.as_mut().unwrap();
                    let e = t.choose();
                    let a = self.tried.first().map_or(t.root().edges[e].act, |x| x.act);
                    self.next_step().unwrap_or(a) as usize
                } else {
                    let st = self.now().clone();
                    Heuristic::new(HeurWeights::default(), 2000, 0.0).choose(&st, &legal, &mut self.rng)
                };
                self.act(a);
            }
            _ => return Err("unknown request".into()),
        }
        Ok(self.view())
    }

    // Boardroom loopback server
    fn answer(&mut self, mut s: TcpStream) -> std::io::Result<()> {
        let timeout = Some(std::time::Duration::from_secs(5));
        s.set_read_timeout(timeout)?;
        s.set_write_timeout(timeout)?;
        let port = s.local_addr()?.port();
        let mut r = BufReader::new(std::io::Read::take(&s, 65536));
        let mut line = String::new();
        r.read_line(&mut line)?;
        let mut request = line.split_whitespace();
        let method = request.next().unwrap_or("");
        let target = request.next().unwrap_or("");
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut host = None;
        let mut api = false;
        let mut origin_ok = true;
        loop {
            let mut h = String::new();
            if r.read_line(&mut h)? == 0 {
                return Ok(());
            }
            if h == "\r\n" || h == "\n" {
                break;
            }
            let Some((key, value)) = h.split_once(':') else { return Ok(()) };
            let value = value.trim();
            if key.eq_ignore_ascii_case("Host") {
                if host.is_some() { return Ok(()) }
                host = Some(value.to_ascii_lowercase());
            } else if key.eq_ignore_ascii_case("X-Boardroom") {
                api = value == "1";
            } else if key.eq_ignore_ascii_case("Origin") {
                origin_ok &= value == format!("http://127.0.0.1:{port}") || value == format!("http://localhost:{port}");
            }
        }
        let local = host.is_some_and(|v| v == "localhost" || v == "127.0.0.1"
            || v == format!("localhost:{port}") || v == format!("127.0.0.1:{port}"));

        fn send(s: &mut TcpStream, status: &str, mime: &str, body: &[u8], head: bool) -> std::io::Result<()> {
            write!(s, "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\n\
                Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\
                Cross-Origin-Resource-Policy: same-origin\r\nX-Frame-Options: SAMEORIGIN\r\n\
                Referrer-Policy: no-referrer\r\nConnection: close\r\n\r\n", body.len())?;
            if head { Ok(()) } else { s.write_all(body) }
        }
        let head = method == "HEAD";
        if !local || !origin_ok || (path.starts_with("/api/") && !api) {
            return send(&mut s, "403 Forbidden", "text/plain", b"Local requests only", head);
        }
        if method != "GET" && !(head && !path.starts_with("/api/")) {
            return send(&mut s, "405 Method Not Allowed", "text/plain", b"GET required", head);
        }
        if let Some((kind, bytes)) = boardroom_asset(path) {
            return send(&mut s, "200 OK", kind, bytes, head);
        }
        if !path.starts_with("/api/") {
            return send(&mut s, "404 Not Found", "text/plain", b"Not found", head);
        }
        if !matches!(path, "/api/version" | "/api/state" | "/api/new" | "/api/act" | "/api/undo" | "/api/ai" | "/api/restore") {
            return send(&mut s, "404 Not Found", "application/json", br#"{"error":"unknown request"}"#, head);
        }
        let mime = "application/json; charset=utf-8";
        if path == "/api/version" {
            let backend = if self.cpu.is_some() { "CPU" } else if self.gpu.is_some() { "Apple" } else { "heuristic" };
            let reply = format!("{{\"model\":\"{}\",\"has_net\":{},\"backend\":\"{backend}\"}}",
                escape(BOARDROOM_MODEL.trim()), self.gpu.is_some() || self.cpu.is_some());
            return send(&mut s, "200 OK", mime, reply.as_bytes(), false);
        }
        let q: Query = query.split('&')
            .filter_map(|p| p.split_once('='))
            .map(|(k, v)| (decode(k), decode(v)))
            .collect();
        match self.handle(path, &q) {
            Ok(body) => send(&mut s, "200 OK", mime, body.as_bytes(), false),
            Err(e) => send(&mut s, "400 Bad Request", mime,
                format!("{{\"error\":\"{}\"}}", escape(&e)).as_bytes(), false),
        }
    }

    pub fn run(&mut self, port: u16) -> std::io::Result<()> {
        let l = TcpListener::bind(("127.0.0.1", port))?;
        let url = format!("http://{}", l.local_addr()?);
        println!("open {url}");
        std::io::stdout().flush()?;
        if std::env::args_os().any(|arg| arg == "--open") {
            match std::process::Command::new("/usr/bin/open").arg(&url).status() {
                Ok(status) if status.success() => {}
                _ => eprintln!("Open {url} in a browser on this Mac."),
            }
        }
        for s in l.incoming() {
            let t = Instant::now();
            if let Err(e) = s.and_then(|s| self.answer(s)) {
                eprintln!("request failed after {:.1} s: {e}", t.elapsed().as_secs_f64());
            }
        }
        Ok(())
    }
}
