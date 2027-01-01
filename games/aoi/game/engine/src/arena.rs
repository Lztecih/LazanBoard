//! Self-play for training and matches between agents.

use crate::amend::{self, Amend};
use crate::net::*;
use crate::people::Tables;
use crate::play::*;
use crate::record::*;
use crate::rng::Rng;
use crate::state::*;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};

/// Table size, draft mode and map of a self-play game, and in `extra` of the
/// games the expansion: twice as often mixed in as with all of its pieces.
pub fn random_config(rng: &mut Rng, extra: f32) -> Config {
    let players = 2 + rng.below(4) as u8;
    let map = match players {
        2 => 1,
        3 => rng.below(2) as u8,
        _ => 0,
    };
    let draft = rng.below(NDRAFT) as u8;
    let exp = if extra > 0.0 && rng.unit() < extra { 1 + (rng.below(3) == 0) as u8 } else { 0 };
    Config { players, draft, map, exp }
}

pub struct Plan {
    pub dir: String,
    pub threads: usize,
    pub lanes: usize,
    pub batch: usize,
    /// More workers whose lanes run on the Neural Engine: threads, lanes, batch.
    pub ane: [usize; 3],
    /// Seconds between new networks for them.
    pub ane_every: u64,
    pub caps: Caps,
    /// Share of games with the expansion, once the network has places for it.
    pub extra: f32,
    /// Share of games that begin inside a game of `dir/people.aog`, see `people.rs`.
    pub people: f32,
    /// Threads that plan the last round.
    pub planners: usize,
    /// Games per data file.
    pub file_games: usize,
    /// Stop after this many games (0 = run until `dir/stop` exists).
    pub games: u64,
    pub seed: u64,
}

#[derive(Default)]
struct Tally {
    games: u64,
    decisions: u64,
    /// By table size, with the expansion in the second half.
    vp: [f64; 12],
    win: [f64; 12],
    count: [u64; 12],
}

/// Games go into files of a folder, one after the other: the one that is being
/// written, how many games it has, and its number.
struct Files {
    dir: String,
    each: usize,
    open: Mutex<(Option<Writer>, usize, u64)>,
}

impl Files {
    /// Goes on numbering after the files that are there.
    fn new(dir: String, each: usize) -> std::io::Result<Files> {
        std::fs::create_dir_all(&dir)?;
        let last = std::fs::read_dir(&dir)?.filter_map(|f| f.ok()?.file_name().to_str()?.get(..7)?.parse::<u64>().ok()).max();
        Ok(Files { dir, each, open: Mutex::new((None, 0, last.map_or(0, |n| n + 1))) })
    }

    fn path(&self, n: u64, done: bool) -> String {
        format!("{}/{n:07}.aog{}", self.dir, if done { "" } else { ".part" })
    }

    fn close(&self, o: &mut (Option<Writer>, usize, u64)) -> std::io::Result<()> {
        if let Some(w) = o.0.take() {
            w.finish()?;
            std::fs::rename(self.path(o.2, false), self.path(o.2, true))?;
            (o.1, o.2) = (0, o.2 + 1);
        }
        Ok(())
    }

    fn push(&self, game: &GameRec) -> std::io::Result<()> {
        let mut o = self.open.lock().unwrap();
        if o.0.is_none() {
            o.0 = Some(Writer::create(&self.path(o.2, false))?);
        }
        o.0.as_mut().unwrap().push(game)?;
        o.1 += 1;
        if o.1 >= self.each { self.close(&mut o) } else { Ok(()) }
    }

    fn finish(&self) -> std::io::Result<()> {
        self.close(&mut self.open.lock().unwrap())
    }
}

/// Light games per file: they are small and there are many.
const LIGHT_GAMES: usize = 2048;

struct Feed<'a> {
    plan: &'a Plan,
    extra: f32,
    tables: RwLock<Option<Tables>>,
    given: AtomicU64,
    files: Files,
    /// Light games, see `Caps::light`: only for the forecast of the end.
    light: Option<Files>,
    lights: AtomicU64,
    tally: Mutex<Tally>,
    /// Games to go on with from when the program last had to end, usual and light ones, and those
    /// that are under way when it has to end now.
    kept: [Mutex<Vec<Paused>>; 2],
    paused: Mutex<Vec<Paused>>,
    stop: &'a AtomicBool,
}

impl Source for Feed<'_> {
    fn next(&self, rng: &mut Rng) -> Option<Job> {
        let id = self.given.fetch_add(1, Ordering::Relaxed);
        if self.stop.load(Ordering::Relaxed) || self.plan.games > 0 && id >= self.plan.games {
            return None;
        }
        if rng.unit() < self.plan.people {
            if let Some(t) = self.tables.read().unwrap().as_ref().filter(|t| !t.is_empty()) {
                let (setup, first) = t.draw(rng);
                if setup.cfg.exp == 0 || self.extra > 0.0 {
                    return Some(Job { id, setup, seats: [0; MAXP], start: None, wish: None, first });
                }
            }
        }
        let cfg = random_config(rng, self.extra);
        Some(Job { id, setup: Setup::random(cfg, rng), seats: [0; MAXP], start: None, wish: None, first: vec![] })
    }

    fn done(&self, _job: Job, game: GameRec, st: &State) {
        {
            let mut t = self.tally.lock().unwrap();
            let n = st.n();
            t.games += 1;
            t.decisions += game.recs.len() as u64;
            let i = n + 6 * (st.cfg.exp > 0) as usize;
            t.count[i] += 1;
            t.vp[i] += game.vp.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
            t.win[i] += *game.vp.iter().max().unwrap() as f64;
        }
        self.files.push(&game).expect("cannot write game data");
    }

    fn light(&self, _job: Job, game: GameRec, _st: &State) {
        self.lights.fetch_add(1, Ordering::Relaxed);
        self.light.as_ref().expect("no folder for light games").push(&game).expect("cannot write game data");
    }

    fn resume(&self, light: bool) -> Option<Paused> {
        if self.stop.load(Ordering::Relaxed) {
            return None;
        }
        self.kept[light as usize].lock().unwrap().pop()
    }

    fn pause(&self, game: Paused) {
        self.paused.lock().unwrap().push(game);
    }
}

/// Whether the system has asked the program to end.
static ASKED: AtomicBool = AtomicBool::new(false);

extern "C" fn asked(_: i32) {
    ASKED.store(true, Ordering::Relaxed);
}

extern "C" {
    fn signal(number: i32, handler: extern "C" fn(i32)) -> *const std::ffi::c_void;
}

fn stamp(path: &str) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Signs a worker off, also after a panic; the others then stop as well and
/// the program ends with an error instead of running on with fewer threads.
struct Leave<'a> {
    running: &'a AtomicU64,
    stop: &'a AtomicBool,
}

impl Drop for Leave<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.stop.store(true, Ordering::Relaxed);
        }
        self.running.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Play games with the newest network of `dir` until told to stop, by a file or by the system. Thousands
/// are under way then, minutes of play: they are kept in `dir/paused.bin` and go on at the next start.
pub fn selfplay(plan: &Plan) -> Result<(), String> {
    for number in [2, 15] {
        // SIGINT and SIGTERM
        unsafe { signal(number, asked) };
    }
    let net = format!("{}/net.bin", plan.dir);
    let stop_file = format!("{}/stop", plan.dir);
    let files = |name: &str, each: usize| Files::new(format!("{}/{name}", plan.dir), each).map_err(|e| e.to_string());
    let data = files("data", plan.file_games)?;
    let light = if plan.caps.light > 0.0 { Some(files("light", LIGHT_GAMES)?) } else { None };
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    crate::amend::note_scale(&plan.dir, now, plan.caps.full.c_scale).map_err(|e| e.to_string())?;
    let first = data.open.lock().unwrap().2;
    // what its searches misjudge, see amend.rs
    let lessons = format!("{}/amend.txt", plan.dir);
    let mut told = None;
    let mut seen = stamp(&net);
    let weights = Weights::read(&net).map_err(|e| e.to_string())?;
    let gpu: Vec<Gpu> = match plan.threads {
        0 => vec![],
        n => vec![Gpu::new(&weights, plan.batch, n * plan.lanes, 1)?],
    };
    let [ane_threads, ane_lanes, ane_batch] = plan.ane;
    let ane: Vec<Gpu> = match ane_threads {
        0 => vec![],
        n => vec![Gpu::on_ane(&weights, ane_batch, n * ane_lanes)?],
    };
    let extra = if weights.arch.exp > 0 { plan.extra } else { 0.0 };
    if extra != plan.extra {
        let _ = writeln!(std::io::stderr(), "{net} does not know the expansion: games without it");
    }
    drop(weights);
    let people = format!("{}/people.aog", plan.dir);
    let agents = [Agent::Net { model: 0, params: plan.caps.full }];
    let (evals, stop) = (AtomicU64::new(0), AtomicBool::new(false));
    let ane_evals = AtomicU64::new(0);
    // The Neural Engine takes seconds to prepare a network, and the system
    // keeps about 16 MB on disk for each until it cleans up. So new ones are
    // prepared in the background, and only every few minutes.
    let (ane_busy, ane_loads) = (AtomicBool::new(false), AtomicU64::new(0));
    let (mut ane_seen, mut ane_last) = (seen, Instant::now());
    let paused = format!("{}/paused.bin", plan.dir);
    let (light_ones, usual): (Vec<Paused>, Vec<Paused>) = match read_paused(&paused) {
        Ok(games) => games.into_iter().partition(|g| g.light),
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                let _ = writeln!(std::io::stderr(), "cannot go on with the games of before: {e}");
            }
            Default::default()
        }
    };
    // gone before it is used: should one of these games make the program fail, it starts without them
    let _ = std::fs::remove_file(&paused);
    if !usual.is_empty() || !light_ones.is_empty() {
        let _ = writeln!(std::io::stderr(), "going on with {} games and {} light ones", usual.len(), light_ones.len());
    }
    let feed = Feed {
        plan,
        kept: [Mutex::new(usual), Mutex::new(light_ones)],
        paused: Mutex::default(),
        extra,
        tables: RwLock::new(None),
        given: AtomicU64::new(0),
        files: data,
        light,
        lights: AtomicU64::new(0),
        tally: Mutex::default(),
        stop: &stop,
    };
    // games of people, again whenever there are more of them
    let meet = |met: &mut Option<SystemTime>| {
        let now = stamp(&people);
        if plan.people <= 0.0 || now == *met {
            return;
        }
        *met = now;
        match Tables::read(&people) {
            Ok(t) => {
                let _ = writeln!(std::io::stderr(), "{} games of people", t.len());
                *feed.tables.write().unwrap() = Some(t);
            }
            Err(e) => {
                let _ = writeln!(std::io::stderr(), "cannot read {people}: {e}");
            }
        }
    };
    let mut met = None;
    meet(&mut met);
    let [gate, neural] = [false, true].map(|n| Gate::open(&format!("{}/gpu", plan.dir), n));
    let pool = Pool::default();
    let planners = if plan.caps.late > 0.0 { plan.planners } else { 0 };
    let table =
        Table { agents: &agents, caps: Some(plan.caps), source: &feed, evals: &evals, stop: &stop, gate: gate.as_ref(), pool: (planners > 0).then_some(&pool), scouts: None, rows: 1 };
    let ane_table = Table { evals: &ane_evals, gate: neural.as_ref(), ..table };
    let running = AtomicU64::new((plan.threads + ane_threads) as u64);
    // a restarted run must not play the games of the last one again
    let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let seed = plan.seed.wrapping_add((first ^ clock).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    std::thread::scope(|s| {
        for t in 0..plan.threads {
            let (table, gpu, running) = (&table, &gpu, &running);
            s.spawn(move || {
                let _out = Leave { running, stop: table.stop };
                let lanes: Vec<usize> = (t * plan.lanes..(t + 1) * plan.lanes).collect();
                worker(table, gpu, &lanes, seed.wrapping_mul(1009).wrapping_add(t as u64));
            });
        }
        for t in 0..ane_threads {
            let (table, ane, running) = (&ane_table, &ane, &running);
            s.spawn(move || {
                let _out = Leave { running, stop: table.stop };
                let lanes: Vec<usize> = (t * ane_lanes..(t + 1) * ane_lanes).collect();
                worker(table, ane, &lanes, seed.wrapping_mul(1009).wrapping_add((plan.threads + t) as u64));
            });
        }
        for _ in 0..planners {
            s.spawn(|| pool.serve(&stop));
        }
        let mut last = Instant::now();
        let mut loads = 0;
        while running.load(Ordering::Relaxed) > 0 {
            std::thread::sleep(Duration::from_millis(500));
            if ASKED.load(Ordering::Relaxed) || std::path::Path::new(&stop_file).exists() {
                stop.store(true, Ordering::Relaxed);
            }
            meet(&mut met);
            let now = stamp(&lessons);
            if now != told {
                told = now;
                match std::fs::read_to_string(&lessons).map_err(|e| e.to_string()).and_then(|x| Amend::read(&x)) {
                    Ok(a) => amend::install(Some(a)),
                    Err(e) => {
                        let _ = writeln!(std::io::stderr(), "cannot read {lessons}: {e}");
                    }
                }
            }
            let now = stamp(&net);
            if now != seen {
                match Weights::read(&net).map_err(|e| e.to_string()).and_then(|w| gpu.iter().try_for_each(|g| g.load(&w))) {
                    Ok(()) => {
                        seen = now;
                        loads += 1;
                    }
                    Err(e) => {
                        let _ = writeln!(std::io::stderr(), "cannot load new network: {e}");
                    }
                }
            }
            if now != ane_seen
                && !ane.is_empty()
                && ane_last.elapsed().as_secs() >= plan.ane_every
                && !ane_busy.swap(true, Ordering::Relaxed)
            {
                (ane_seen, ane_last) = (now, Instant::now());
                let (net, ane, busy, loads) = (&net, &ane[0], &ane_busy, &ane_loads);
                s.spawn(move || {
                    match Weights::read(net).map_err(|e| e.to_string()).and_then(|w| ane.load(&w)) {
                        Ok(()) => {
                            loads.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            let _ = writeln!(std::io::stderr(), "cannot load new network: {e}");
                        }
                    }
                    busy.store(false, Ordering::Relaxed);
                });
            }
            let dt = last.elapsed().as_secs_f64();
            if dt >= 60.0 || running.load(Ordering::Relaxed) == 0 {
                last = Instant::now();
                let t = std::mem::take(&mut *feed.tally.lock().unwrap());
                let e = evals.swap(0, Ordering::Relaxed);
                let ea = ane_evals.swap(0, Ordering::Relaxed);
                let per = |x: &[f64; 12], from: usize| {
                    (from + 2..from + 6).map(|n| format!("{:.1}", x[n] / t.count[n].max(1) as f64)).collect::<Vec<_>>().join(", ")
                };
                let more = match t.count[6..].iter().sum::<u64>() {
                    0 => String::new(),
                    n => format!(", \"extra\": {n}, \"extra_vp\": [{}], \"extra_winner\": [{}]", per(&t.vp, 6), per(&t.win, 6)),
                };
                let lights = match feed.lights.swap(0, Ordering::Relaxed) {
                    0 => String::new(),
                    n => format!(", \"light\": {n}"),
                };
                let _ = writeln!(
                    std::io::stdout(),
                    "{{\"games\": {}{lights}, \"decisions\": {}, \"seconds\": {dt:.1}, \"evals_per_s\": {:.0}, \"ane_evals_per_s\": {:.0}, \"games_per_s\": {:.2}, \"loads\": {loads}, \"ane_loads\": {}, \"vp\": [{}], \"winner\": [{}]{more}}}",
                    t.games,
                    t.decisions,
                    e as f64 / dt,
                    ea as f64 / dt,
                    t.games as f64 / dt,
                    ane_loads.load(Ordering::Relaxed),
                    per(&t.vp, 0),
                    per(&t.win, 0)
                );
            }
        }
        pool.close();
    });
    let left: Vec<Paused> = std::iter::once(&feed.paused).chain(&feed.kept).flat_map(|k| std::mem::take(&mut *k.lock().unwrap())).collect();
    let keep = || {
        if !left.is_empty() {
            write_paused(&format!("{paused}.part"), &left)?;
            std::fs::rename(format!("{paused}.part"), &paused)?;
        }
        std::iter::once(&feed.files).chain(&feed.light).try_for_each(Files::finish)
    };
    keep().map_err(|e| e.to_string())
}

/// Seating of a match.
#[derive(Clone, Copy, PartialEq)]
pub enum Seating {
    /// Half of the seats each, then the same setup with sides swapped.
    Half,
    /// One seat for A, all others for B; every seat once per setup.
    Lone,
}

struct Fixture<'a> {
    cfgs: &'a [Config],
    /// Games of people to begin in, one kind of them for each of `cfgs`.
    tables: Option<&'a Tables>,
    setups: u64,
    seating: Seating,
    seed: u64,
    given: AtomicU64,
    list: Vec<(u64, [u8; MAXP])>,
    out: Mutex<Vec<(u64, [u8; MAXP], Vec<i16>)>>,
}

impl Fixture<'_> {
    fn setup(&self, k: u64) -> (Setup, Vec<u16>) {
        let c = (k % self.cfgs.len() as u64) as usize;
        let mut rng = Rng::new(self.seed.wrapping_mul(7_368_787).wrapping_add(k));
        match self.tables {
            Some(t) => t.draw_from(c, &mut rng),
            None => (Setup::random(self.cfgs[c], &mut rng), vec![]),
        }
    }

    fn fill(&mut self) {
        for k in 0..self.setups {
            let n = self.cfgs[(k % self.cfgs.len() as u64) as usize].players as usize;
            match self.seating {
                Seating::Half => {
                    // a random split of the seats and its mirror image
                    let mut rng = Rng::new(self.seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut order: Vec<usize> = (0..n).collect();
                    for i in (1..n).rev() {
                        order.swap(i, rng.below(i + 1));
                    }
                    let mut a = [1u8; MAXP];
                    let half = (n + rng.below(2)) / 2;
                    for &q in &order[..half] {
                        a[q] = 0;
                    }
                    self.list.push((k, a));
                    self.list.push((k, a.map(|x| 1 - x)));
                }
                Seating::Lone => {
                    for q in 0..n {
                        let mut a = [1u8; MAXP];
                        a[q] = 0;
                        self.list.push((k, a));
                    }
                }
            }
        }
    }
}

impl Source for Fixture<'_> {
    fn next(&self, _rng: &mut Rng) -> Option<Job> {
        let i = self.given.fetch_add(1, Ordering::Relaxed);
        let (k, seats) = *self.list.get(i as usize)?;
        let (setup, first) = self.setup(k);
        Some(Job { id: k, setup, seats, start: None, wish: None, first })
    }

    fn done(&self, job: Job, game: GameRec, _st: &State) {
        self.out.lock().unwrap().push((job.id, job.seats, game.vp));
    }
}

#[derive(Default, Clone, Debug)]
pub struct Score {
    pub games: usize,
    pub setups: usize,
    /// Wins per seat of A times the table size: 1 is par.
    pub win: Mean,
    /// Points of A minus points of B.
    pub margin: Mean,
    pub vp_a: Mean,
    pub vp_b: Mean,
    /// Points of the winner, whoever it is.
    pub vp_top: Mean,
}

/// Mean over setups; several configurations can be pooled.
#[derive(Default, Clone, Copy, Debug)]
pub struct Mean {
    n: f64,
    sum: f64,
    /// Squared deviations within the configurations, and their freedom.
    dev: f64,
    free: f64,
}

impl Mean {
    pub fn of(v: impl Iterator<Item = f64> + Clone) -> Mean {
        let n = v.clone().count() as f64;
        let sum: f64 = v.clone().sum();
        let m = sum / n.max(1.0);
        Mean { n, sum, dev: v.map(|x| (x - m) * (x - m)).sum(), free: (n - 1.0).max(0.0) }
    }

    pub fn pool(self, o: Mean) -> Mean {
        Mean { n: self.n + o.n, sum: self.sum + o.sum, dev: self.dev + o.dev, free: self.free + o.free }
    }

    pub fn mean(&self) -> f64 {
        self.sum / self.n.max(1.0)
    }

    /// Standard error; NaN when there is nothing to estimate it from.
    pub fn err(&self) -> f64 {
        if self.free > 0.0 {
            (self.dev / self.free / self.n).sqrt()
        } else {
            f64::NAN
        }
    }
}

impl Score {
    pub fn pool(self, o: Score) -> Score {
        Score {
            games: self.games + o.games,
            setups: self.setups + o.setups,
            win: self.win.pool(o.win),
            margin: self.margin.pool(o.margin),
            vp_a: self.vp_a.pool(o.vp_a),
            vp_b: self.vp_b.pool(o.vp_b),
            vp_top: self.vp_top.pool(o.vp_top),
        }
    }

    pub fn json(&self) -> String {
        let num = |x: f64, d: usize| if x.is_finite() { format!("{x:.d$}") } else { "null".into() };
        format!(
            "\"games\": {}, \"win\": {}, \"win_err\": {}, \"margin\": {}, \"margin_err\": {}, \"vp_a\": {}, \"vp_b\": {}, \"vp_top\": {}",
            self.games,
            num(self.win.mean(), 3),
            num(self.win.err(), 3),
            num(self.margin.mean(), 2),
            num(self.margin.err(), 2),
            num(self.vp_a.mean(), 1),
            num(self.vp_b.mean(), 1),
            num(self.vp_top.mean(), 1)
        )
    }
}

/// Play A against B on `setups` setups cycling through `cfgs`; with `tables` those
/// are the kinds of games of people there are, and each game begins in one of them.
#[allow(clippy::too_many_arguments)]
pub fn versus(
    models: &[Gpu],
    agents: [Agent; 2],
    cfgs: &[Config],
    tables: Option<&Tables>,
    setups: u64,
    seating: Seating,
    seed: u64,
    threads: usize,
    rows: usize,
    gate: Option<&Gate>,
    scout: Option<&Gpu>,
) -> Vec<(Config, Score)> {
    let mut fx = Fixture {
        cfgs,
        tables,
        setups,
        seating,
        seed,
        given: AtomicU64::new(0),
        list: Vec::new(),
        out: Mutex::default(),
    };
    fx.fill();
    let (evals, stop) = (AtomicU64::new(0), AtomicBool::new(false));
    // as many threads for the plans, if there are any
    let pool = Pool::default();
    let planned = agents.iter().any(|a| matches!(a, Agent::Net { params, .. } if params.plan > 0));
    let scouts = Scouts::default();
    let table =
        Table { agents: &agents, caps: None, source: &fx, evals: &evals, stop: &stop, gate, pool: planned.then_some(&pool), scouts: scout.map(|_| &scouts), rows };
    std::thread::scope(|s| {
        let players: Vec<_> = (0..threads)
            .map(|t| {
                let table = &table;
                let lanes = models.first().map_or(1, |m| m.lanes / threads);
                s.spawn(move || {
                    let l: Vec<usize> = (t * lanes..(t + 1) * lanes).collect();
                    worker(table, models, &l, seed.wrapping_mul(31).wrapping_add(t as u64));
                })
            })
            .collect();
        for _ in 0..if planned { threads } else { 0 } {
            s.spawn(|| pool.serve(&stop));
        }
        if let Some(g) = scout {
            let (scouts, evals, stop) = (&scouts, &evals, &stop);
            s.spawn(move || scouts.serve(g, gate, evals, seed ^ 0x5C0, stop));
        }
        let ends: Vec<_> = players.into_iter().map(|p| p.join()).collect();
        pool.close();
        scouts.close();
        ends.into_iter().for_each(|e| e.unwrap());
    });
    let out = fx.out.into_inner().unwrap();
    let mut res = Vec::new();
    for (c, cfg) in cfgs.iter().enumerate() {
        let n = cfg.players as usize;
        // one number per setup: games on the same setup are not independent
        let mut per: std::collections::BTreeMap<u64, [f64; 8]> = Default::default();
        let mut games = 0;
        for (k, seats, vp) in out.iter().filter(|x| x.0 % cfgs.len() as u64 == c as u64) {
            games += 1;
            let top = *vp.iter().max().unwrap();
            let ties = vp.iter().filter(|&&v| v == top).count() as f64;
            let e = per.entry(*k).or_default();
            e[6] += top as f64;
            e[7] += 1.0;
            for q in 0..n {
                let s = seats[q] as usize;
                e[s] += vp[q] as f64;
                e[2 + s] += 1.0;
                if vp[q] == top {
                    e[4 + s] += 1.0 / ties;
                }
            }
        }
        let list: Vec<[f64; 8]> = per.into_values().collect();
        res.push((
            *cfg,
            Score {
                games,
                setups: list.len(),
                win: Mean::of(list.iter().map(|e| e[4] / e[2] * n as f64)),
                margin: Mean::of(list.iter().map(|e| e[0] / e[2] - e[1] / e[3])),
                vp_a: Mean::of(list.iter().map(|e| e[0] / e[2])),
                vp_b: Mean::of(list.iter().map(|e| e[1] / e[3])),
                vp_top: Mean::of(list.iter().map(|e| e[6] / e[7])),
            },
        ));
    }
    res
}
