//! Command line tools: fuzzing, benchmarks.

use aoi_engine::acts::{encode_full, tell_all, MOVES};
use aoi_engine::amend::{self, Amend};
use aoi_engine::arena::*;
use aoi_engine::encode::{encode, NFLAT, NIN, NPLANE};
use aoi_engine::heur::*;
use aoi_engine::mcts::{Params, Tilt, TASTES};
use aoi_engine::net::{Arch, Gpu, Weights as NetWeights};
use aoi_engine::people::Tables;
use aoi_engine::play::{worker, Agent, Caps, Gate, Job, Source, Table};
use aoi_engine::record::{GameRec, Rec, Writer, FULL};
use aoi_engine::relate::{encode_all, FIRST, NROW, XFLAT, XPLANE};
use aoi_engine::rng::Rng;
use aoi_engine::state::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

fn arg(args: &[String], name: &str, default: usize) -> usize {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn text(args: &[String], name: &str, default: &str) -> String {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or(default.into())
}

/// Random play that prefers anything over passing, to reach rich positions.
fn pick(legal: &[u16], rng: &mut Rng, pass_rate: f32) -> usize {
    let other: Vec<u16> =
        legal.iter().copied().filter(|&a| !is_pass(a as usize) && !is_conversion(a as usize)).collect();
    if other.is_empty() || rng.unit() < pass_rate {
        legal[rng.below(legal.len())] as usize
    } else {
        other[rng.below(other.len())] as usize
    }
}

fn fuzz(args: &[String]) {
    let games = arg(args, "--games", 2000);
    let seed = arg(args, "--seed", 1);
    let exp = arg(args, "--extra", 0) as u8;
    for players in 2..=5u8 {
        for draft in 0..NDRAFT as u8 {
            let map = if players == 2 { 1 } else { 0 };
            let (mut steps, mut moves, mut most, mut vp, mut best) = (0usize, 0usize, 0usize, 0i64, 0i16);
            let t0 = Instant::now();
            let mut legal = Vec::new();
            for g in 0..games {
                let mut rng = Rng::new((seed * 1_000_003 + g) as u64 * 40 + players as u64 * 5 + draft as u64);
                let mut st = State::new(Config { players, draft, map, exp }, &mut rng);
                let mut log: Vec<usize> = Vec::new();
                while !st.over() {
                    st.legal(&mut legal);
                    if legal.is_empty() {
                        panic!("no legal action: p{players} d{draft} g{g} step {} task {:?}", log.len(), st.top());
                    }
                    most = most.max(legal.len());
                    moves += legal.len();
                    let a = pick(&legal, &mut rng, 0.1);
                    log.push(a);
                    st.apply(a);
                    if let Err(e) = st.check() {
                        panic!("p{players} d{draft} g{g} step {} action {a}: {e}", log.len());
                    }
                    if log.len() > 5000 {
                        panic!("endless game p{players} d{draft} g{g}");
                    }
                }
                steps += log.len();
                for q in 0..st.n() {
                    vp += st.p[q].vp as i64;
                    best = best.max(st.p[q].vp);
                }
            }
            println!(
                "{players}p {:<20} {:.0} decisions/game, {:.1} legal on average, {most} at most, mean VP {:.1}, best {best}, {:.0} games/s",
                DRAFT_NAMES[draft as usize],
                steps as f64 / games as f64,
                moves as f64 / steps as f64,
                vp as f64 / (games * players as usize) as f64,
                games as f64 / t0.elapsed().as_secs_f64()
            );
        }
    }
    println!("state size {} bytes, {NACT} action ids", std::mem::size_of::<State>());
}

/// Final scores of one game; seat `i` plays with `w[seats[i]]`.
fn heuristic_game(cfg: Config, w: &[Weights], seats: &[usize], budget: usize, temp: f32, rng: &mut Rng) -> State {
    let mut st = State::new(cfg, rng);
    let mut bots: Vec<Heuristic> = w.iter().map(|w| Heuristic::new(w.clone(), budget, temp)).collect();
    let mut legal = Vec::new();
    while !st.over() {
        st.legal(&mut legal);
        let a = bots[seats[st.to_move()]].choose(&st, &legal, rng);
        st.apply(a);
    }
    st
}

/// Run `n` jobs on all cores and collect the results in order of completion.
fn parallel<T: Send>(n: usize, threads: usize, job: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::with_capacity(n));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let r = job(i);
                out.lock().unwrap().push(r);
            });
        }
    });
    out.into_inner().unwrap()
}

fn heur(args: &[String]) {
    let games = arg(args, "--games", 200);
    let budget = arg(args, "--budget", 400);
    let threads = arg(args, "--threads", 10);
    let w = vec![Weights::default()];
    for players in 2..=5u8 {
        let cfg = Config { players, draft: 3, map: (players == 2) as u8, exp: 0 };
        let t0 = Instant::now();
        let r = parallel(games, threads, |g| {
            let mut rng = Rng::new(g as u64 * 7919 + players as u64);
            let st = heuristic_game(cfg, &w, &[0; 5], budget, 0.0, &mut rng);
            let mut v: Vec<i16> = (0..players as usize).map(|q| st.p[q].vp).collect();
            v.sort_unstable();
            v
        });
        let all: f64 = r.iter().flatten().map(|&x| x as f64).sum::<f64>() / (games * players as usize) as f64;
        let win: f64 = r.iter().map(|v| *v.last().unwrap() as f64).sum::<f64>() / games as f64;
        println!(
            "{players}p: mean VP {all:.1}, winner {win:.1}, best {}, {:.1} games/s",
            r.iter().map(|v| *v.last().unwrap()).max().unwrap(),
            games as f64 / t0.elapsed().as_secs_f64()
        );
    }
}

/// Evolution strategy on the heuristic weights: in every game half of the seats
/// play with w + noise and the others with w - noise.
fn tune(args: &[String]) {
    let iters = arg(args, "--iters", 100);
    let games = arg(args, "--games", 3000);
    let budget = arg(args, "--budget", 200);
    let threads = arg(args, "--threads", 10);
    let sigma = 0.25f32;
    let mut w = Weights::default();
    let scale: Vec<f32> = w.0.iter().map(|x| x.abs().max(0.2)).collect();
    let mut mom = vec![0f32; NW];
    for it in 0..iters {
        let t0 = Instant::now();
        let r = parallel(games, threads, |g| {
            let mut rng = Rng::new((it * games + g) as u64 * 104729 + 17);
            let players = 2 + rng.below(4) as u8;
            let cfg = Config { players, draft: rng.below(NDRAFT) as u8, map: (players == 2) as u8, exp: 0 };
            let eps: Vec<f32> = (0..NW).map(|_| (0..4).map(|_| rng.unit() - 0.5).sum::<f32>() * 1.732).collect();
            let mut two = [w.clone(), w.clone()];
            for i in 0..NW {
                two[0].0[i] += sigma * scale[i] * eps[i];
                two[1].0[i] -= sigma * scale[i] * eps[i];
            }
            let flip = rng.below(2);
            let seats: Vec<usize> = (0..5).map(|i| (i + flip) % 2).collect();
            let st = heuristic_game(cfg, &two, &seats, budget, 0.3, &mut rng);
            let n = players as usize;
            let top = (0..n).map(|q| st.p[q].vp).max().unwrap();
            let (mut sum, mut cnt, mut vp) = ([0f32; 2], [0f32; 2], 0f32);
            for q in 0..n {
                let u = st.p[q].vp as f32 + if st.p[q].vp == top { 20.0 } else { 0.0 };
                sum[seats[q]] += u;
                cnt[seats[q]] += 1.0;
                vp += st.p[q].vp as f32 / n as f32;
            }
            (sum[0] / cnt[0] - sum[1] / cnt[1], eps, vp)
        });
        let mut grad = vec![0f32; NW];
        let mut vp = 0.0;
        for (m, eps, v) in &r {
            for i in 0..NW {
                grad[i] += m * eps[i] / games as f32;
            }
            vp += v / games as f32;
        }
        let lr = 0.02 * (1.0 - 0.7 * it as f32 / iters as f32);
        for i in 0..NW {
            mom[i] = 0.7 * mom[i] + grad[i];
            w.0[i] += lr * scale[i] * mom[i];
        }
        if it % 5 == 4 || it == 0 {
            println!("iter {it}: mean VP {vp:.1} ({:.1}s)", t0.elapsed().as_secs_f64());
            println!("  {:?}", w.0.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>());
        }
    }
}

/// First training data: games between heuristic players, with their move
/// values turned into a policy.
fn gen(args: &[String]) {
    let games = arg(args, "--games", 1000);
    let seed = arg(args, "--seed", 1);
    let threads = arg(args, "--threads", 10);
    let budget = arg(args, "--budget", 400);
    let files = arg(args, "--files", 1);
    let out = text(args, "--out", "boot");
    for f in 0..files {
        let t0 = Instant::now();
        let recs = parallel(games, threads, |g| {
            let mut rng = Rng::new(((seed + f) * 10_000_019 + g) as u64);
            let cfg = random_config(&mut rng, 0.0);
            let setup = Setup::random(cfg, &mut rng);
            let mut st = State::from_setup(&setup);
            let temp = [0.0, 0.3, 0.7, 1.2][rng.below(4)];
            let mut bot = Heuristic::new(Weights::default(), budget, temp);
            let mut legal = Vec::new();
            let (mut actions, mut list) = (Vec::new(), Vec::new());
            while !st.over() {
                st.legal(&mut legal);
                let mut a = 0;
                if legal.len() > 1 {
                    let v = bot.values(&st, &legal);
                    let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let p: Vec<f32> = v.iter().map(|x| ((x - top) / 0.5).exp()).collect();
                    let sum: f32 = p.iter().sum();
                    list.push(Rec {
                        step: actions.len() as u16,
                        flags: FULL,
                        value: [0.0; 15],
                        policy: legal.iter().zip(&p).map(|(&a, x)| (a, x / sum)).filter(|x| x.1 > 1e-3).collect(),
                        looks: vec![],
                    });
                    let mut best = f32::NEG_INFINITY;
                    for (i, x) in v.iter().enumerate() {
                        let x = x + temp * rng.gumbel();
                        if x > best {
                            best = x;
                            a = i;
                        }
                    }
                }
                actions.push(legal[a]);
                st.apply(legal[a] as usize);
            }
            GameRec { setup, actions, recs: list, vp: (0..st.n()).map(|q| st.p[q].vp).collect() }
        });
        let path = format!("{out}_{:04}.aog", seed + f);
        let mut w = Writer::create(&path).unwrap();
        for r in &recs {
            w.push(r).unwrap();
        }
        w.finish().unwrap();
        let d: usize = recs.iter().map(|r| r.recs.len()).sum();
        println!("{path}: {games} games, {d} decisions, {:.0} games/s", games as f64 / t0.elapsed().as_secs_f64());
    }
}

fn real(args: &[String], name: &str, default: f32) -> f32 {
    text(args, name, "").parse().unwrap_or(default)
}

fn selfplay_cmd(args: &[String]) {
    let usual = Params::default();
    let c_scale = real(args, "--c-scale", usual.c_scale);
    let doubt = real(args, "--doubt", usual.doubt);
    let sure = real(args, "--sure", 2.0);
    let p = |sims, top, noise, sure| Params { c_scale, doubt, top, sims, noise, sure, ..usual };
    let plan = Plan {
        dir: text(args, "--dir", "runs/main"),
        threads: arg(args, "--threads", 8),
        lanes: arg(args, "--lanes", 3),
        // more workers on the Neural Engine
        ane: [arg(args, "--ane-threads", 0), arg(args, "--ane-lanes", 2), arg(args, "--ane-batch", 256)],
        ane_every: arg(args, "--ane-every", 300) as u64,
        batch: arg(args, "--batch", 256),
        caps: Caps {
            full: p(arg(args, "--full", 256), arg(args, "--full-top", 16), real(args, "--full-noise", 1.0), 2.0),
            fast: p(arg(args, "--fast", 12), arg(args, "--fast-top", 5), real(args, "--fast-noise", 0.0), sure),
            full_rate: real(args, "--full-rate", 0.13),
            check: real(args, "--check", 0.1),
            minor: real(args, "--minor", 0.3),
            random_draft: real(args, "--random-draft", 0.2),
            odd: real(args, "--odd", 0.15),
            weak: real(args, "--weak", 0.0),
            eager: real(args, "--eager", 0.0),
            tries: real(args, "--try", 0.0),
            late: real(args, "--late", 0.0),
            late_from: arg(args, "--late-from", 2),
            width: arg(args, "--late-width", 6),
            renew: arg(args, "--late-renew", 1),
            looks: arg(args, "--looks", 0),
            taught: arg(args, "--taught", 0) as u32,
            light: real(args, "--light", 0.0),
        },
        extra: real(args, "--extra", 0.0),
        people: real(args, "--people", 0.0),
        planners: arg(args, "--planners", 5),
        file_games: arg(args, "--file-games", 256),
        games: arg(args, "--games", 0) as u64,
        seed: arg(args, "--seed", 1) as u64,
    };
    if let Err(e) = selfplay(&plan) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// "heur", "heur:2000", or "path.bin:sims:top[:c_scale[:noise[:tastes[:sure[:doubt[:plan[:tidy[:fan
/// [:eager[:amend[:aims[:stand[:from]]]]]]]]]]]]]" with tastes like "palace=5,school=-2" (imagined points)
fn agent(spec: &str, paths: &mut Vec<String>) -> Agent {
    let f: Vec<&str> = spec.split(':').collect();
    let num = |i: usize, d: usize| f.get(i).and_then(|x| x.parse().ok()).unwrap_or(d);
    if f[0] == "heur" {
        return Agent::Heur { w: Weights::default(), budget: num(1, 400), temp: 0.0 };
    }
    let model = paths.iter().position(|p| p == f[0]).unwrap_or_else(|| {
        paths.push(f[0].into());
        paths.len() - 1
    });
    let part = |i: usize, d: f32| f.get(i).and_then(|x| x.parse().ok()).unwrap_or(d);
    let usual = Params::default();
    let (c_scale, noise) = (part(3, usual.c_scale), part(4, 0.0));
    let mut tilt = Tilt::default();
    for t in f.get(5).unwrap_or(&"").split(',').filter(|t| !t.is_empty()) {
        let (name, x) = t.split_once('=').expect("a taste looks like palace=5");
        tilt[TASTES.iter().position(|n| *n == name).expect("unknown taste")] = x.parse().expect("a number of points");
    }
    Agent::Net {
        model,
        params: Params { c_scale, doubt: part(7, usual.doubt), top: num(2, 16), sims: num(1, 64), noise, tilt, sure: part(6, 2.0), plan: num(8, 0), tidy: num(9, 1) > 0, fan: num(10, 0), eager: part(11, 0.0), amend: if part(12, 0.0) > 0.0 { amend::current() } else { None }, aims: num(13, 0), stand: part(14, 1.0), plan_from: num(15, usual.plan_from), ..usual },
    }
}

/// `aoi amend NET [--dir runs/next] [--out FILE] [--files 800] [--nets <dir>/nets] [--threads 4]
/// [--gate FILE]`: what the deep searches in the newest games of a run misjudge, see amend.rs.
/// Self-play in that folder reads the file as soon as it changes, and a copy with the time in its
/// name tells later what the searches had been told. In <dir>/tries there may be games of
/// examples/force.rs as well.
fn amend_cmd(args: &[String]) {
    let dir = text(args, "--dir", "runs/next");
    let out = text(args, "--out", &format!("{dir}/amend.txt"));
    let list = |d: &str, end: &str| -> Vec<std::path::PathBuf> {
        let mut v: Vec<_> = std::fs::read_dir(d).into_iter().flatten().filter_map(|f| Some(f.ok()?.path())).collect();
        v.retain(|p| p.extension().is_some_and(|e| e == end));
        v.sort();
        v
    };
    let seconds = |t: std::time::SystemTime| t.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let told: Vec<(u64, std::sync::Arc<Amend>)> = list(&format!("{dir}/amend"), "txt")
        .iter()
        .filter_map(|p| Some((p.file_stem()?.to_str()?.parse().ok()?, Amend::read(&std::fs::read_to_string(p).ok()?).ok()?.into())))
        .collect();
    let mut files = list(&format!("{dir}/data"), "aog");
    files.drain(..files.len().saturating_sub(arg(args, "--files", 800)));
    let files: Vec<amend::Source> = files
        .iter()
        .filter_map(|p| {
            let t = seconds(p.metadata().ok()?.modified().ok()?);
            let last = told.iter().rev().find(|x| x.0 <= t);
            // a game takes some minutes: this one may have begun under the table before
            (last.is_none_or(|x| t > x.0 + 900)).then(|| amend::Source { path: p.to_str().unwrap().into(), told: last.map(|x| x.1.clone()), scale: amend::scale_at(&dir, t), at: t })
        })
        .collect();
    let net = NetWeights::read(&args[2]).unwrap_or_else(|e| panic!("{e}"));
    let gpu = Gpu::new(&net, 512, 3, 3).unwrap();
    let gate = Gate::open(&text(args, "--gate", ""), false);
    let wait = || gate.iter().for_each(|g| g.pass());
    let made = |p: &std::path::Path| p.metadata().and_then(|m| m.modified()).map_or(0, &seconds);
    // what was tried out against networks of long ago says nothing about this one
    let since = files.iter().rev().take(300).last().map_or(0, |f| made(f.path.as_ref()));
    let mut tries = list(&format!("{dir}/tries"), "aog");
    tries.retain(|p| made(p) >= since);
    let tries: Vec<String> = tries.iter().map(|p| p.to_str().unwrap().into()).collect();
    // the networks that played these games, or were in the making then
    let mut then = list(&text(args, "--nets", &format!("{dir}/nets")), "bin");
    then.sort_by_key(|p| made(p));
    if let Some(k) = files.first().and_then(|f| then.iter().rposition(|p| made(p) <= f.at)) {
        then.drain(..k);
    }
    let then: Vec<amend::Then> = then
        .iter()
        .filter_map(|p| match NetWeights::read(p.to_str().unwrap()) {
            Ok(w) => Some(amend::Then { told: w.arch.told, net: Gpu::new(&w, 512, 3, 3).unwrap(), at: made(p) }),
            Err(e) => {
                eprintln!("left out: {e}");
                None
            }
        })
        .collect();
    let (new, report) = amend::learn(&gpu, &files, &tries, arg(args, "--threads", 4), &wait, &then);
    print!("{report}");
    let put = |path: &str| std::fs::write(format!("{path}.new"), new.write()).and_then(|_| std::fs::rename(format!("{path}.new"), path));
    if out == format!("{dir}/amend.txt") {
        std::fs::create_dir_all(format!("{dir}/amend")).unwrap();
        put(&format!("{dir}/amend/{}.txt", seconds(std::time::SystemTime::now()))).unwrap();
    }
    put(&out).unwrap();
}

/// `aoi match A B`: both agents on the same setups with seats swapped. With
/// `--mini` three players meet on the small board, as two always do.
fn match_cmd(args: &[String]) {
    let mut paths = Vec::new();
    // for players with `amend`
    let lessons = text(args, "--amend", "");
    if !lessons.is_empty() {
        amend::install(Some(Amend::read(&std::fs::read_to_string(&lessons).unwrap()).unwrap()));
    }
    let a = agent(&args[2], &mut paths);
    let mut b = agent(&args[3], &mut paths);
    // `--amend-b FILE`: other lessons for the second player
    let other = text(args, "--amend-b", "");
    if !other.is_empty() {
        let table: &'static Amend = Box::leak(Box::new(Amend::read(&std::fs::read_to_string(&other).unwrap()).unwrap()));
        if let Agent::Net { params, .. } = &mut b {
            params.amend = Some(table);
        }
    }
    let setups = arg(args, "--setups", 400);
    let lone = args.iter().any(|a| a == "--lone");
    // all games at once if possible, in batches the GPU can run efficiently
    let games = setups * if lone { 3 } else { 2 };
    let threads = arg(args, "--threads", (games / 200).clamp(2, 6));
    let lanes = arg(args, "--lanes", (games / (threads * 256)).clamp(1, 2));
    // few games ask for several evaluations each, or the batches would be small
    let share = games.div_ceil(threads * lanes);
    let rows = arg(args, "--rows", (256 / share).clamp(1, 32));
    let batch = arg(args, "--batch", (share * rows).clamp(16, 256));
    let models: Vec<Gpu> = paths
        .iter()
        .map(|p| {
            let w = NetWeights::read(p).unwrap_or_else(|e| panic!("{e}"));
            if args.iter().any(|a| a == "--ane") {
                Gpu::on_ane(&w, batch.next_multiple_of(32), threads * lanes).unwrap()
            } else {
                Gpu::new(&w, batch, threads * lanes, 5).unwrap()
            }
        })
        .collect();
    let players = text(args, "--players", "2345");
    let drafts = text(args, "--drafts", "01234");
    // three players may choose the small board too
    let small = if args.iter().any(|a| a == "--mini") { 3 } else { 2 };
    // 1 with the pieces of the expansion mixed in, 2 with all of them
    let exp = arg(args, "--extra", 0) as u8;
    if let Some(i) = models.iter().position(|m| exp > 0 && m.arch.exp == 0) {
        panic!("{} does not know the expansion", paths[i]);
    }
    let mut cfgs = Vec::new();
    for d in drafts.bytes() {
        for p in players.bytes() {
            let players = p - b'0';
            cfgs.push(Config { players, draft: d - b'0', map: (players <= small) as u8, exp });
        }
    }
    // `--from GAMES.aog`: begin inside games of people
    let from = text(args, "--from", "");
    let tables = (!from.is_empty()).then(|| Tables::read(&from).unwrap_or_else(|e| panic!("{from}: {e}")));
    if let Some(t) = &tables {
        cfgs = t.kinds().map(|((players, exp), _)| Config { players, draft: 0, map: (players < 3) as u8, exp: exp as u8 }).collect();
    }
    // who asks whether to save up plays with the first network
    let asks = |a: &Agent| matches!(a, Agent::Net { params, .. } if params.aims > 0);
    let scout = (asks(&a) || asks(&b)).then(|| Gpu::new(&NetWeights::read(&paths[0]).unwrap(), 256, 3, 4).unwrap());
    let t0 = Instant::now();
    let r = versus(
        &models,
        [a, b],
        &cfgs,
        tables.as_ref(),
        setups as u64,
        if lone { Seating::Lone } else { Seating::Half },
        arg(args, "--seed", 1) as u64,
        threads,
        rows,
        // give way to a trainer that is running at the same time
        Gate::open(&text(args, "--gate", ""), args.iter().any(|a| a == "--ane")).as_ref(),
        scout.as_ref(),
    );
    if args.iter().any(|a| a == "--detail") {
        for (c, s) in r.iter().filter(|x| x.1.setups > 0) {
            println!("{{\"players\": {}, \"draft\": {}, \"extra\": {}, {}}}", c.players, c.draft, c.exp, s.json());
        }
    }
    // pool the draft modes per table size
    for p in players.bytes() {
        let s = r.iter().filter(|x| x.0.players == p - b'0').map(|x| x.1.clone()).fold(Score::default(), Score::pool);
        if s.setups > 0 {
            println!("{{\"players\": {}, {}}}", p - b'0', s.json());
        }
    }
    eprintln!("{:.0} s", t0.elapsed().as_secs_f64());
}

/// Games for `bench-cpu`: a fixed number, and a sum over all their moves that
/// shows whether two versions of the program play the same.
struct Fixed {
    games: u64,
    given: AtomicU64,
    moves: AtomicU64,
    sum: AtomicU64,
    /// Every second game with the expansion.
    exp: bool,
}

impl Source for Fixed {
    fn next(&self, rng: &mut Rng) -> Option<Job> {
        let id = self.given.fetch_add(1, Ordering::Relaxed);
        let players = 2 + (id % 4) as u8;
        let cfg = Config { players, draft: (id / 4 % 5) as u8, map: (players == 2) as u8, exp: (self.exp && id / 4 % 2 == 1) as u8 * (1 + (id / 8 % 2) as u8) };
        (id < self.games).then(|| Job { id, setup: Setup::random(cfg, rng), seats: [0; MAXP], start: None, wish: None, first: vec![] })
    }
    fn done(&self, _: Job, game: GameRec, _: &State) {
        let h = game.actions.iter().fold(1u64, |h, &a| (h ^ a as u64).wrapping_mul(0x100_0000_01b3).rotate_left(9));
        self.sum.fetch_add(h, Ordering::Relaxed);
        self.moves.fetch_add(game.actions.len() as u64, Ordering::Relaxed);
    }
}

/// Speed of everything but the network, on one thread. With `--caps 1` the
/// games are played as in self-play, with `--wide 1` everything is worked out
/// that aoi/model3.py is shown. The sum changes with any number that is shown,
/// as the answers of the stand-in depend on all of them.
fn bench_cpu(args: &[String]) {
    let (batch, lanes) = (arg(args, "--batch", 512), arg(args, "--lanes", 3));
    let wide = arg(args, "--wide", 0) > 0;
    let src = Fixed { games: arg(args, "--games", 3000) as u64, given: 0.into(), moves: 0.into(), sum: 0.into(), exp: wide };
    let p = |sims, top, noise| Params { sims, top, noise, ..Params::default() };
    let agents = [Agent::Net { model: 0, params: p(arg(args, "--sims", 16), arg(args, "--top", 6), 0.0) }];
    let (full, fast) = (p(256, 16, 1.0), Params { sure: 0.9, ..p(12, 5, 0.0) });
    let (late, width, renew) = (real(args, "--late", 0.0), arg(args, "--late-width", 6), arg(args, "--late-renew", 1));
    let caps = Caps { full, fast, full_rate: 0.13, check: 0.1, minor: 0.3, random_draft: 0.1, odd: 0.1, weak: 0.0, eager: 0.0, tries: 0.0, late, late_from: arg(args, "--late-from", 2), width, renew, looks: 0, taught: 0, light: 0.0 };
    let caps = (arg(args, "--caps", 0) > 0).then_some(caps);
    let (evals, stop) = (AtomicU64::new(0), AtomicBool::new(false));
    let net = [if wide { Gpu::dummy_wide(batch, lanes) } else { Gpu::dummy(batch, lanes) }];
    let t0 = Instant::now();
    let table = Table { agents: &agents, caps, source: &src, evals: &evals, stop: &stop, gate: None, pool: None, scouts: None, rows: arg(args, "--rows", 1) };
    worker(&table, &net, &(0..lanes).collect::<Vec<_>>(), arg(args, "--seed", 1) as u64);
    let (e, s) = (evals.load(Ordering::Relaxed), t0.elapsed().as_secs_f64());
    println!(
        "{e} evaluations, {} moves, sum {:016x}, {s:.1} s, {:.1}k/s",
        src.moves.load(Ordering::Relaxed),
        src.sum.load(Ordering::Relaxed),
        e as f64 / s / 1e3
    );
}

/// Forward speed of a network of the given size with random weights.
/// A position out of a game with random moves. In real rows most numbers are 0 and seats may be empty; the kernels leave
/// both out, so made-up rows would tell another speed.
fn position(row: &mut [u16], exp: bool, rng: &mut Rng) {
    let mut st = State::new(random_config(rng, if exp { 0.4 } else { 0.0 }), rng);
    let mut legal = Vec::new();
    for _ in 0..rng.below(300) {
        st.legal(&mut legal);
        let mut next = st.clone();
        next.apply(pick(&legal, rng, 0.05));
        if next.over() {
            break;
        }
        st = next;
    }
    st.legal(&mut legal);
    match row.len() {
        NIN => encode(&st, row),
        NROW => encode_all(&st, &legal, row),
        _ => encode_full(&st, &legal, legal.iter().copied().take(MOVES), row),
    }
}

fn bench_net(args: &[String]) {
    // with the inputs of `relate` as well
    let wide = (args.iter().any(|a| a == "--wide") || arg(args, "--acts", 0) > 0) as usize;
    let arch = Arch {
        channels: arg(args, "--c", 48) as i32,
        blocks: arg(args, "--b", 2) as i32,
        squeeze: arg(args, "--s", 8) as i32,
        width: arg(args, "--w", 768) as i32,
        layers: arg(args, "--l", 3) as i32,
        planes: (NPLANE + wide * XPLANE) as i32,
        flat: if wide > 0 { FIRST + XFLAT } else { NFLAT } as i32,
        exp: wide as i32,
        acts: arg(args, "--acts", 0) as i32,
        pool: arg(args, "--pool", 0) as i32,
        gate: arg(args, "--gate-moves", 0) as i32,
        seats: arg(args, "--seats", 0) as i32,
        seat_layers: arg(args, "--seat-layers", 2) as i32,
        told: arg(args, "--told", 0) as i32,
        rows: arg(args, "--rows", 0) as i32,
    };
    let lanes = arg(args, "--lanes", 4);
    let mut rng = Rng::new(3);
    let w: Vec<f32> = (0..arch.count()).map(|_| (rng.unit() - 0.5) * 0.05).collect();
    let net = NetWeights { arch, w };
    print!("c{} b{} s{} w{} l{} ({:.1}M):", arch.channels, arch.blocks, arch.squeeze, arch.width, arch.layers, arch.count() as f64 / 1e6);
    let ane = args.iter().any(|a| a == "--ane");
    tell_all(arch.told);
    let mut rows: Vec<Vec<u16>> = Vec::new();
    for batch in [64, 128, 256, 512] {
        let g = if ane { Gpu::on_ane(&net, batch, lanes) } else { Gpu::new(&net, batch, lanes, 1) };
        let g = match g {
            Ok(g) => g,
            Err(e) => {
                print!("  {batch}: {e}");
                continue;
            }
        };
        if rows.is_empty() {
            rows = (0..512).map(|_| vec![0; g.input(0, 0).len()]).collect();
            rows.iter_mut().for_each(|x| position(x, wide > 0, &mut rng));
        }
        for lane in 0..lanes {
            for i in 0..batch {
                g.input(lane, i).copy_from_slice(&rows[(lane * batch + i) % rows.len()]);
            }
            g.submit(lane, batch);
        }
        let mut t0 = Instant::now();
        let mut runs = 0;
        for r in 0.. {
            g.wait(r % lanes);
            g.submit(r % lanes, batch);
            if r == 2 * lanes {
                t0 = Instant::now();
                runs = 0;
            }
            runs += 1;
            if r > 3 * lanes && t0.elapsed().as_secs_f64() > 0.7 {
                break;
            }
        }
        let rate = runs as f64 * batch as f64 / t0.elapsed().as_secs_f64();
        for lane in 0..lanes {
            g.wait(lane);
        }
        print!("  {batch}: {:.0}k/s", rate / 1e3);
    }
    println!();
}

/// Games written out in full for the reference engine, one JSON object each.
fn trace(args: &[String]) {
    let mut rng = Rng::new(arg(args, "--seed", 1) as u64);
    let dir = text(args, "--out", "trace");
    std::fs::create_dir_all(&dir).unwrap();
    for g in 0..arg(args, "--games", 20) {
        let mut cfg = random_config(&mut rng, real(args, "--extra", 0.0));
        cfg.draft = (g % 5) as u8;
        let game = aoi_engine::trace::game(cfg, g % 3, &mut rng);
        std::fs::write(format!("{dir}/{g:05}.json"), game).unwrap();
    }
}

/// `aoi show FILE.. [--games N] [--from K]`: stored games in words; with
/// `--sums 1` only where the points of a player come from, on average.
fn show(args: &[String]) {
    let (from, most) = (arg(args, "--from", 0), arg(args, "--games", usize::MAX));
    let only = arg(args, "--sums", 0) == 1;
    let mut sums = std::collections::BTreeMap::<usize, (f64, std::collections::BTreeMap<String, f64>)>::new();
    let games = args[2..].iter().filter(|a| a.ends_with(".aog")).flat_map(|f| {
        aoi_engine::record::read_file(f).unwrap_or_else(|e| {
            eprintln!("{e}");
            Vec::new()
        })
    });
    for g in games.skip(from).take(most) {
        let e = sums.entry(g.vp.len()).or_default();
        if let Some(text) = aoi_engine::trace::story(&g, &mut e.1) {
            e.0 += g.vp.len() as f64;
            if !only {
                println!("{text}");
            }
        }
    }
    for (n, (seats, by)) in sums.iter().filter(|_| only) {
        println!("\n{n} players, points per player by what earned them ({:.0} games)", seats / *n as f64);
        let mut v: Vec<_> = by.iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(a.1));
        for (what, x) in v.iter().filter(|x| (x.1 / seats).abs() >= 0.05) {
            println!("  {what:32} {:6.1}", *x / seats);
        }
        println!("  {:32} {:6.1}", "sum", v.iter().map(|x| *x.1).sum::<f64>() / seats);
    }
}

/// `aoi stats FILE..`: which factions, colours and Palaces do well in stored
/// games, and where the points come from. `vs table` is the lead over the
/// average of the table; `win` is 1.0 for an average share of wins.
fn stats(args: &[String]) {
    use aoi_engine::data::{SCHOOL, UNIVERSITY};
    use aoi_engine::trace::{FACTION_IDS, TERRAIN_IDS};
    use std::collections::BTreeMap;
    let mut rows: BTreeMap<(usize, String, String), [f64; 4]> = BTreeMap::new();
    let mut parts: BTreeMap<usize, [f64; 9]> = BTreeMap::new();
    let mut skipped = 0;
    for f in args[2..].iter().filter(|a| a.ends_with(".aog")) {
        for g in aoi_engine::record::read_file(f).unwrap_or_default() {
            let mut st = State::from_setup(&g.setup);
            let mut legal = Vec::new();
            let mut fine = true;
            // round in which each player got the Palace, the first city, the first innovation
            let mut when = [[7u8; 3]; MAXP];
            for &a in &g.actions {
                fine = !st.over() && {
                    st.legal(&mut legal);
                    // games that begin in one of people hold what these did in between, see `State::patch`
                    a >= PATCH as u16 || legal.contains(&a)
                };
                if !fine {
                    break;
                }
                st.apply(a as usize);
                for q in 0..st.n() {
                    let p = &st.p[q];
                    for (k, has) in [p.palace_on, p.city_count() > 0, p.n_innov > 0].into_iter().enumerate() {
                        if has && when[q][k] == 7 {
                            when[q][k] = st.round;
                        }
                    }
                }
            }
            if !fine || !st.over() {
                skipped += 1;
                continue;
            }
            let n = st.n();
            let mean = (0..n).map(|q| st.p[q].vp as f64).sum::<f64>() / n as f64;
            let top = (0..n).map(|q| st.p[q].vp).max().unwrap();
            let best = (0..n).filter(|&q| st.p[q].vp == top).count() as f64;
            for q in 0..n {
                let p = &st.p[q];
                let win = if p.vp == top { n as f64 / best } else { 0.0 };
                let mut add = |kind: &str, name: String| {
                    let e = rows.entry((n, kind.into(), name)).or_default();
                    for (e, x) in e.iter_mut().zip([1.0, p.vp as f64, p.vp as f64 - mean, win]) {
                        *e += x;
                    }
                };
                add("faction", FACTION_IDS[p.faction as usize].into());
                add("colour", TERRAIN_IDS[p.home as usize].into());
                for (k, what) in ["palace in round", "first city in round", "first innovation in round"].iter().enumerate() {
                    let r = when[q][k];
                    add(what, if r == 7 { "never".into() } else { format!("{r}") });
                }
                add("cities", format!("{}", p.city_count()));
                add("innovations", format!("{}", p.n_innov));
                add("schools", format!("{}", p.cnt[SCHOOL] + p.cnt[UNIVERSITY]));
                add("sailing", format!("{}", p.sail));
                add("terraforming", format!("{}", p.tf));
                if p.palace > 0 {
                    add("palace", format!("palace {:2}{}", p.palace, if p.palace_on { "" } else { " (not built)" }));
                }
                let e = parts.entry(n).or_default();
                let f = st.final_parts[q];
                let x = [
                    1.0,
                    p.vp as f64,
                    if p.vp == top { p.vp as f64 / best * n as f64 } else { 0.0 },
                    f[0] as f64,
                    f[1] as f64,
                    p.city_count() as f64,
                    p.n_innov as f64,
                    p.comps.count_ones() as f64,
                    p.palace_on as u8 as f64,
                ];
                e.iter_mut().zip(x).for_each(|(e, x)| *e += x);
            }
        }
    }
    if skipped > 0 {
        println!("{skipped} games do not fit the current rules and were left out");
    }
    for (n, x) in &parts {
        let m = |i: usize| x[i] / x[0];
        println!(
            "{n} players, {:.0} games: mean {:.1} VP, winner {:.1}; at the end area {:.1}, science {:.1}; cities {:.2}, innovations {:.2}, competencies {:.2}, Palace {:.0}%",
            x[0] / *n as f64, m(1), m(2), m(3), m(4), m(5), m(6), m(7), 100.0 * m(8)
        );
    }
    let all = [
        "faction",
        "colour",
        "palace",
        "palace in round",
        "first city in round",
        "first innovation in round",
        "cities",
        "innovations",
        "schools",
        "sailing",
        "terraforming",
    ];
    let wanted = text(args, "--show", "");
    for kind in all.into_iter().filter(|k| wanted.is_empty() || wanted.split(',').any(|w| w == *k)) {
        for n in parts.keys() {
            let mut v: Vec<(&String, [f64; 4])> =
                rows.iter().filter(|(k, _)| k.0 == *n && k.1 == kind).map(|(k, x)| (&k.2, *x)).collect();
            v.sort_by(|a, b| (b.1[2] / b.1[0]).total_cmp(&(a.1[2] / a.1[0])));
            println!("\n{kind}, {n} players:  games   VP   vs table   win");
            for (name, x) in v {
                println!("  {name:22} {:6.0} {:6.1} {:+6.1} {:8.2}", x[0], x[1] / x[0], x[2] / x[0], x[3] / x[0]);
            }
        }
    }
}

/// Use what games showed that this network misjudges, see amend.rs. The table
/// lies beside it, as for the Chrome helper; not every network has one.
fn study(net: &str) {
    let path = std::path::Path::new(net).with_extension("amend");
    let file = path.display();
    let text = match std::fs::read_to_string(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return println!("no lessons beside the network ({file})"),
        x => x.map_err(|e| e.to_string()),
    };
    match text.and_then(|x| Ok((Amend::read(&x)?, x.lines().filter(|l| !l.starts_with('#')).count()))) {
        Ok((a, n)) => {
            amend::install(Some(a));
            println!("{n} lessons from {file}");
        }
        Err(e) => eprintln!("cannot read {file}: {e}"),
    }
}

/// `aoi serve --net models/aoi.bin`: play against the AI in the browser.
fn serve(args: &[String]) {
    use aoi_engine::serve::{Effort, Server};
    let net = text(args, "--net", "");
    let mut neural = !args.iter().any(|a| a == "--gpu");
    let mut cpu = None;
    let gpu = (!net.is_empty()).then(|| {
        let w = NetWeights::read(&net).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
        // The small batches of a single search come back sooner from the
        // Neural Engine than from the GPU, and training can go on meanwhile.
        if args.iter().any(|a| a == "--cpu") {
            cpu = Some(w);
            return None;
        }
        if neural {
            match Gpu::on_ane(&w, arg(args, "--batch", 64).next_multiple_of(32), arg(args, "--lanes", 2)) {
                Ok(g) => return Some(g),
                Err(e) => eprintln!("using the GPU: {e}"),
            }
            neural = false;
        }
        match Gpu::new(&w, arg(args, "--batch", 128), arg(args, "--lanes", 3), 4) {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("using CPU inference: {e}");
                cpu = Some(w);
                None
            }
        }
    }).flatten();
    if !net.is_empty() {
        study(&net);
    }
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    let effort = match text(args, "--sims", "").parse() {
        Ok(n) => Effort::Sims(n),
        _ => Effort::Time(real(args, "--seconds", 5.0)),
    };
    let mut s = Server::new(gpu, effort, arg(args, "--top", 48), seed);
    s.cpu = cpu;
    s.c_scale = real(args, "--c-scale", s.c_scale);
    s.plan = arg(args, "--plan", s.plan);
    s.gate = Gate::open(&text(args, "--gate", "runs/main/gpu"), neural);
    if let Err(e) = s.run(arg(args, "--port", 8787) as u16) {
        eprintln!("cannot start the server: {e}");
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        // a network from before the expansion, made to accept it (for tests:
        // what it says about the new pieces is not learnt)
        Some("widen") => {
            let mut w = NetWeights::read(&args[2]).unwrap();
            w.arch.exp = 1;
            std::fs::write(&args[3], w.to_bytes()).unwrap();
        }
        Some("fuzz") => fuzz(&args),
        Some("heur") => heur(&args),
        Some("tune") => tune(&args),
        Some("bench-net") => bench_net(&args),
        Some("bench-cpu") => bench_cpu(&args),
        Some("gen") => gen(&args),
        Some("trace") => trace(&args),
        Some("show") => show(&args),
        Some("stats") => stats(&args),
        Some("serve") => serve(&args),
        Some("selfplay") => selfplay_cmd(&args),
        Some("match") if args.len() > 3 => match_cmd(&args),
        Some("amend") if args.len() > 2 => amend_cmd(&args),
        _ => eprintln!("usage: aoi fuzz|heur|tune|gen|trace|show|stats|selfplay|match|amend|serve|bench-net|bench-cpu [options]"),
    }
}
