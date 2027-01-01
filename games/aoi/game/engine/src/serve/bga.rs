//! Stateless positions over a private pipe. The caller sends a complete setup
//! and either an explicit history (empty at the first pick) or a snapshot.
//! No previous tab or table contributes information to a new request.

use super::*;
use crate::net::Weights;
pub(crate) mod cpu;
#[cfg(test)]
mod cpu_parity;
mod draft;
mod hybrid;

const MAX_HISTORY: usize = 4096;

/// Courses through the last round to try at once.
const PLAN: usize = 64;
/// The best move so far is on the page all the time, so a close choice may take
/// this many times as long as asked for.
const PATIENCE: f32 = 3.0;

fn parse(line: &str) -> Result<Query, String> {
    if !line.is_ascii() || line.len() > 512 * 1024 {
        return Err("expected a URL-encoded request under 512 KiB".into());
    }
    let mut q = Query::new();
    for pair in line.split('&') {
        let (k, v) = pair.split_once('=').ok_or("invalid field")?;
        let key = decode(k);
        if key.is_empty() || q.insert(key, decode(v)).is_some() {
            return Err("empty or duplicate field name".into());
        }
    }
    Ok(q)
}

fn number(q: &Query, key: &str, default: Option<usize>, max: usize) -> Result<usize, String> {
    let v = match q.get(key) {
        Some(value) => value.parse::<usize>().ok().filter(|&i| i <= max),
        None => default,
    };
    v.ok_or_else(|| format!("missing or invalid {key}"))
}

fn setup(q: &Query) -> Result<Setup, String> {
    let players = number(q, "players", None, MAXP)?;
    let side = number(q, "side", None, 1)?;
    let draft = number(q, "draft", None, NDRAFT - 1)?;
    if players == 2 && side != 1 {
        return Err("two players require the 1-3 side".into());
    }
    // The local play UI can deal unspecified tiles. For a real position
    // every public list must be present and pass read_setup's count, ID and
    // uniqueness checks before anything reaches the network.
    for key in [
        "rounds",
        "final",
        "books",
        "innovations",
        "competencies",
        "palaces",
        "displays",
        "factions",
        "bonus",
    ] {
        if !q.get(key).is_some_and(|s| s.split(',').all(|v| !v.trim().is_empty())) {
            return Err(format!("missing or incomplete {key}"));
        }
    }
    let after_draft = matches!(
        q.get("state.phase").map(String::as_str),
        Some("setup" | "income" | "action" | "science" | "over")
    );
    let mut s = read_tiles(q, &mut Rng::new(0), after_draft)?;
    if players == 2
        && s.round_tiles.contains(&NONE)
        && !q.contains_key("ghost")
        && !q.contains_key("state.neutral_levels")
    {
        return Err("missing two-player neutral levels".into());
    }
    if s.palaces.contains(&17) != (draft == DRAFT_STANDARD as usize) {
        return Err("palace 17 belongs to the Standard draft only".into());
    }
    // A hidden tile is never read, revealed or used by a prediction. MCTS
    // samples it with hide() before searching a two-player position.
    let area = number(q, "area", Some(12), 15)?;
    if area < 12 {
        return Err("area must be 12-15".into());
    }
    s.area_tile = area as u8;
    Ok(s)
}

fn action(st: &State, legal: &[u16], token: &str) -> Option<u16> {
    let name = token.trim();
    if let Ok(id) = name.parse::<u16>() {
        return legal.contains(&id).then_some(id);
    }
    legal.iter().copied().find(|&id| describe(st, id as usize) == name)
}

fn position(s: &Setup, q: &Query) -> Result<State, String> {
    let snapshot = q.contains_key("state.phase");
    let mut st = if snapshot {
        crate::state::import::snapshot(s, q)?
    } else {
        if q.keys().any(|k| k.starts_with("state.")) || !q.contains_key("history") {
            return Err("expected a complete snapshot or explicit history".into());
        }
        State::from_setup(s)
    };
    let mut legal = Vec::new();
    if let Some(history) = q.get("history").filter(|h| !h.is_empty()) {
        for (i, token) in history.split(',').enumerate() {
            if i >= MAX_HISTORY || st.over() {
                return Err(format!("unexpected action at step {}", i + 1));
            }
            st.legal(&mut legal);
            let id = action(&st, &legal, token)
                .ok_or_else(|| format!("illegal action at step {} ({})", i + 1, ask(st.top())))?;
            st.apply(id as usize);
        }
    }
    if st.n() == 2 && st.round == 6 && !q.contains_key("area") {
        return Err("missing revealed area in round 6".into());
    }
    let who = if st.over() {
        "-1".into()
    } else {
        st.to_move().to_string()
    };
    let task = if st.over() { "over" } else { ask(st.top()) };
    let check = |key: &str, value: &str| {
        if q.get(key).is_some_and(|v| v != value) {
            Err(format!("position mismatch: {key} must be {value}"))
        } else {
            Ok(())
        }
    };
    if !snapshot {
        check("who", &who)?;
        check("ask", task)?;
        check("amount", &st.top().a.to_string())?;
    }
    check("expect_who", &who)?;
    check("expect_ask", task)?;
    check("expect_round", &st.round.to_string())?;
    Ok(st)
}

fn permitted(st: &State, q: &Query) -> Result<Vec<u16>, String> {
    let mut legal = Vec::new();
    if st.over() {
        return Ok(legal);
    }
    st.legal(&mut legal);
    if let Some(allowed) = q.get("allowed") {
        // Unknown BGA alternatives are never passed to State::apply. Root
        // pruning happens before the first policy evaluation, not after ranking.
        let mut matched = [false; NACT];
        for (i, token) in allowed.split(',').enumerate() {
            if i >= NACT {
                return Err("too many allowed actions".into());
            }
            if let Some(id) = action(st, &legal, token) {
                matched[id as usize] = true;
            }
        }
        legal.retain(|&id| matched[id as usize]);
    }
    if legal.is_empty() {
        return Err("no matching legal action".into());
    }
    Ok(legal)
}

type Emit<'a> = dyn FnMut(&str) -> Result<(), String> + 'a;

/// Send only completed evaluations; never restart a search for a progress
/// tick. A short search ends immediately without a one-second delay.
struct Progress<'a> {
    header: String,
    sink: Option<&'a mut Emit<'a>>,
    previous: Option<Instant>,
}

impl Progress<'_> {
    fn due(&self, first_ready: bool) -> bool {
        self.sink.is_some() && self.previous.map_or(first_ready, |t| t.elapsed().as_secs() >= 1)
    }

    fn report(&mut self, analysis: &str, steps: &[String]) -> Result<(), String> {
        if let Some(sink) = self.sink.as_mut() {
            sink(&format!(
                "{},\"partial\":true,\"analysis\":{analysis},\"steps\":[{}]}}",
                self.header,
                steps.join(",")
            ))?;
            self.previous = Some(Instant::now());
        }
        Ok(())
    }
}

fn step_json(st: &State, id: u16) -> String {
    let t = st.top();
    let mut out = format!(
        "{{\"who\":{},\"ask\":\"{}\",\"amount\":{},\"id\":{id},\"name\":\"{}\"",
        st.to_move(),
        ask(t),
        t.a,
        describe(st, id as usize)
    );
    if let Some(p) = st.payment(id as usize) {
        let _ = write!(
            out,
            concat!(
                ",\"payment\":{{\"tools\":{},\"coins\":{},\"power\":{},\"keep_scholars\":{},\"burn\":{},",
                "\"power_tool\":{},\"power_coin\":{},\"scholar_tool\":{},\"tool_coin\":{}}}"
            ),
            p.tools, p.coins, p.power, p.keep_scholars, p.burn, p.power_tool, p.power_coin, p.scholar_tool, p.tool_coin
        );
    }
    out.push('}');
    out
}

impl Server {
    /// A URL-encoded line in, a single JSON object out. No socket is opened.
    pub fn bga(&mut self, line: &str, cpu: Option<&Weights>) -> Result<String, String> {
        self.bga_stream(line, cpu, &mut |_| Ok(()))
    }

    pub fn bga_stream<'a>(
        &mut self,
        line: &str,
        cpu: Option<&Weights>,
        emit: &'a mut Emit<'a>,
    ) -> Result<String, String> {
        self.bga_stream_with_prior(line, cpu, None, emit)
    }

    pub fn bga_stream_with_prior<'a>(
        &mut self,
        line: &str,
        cpu: Option<&Weights>,
        base: Option<&Weights>,
        emit: &'a mut Emit<'a>,
    ) -> Result<String, String> {
        let mut q = parse(line)?;
        // 4 = search, and the last round as one course (chart in serve.rs).
        // The others belong to the 110M network and compare its variants:
        // 0 = original search, 1 = Go-root search + terminal hybrid,
        // 2 = the Go greedy + terminal hybrid benchmark policy.
        // 3 = Go-root search + eight terminal continuations, opt in.
        let compatible = base.filter(|w| cpu::supports_go(w));
        let mode = number(&q, "hybrid", Some(if compatible.is_some() { 1 } else { 4 }), 4)?;
        let width = if mode == 3 { 8 } else { 4 };
        let progressive = number(&q, "progressive", Some(0), 1)? == 1;
        let hidden = draft::Hidden::read(&mut q)?;
        let sims = number(&q, "sims", Some(192), 4096)?;
        // Thinking time for the first step; `sims` is for what follows from it.
        let seconds = number(&q, "seconds", Some(0), 15)?;
        let limit = number(&q, "steps", Some(4), 8)?.max(1);
        let mut s = setup(&q)?;
        let taught = self.gpu.as_ref().map(|g| g.arch.exp).or(cpu.map(|w| w.arch.exp));
        if s.cfg.exp > 0 && sims > 0 && taught == Some(0) {
            return Err("AI รุ่นที่ติดตั้งอยู่ยังไม่เคยเรียนภาคเสริม Future & Past จึงยังแนะนำโต๊ะนี้ไม่ได้".into());
        }
        let st = position(&s, &q)?;
        hidden.redact(&mut s, &st)?;
        let legal = permitted(&st, &q)?;
        let who = if st.over() { -1 } else { st.to_move() as i32 };
        let task = if st.over() { "over" } else { ask(st.top()) };
        let revealed = st.n() == 2 && st.round == 6;
        let acts: Vec<String> = legal
            .iter()
            .map(|&id| format!("{{\"id\":{id},\"name\":\"{}\"}}", describe(&st, id as usize)))
            .collect();
        let mut response = format!(
            "{{\"setup\":{},\"state\":{},\"who\":{who},\"ask\":\"{task}\",\"amount\":{},\"legal\":[{}]",
            setup_json_with_area(&s, revealed),
            state_json(&st),
            st.top().a,
            acts.join(",")
        );
        let prior = compatible.filter(|_| (1..=3).contains(&mode) && hidden.count() == 0 && sims > 0 && !st.over());
        let direct = prior.filter(|_| mode == 2 || st.round == 6);
        let new = self.gpu.as_ref().is_some_and(|g| g.arch.acts > 0)
            || cpu.is_some_and(|net| net.arch.acts > 0);
        if (new || mode == 4 && compatible.is_some()) && sims > 0 && !st.over() {
            let profile = if hidden.count() > 0 { "draft" } else if st.round == 6 && cpu.is_none() { "course" } else { "search" };
            let model = if new { "AOI 2" } else { "110M" };
            let _ = write!(response, r#","model":"{model}","profile":"{profile}","hybrid":4"#);
            if new && !self.version.is_empty() {
                let _ = write!(response, r#","version":"{}""#, self.version);
            }
        } else if compatible.is_some() && sims > 0 && !st.over() {
            let profile = if hidden.count() > 0 { "draft" }
                else if mode == 0 { "search" }
                else if st.round == 6 && st.top().kind == T_MAIN { if width == 8 { "terminal8" } else { "terminal4" } }
                else if direct.is_some() { "go" } else { "go_search" };
            let _ = write!(response, r#","model":"110M","profile":"{profile}","hybrid":{mode}"#);
        }
        let backend = if cpu.is_some() || direct.is_some() {
            "accelerate"
        } else if self.gpu.is_some() {
            "metal"
        } else {
            "validation"
        };
        let _ = write!(response, ",\"backend\":\"{backend}\"");
        if hidden.count() > 0 {
            let samples = if sims > 0 { hidden.deals() } else { 0 };
            let _ = write!(response, ",\"estimated\":true,\"bonus_samples\":{samples}");
        }
        let mut progress = Progress {
            header: response,
            sink: progressive.then_some(emit),
            previous: None,
        };
        let mut steps = Vec::new();
        let mut analysis = "null".to_string();
        if hidden.count() > 0 {
            if sims > 0 {
                let sims = if seconds > 0 && cpu.is_none() { 4096 } else { sims };
                let (result, id) = hidden.estimate(self, cpu, &s, &st, &legal, sims, OPENING * seconds as f32, &mut progress)?;
                analysis = result;
                steps.push(step_json(&st, id));
            }
        } else if let Some(net) = direct {
            // Stateless rollouts never inherit another table's cached course.
            self.courses = Default::default();
            self.tree = None;
            (analysis, steps) = hybrid::recommend(
                net, &st, &legal, limit, width, seconds, self.hurry, &mut progress,
            )?;
        } else if sims > 0 && !st.over() {
            if self.gpu.is_none() && cpu.is_none() {
                return Err("no network loaded".into());
            }
            // What was planned for this very table is where the next plan
            // starts from. It only counts as far as it still fits.
            let same = st.round == 6 && self.setup == s;
            for c in &mut self.courses {
                *c = c.take().filter(|_| same).map(|c| Course { at: 0, left: true, ..c });
            }
            self.setup = s;
            self.aim = None;
            self.tried.clear();
            self.moves.clear();
            self.past = vec![st.clone()];
            self.allowed = if q.contains_key("allowed") { legal.clone() } else { Vec::new() };
            let mut root = st.clone();
            hide(&mut root, &mut self.rng);
            let mut tree = Search::new(root, Params { amend: amend::current(), ..Params::default() });
            permit(&self.allowed, &mut tree);
            if let Some(net) = prior {
                hybrid::seed_root(net, &mut tree, &mut self.rng)?;
            }
            self.tree = Some(tree);
            // The planner needs quick games of the network, too many for the CPU.
            self.plan = if cpu.is_some() { 0 } else { PLAN };
            let timed = seconds > 0 && cpu.is_none();
            if timed {
                analysis = self.ponder(seconds as f32, &mut progress)?;
                // The tree already knows most of what follows from its choice.
                for i in 0..limit {
                    let known = self.tree.as_ref().is_some_and(|t| t.root().ready);
                    if i > 0 && !(known && self.next_step().is_some()) {
                        self.search(Effort::Time(0.2), |_| true);
                    }
                    let id = self.analysis().1.ok_or("network returned no action")?;
                    steps.push(step_json(self.now(), id));
                    if i + 1 == limit || !self.follow_up(&st, id) {
                        break;
                    }
                }
            }
            for i in 0..if timed { 0 } else { limit } {
                // A CPU search observes the same time and stop requests as
                // the GPU. Substeps retain their small simulation budget.
                let wall = (i == 0 && new && cpu.is_some() && seconds > 0).then(Instant::now);
                let budget = if wall.is_some() {
                    (seconds * 1_000).max(sims)
                } else if i == 0 { sims } else { sims.min(48) };
                let params = Params {
                    c_scale: self.c_scale,
                    top: self.top,
                    sims: budget,
                    amend: amend::current(),
                    ..Params::default()
                };
                self.tree.as_mut().ok_or("missing search tree")?.begin(params);
                loop {
                    let tree = self.tree.as_mut().ok_or("missing search tree")?;
                    // Keep the first batch small even for a broad main action.
                    // The target budget stays unchanged for sequential halving.
                    let cap = if i == 0 && tree.done() < 8 {
                        8 - tree.done()
                    } else {
                        usize::MAX
                    };
                    let advanced = if let Some(net) = cpu {
                        cpu::step(net, tree, &mut self.rng, cap)
                    } else {
                        limited_step(
                            self.gpu.as_ref().ok_or("no network loaded")?,
                            tree,
                            1,
                            &mut self.rng,
                            cap,
                        )
                    };
                    if !advanced || (tree.root().ready && self.hurry.is_some_and(|f| f())) {
                        break;
                    }
                    if let Some(start) = wall {
                        let elapsed = start.elapsed().as_secs_f32();
                        if elapsed >= seconds as f32 && tree.root().ready {
                            break;
                        }
                        if elapsed >= 0.05 {
                            let estimate = tree.done() as f32 * seconds as f32 / elapsed;
                            tree.stretch((estimate as usize).max(tree.done() + 1).min(MOST));
                        }
                    }
                    if progress.due(i == 0 && tree.done() >= 8) && (wall.is_some() || tree.done() < budget) {
                        let (preview, choice) = self.analysis();
                        if let Some(id) = choice {
                            let mut line = steps.clone();
                            line.push(step_json(self.now(), id));
                            progress.report(if i == 0 { &preview } else { &analysis }, &line)?;
                        }
                    }
                }
                if cpu.is_none() && self.plan > 0 && self.now().round == 6 && self.next_step().is_none() {
                    if progress.due(true) {
                        let (preview, choice) = self.analysis();
                        if let Some(id) = choice {
                            let mut line = steps.clone();
                            line.push(step_json(self.now(), id));
                            progress.report(if i == 0 { &preview } else { &analysis }, &line)?;
                        }
                    }
                    self.chart(None);
                }
                let (result, choice) = self.analysis();
                if i == 0 {
                    analysis = result;
                }
                let id = choice.ok_or("network returned no action")?;
                steps.push(step_json(self.now(), id));
                if i + 1 == limit || self.hurry.is_some_and(|f| f()) || !self.follow_up(&st, id) {
                    break;
                }
                if progress.due(true) {
                    progress.report(&analysis, &steps)?;
                }
            }
        }
        let mut response = progress.header;
        let _ = write!(response, ",\"analysis\":{analysis},\"steps\":[{}]}}", steps.join(","));
        Ok(response)
    }

    /// Play action `id`, which was found for the position `st` or on the way
    /// from there. False: the turn is over, or the game.
    fn follow_up(&mut self, st: &State, id: u16) -> bool {
        let name = describe(self.now(), id as usize);
        self.act(id as usize);
        let next = self.now();
        if next.over() || next.to_move() != st.to_move() || next.phase != st.phase || next.round != st.round {
            return false;
        }
        // A sole player left in a round may get several consecutive
        // turns. Only continue to another main decision on a free action.
        next.top().kind != T_MAIN
            || name.starts_with("convert ")
            || name.starts_with("river city ")
            || name == "special psychics"
    }

    /// Think about the current position for so many seconds, with a look at
    /// what has been found about once a second, or less if somebody is waiting.
    /// In the last round the rest of the game is planned first; the search then
    /// tells what the others do.
    fn ponder(&mut self, seconds: f32, progress: &mut Progress) -> Result<String, String> {
        let begun = Instant::now();
        self.search(Effort::Sims(64), |_| true);
        self.show(progress)?;
        if self.now().round == 6 {
            self.chart(Some(PLANNING * seconds));
            self.show(progress)?;
        } else {
            self.consider(Some(AIMING * seconds));
        }
        let (st, next) = (self.now().clone(), self.next_step());
        let course = self.courses[st.to_move()].clone();
        let aim = self.aim.clone();
        let (mut sent, hurry) = (Ok(()), self.hurry);
        let left = self.time_left(seconds, begun);
        let onward = self.for_playing_on(left);
        // where a plan decides there is nothing to tell apart, and close actions
        // are better told apart by playing them on
        self.patience = if next.is_some() || onward > 0.0 { 1.0 } else { PATIENCE };
        self.search(Effort::Time(left - onward), |tree| {
            if sent.is_ok() && progress.due(true) {
                let (found, choice) = Self::findings(&st, tree, next, course.as_ref(), aim.as_ref(), &[]);
                if let Some(id) = choice {
                    sent = progress.report(&found, &[step_json(&st, id)]);
                }
            }
            sent.is_ok() && !hurry.is_some_and(|f| f())
        });
        self.patience = 1.0;
        sent?;
        self.show(progress)?;
        self.play_on(onward);
        Ok(self.analysis().0)
    }

    fn show(&mut self, progress: &mut Progress) -> Result<(), String> {
        if let (found, Some(id)) = self.analysis() {
            if progress.sink.is_some() {
                progress.report(&found, &[step_json(self.now(), id)])?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TABLE: &str = concat!(
        "players=2&side=1&draft=0&rounds=RS1,RS2,RS3,RS4,RS5,RS6&final=FS1&books=B1,B2,B3",
        "&innovations=I1,I2,I3,I4,I5,I6&competencies=C1,C2,C3,C4,C5,C6,C7,C8,C9,C10,C11,C12",
        "&palaces=1,2,3,17&displays=desert,plains,swamp,lake,forest,mountain,wasteland",
        "&factions=moles,blessed,goblins,illusionists,inventors,lizards,monks&bonus=a,b,c,d,e,f,g,h,i,j"
    );

    #[test]
    fn requests_never_carry_over_between_tables() {
        let mut engine = Server::new(None, Effort::Sims(0), 8, 3);
        let start = format!("{TABLE}&sims=0&history=&who=1&ask=draft");
        let initial = engine.bga(&start, None).unwrap();
        assert!(initial.contains("\"area_tile\":null"));
        assert!(initial.contains("\"analysis\":null,\"steps\":[]"));
        let next = format!("{TABLE}&sims=0&history=display+desert&who=0&ask=draft");
        assert!(engine.bga(&next, None).unwrap().contains("\"faction\":\"moles\""));
        assert_eq!(engine.bga(&start, None).unwrap(), initial);
        for bad in [
            start.replace("&history=", ""),
            start.replace("players=2", "players=bad"),
            start.replace("who=1", "who=0"),
            start.replace("ask=draft", "ask=main"),
            start.replace("RS5", "-"),
            start.replace("C5", "C4"),
            start.replace("B1", ""),
            start.replace("side=1", "side=0"),
            start.replace("side=1", "side=1&side=1"),
            start.replace("history=", "history=pass"),
            format!("{start}&allowed=pass"),
            format!("{start}&state.round=1"),
        ] {
            assert!(engine.bga(&bad, None).is_err(), "{bad}");
        }
    }

    #[test]
    fn root_intersects_page_actions_before_search() {
        let mut engine = Server::new(Some(Gpu::dummy(8, 1)), Effort::Sims(4), 4, 2);
        let q = format!("{TABLE}&history=&allowed=pass%2Cdisplay%20desert&sims=4");
        let reply = engine.bga(&q, None).unwrap();
        let id = A_COLOR + DESERT as usize;
        assert!(reply.contains(&format!("\"best\":{id},")));
        assert!(reply.contains(&format!("\"legal\":[{{\"id\":{id},\"name\":\"display desert\"}}]")));
        assert!(reply.contains("\"steps\":[{\"who\":1,\"ask\":\"draft\""));
    }

    #[test]
    fn standard_hidden_bonuses_are_averaged_and_never_disclosed() {
        let mut engine = Server::new(Some(Gpu::dummy(8, 1)), Effort::Sims(8), 8, 2);
        let start = TABLE.replace("a,b,c,d,e,f,g,", "?,?,?,?,?,?,?,");
        let q = format!("{start}&history=&unknown_bonus=1&sims=8");
        let result = engine.bga(&q, None).unwrap();
        assert_eq!(result.matches("\"bonus\":null").count(), 9); // displays and both unassigned seats
        assert!(result.contains("\"estimated\":true,\"bonus_samples\":7"));
        assert!(result.contains("\"steps\":[{\"who\":1,\"ask\":\"draft\""));
        assert_eq!(result, engine.bga(&q, None).unwrap());
        let next = q.replace("history=", "history=display+desert");
        assert!(engine.bga(&next, None).is_err());
        let known = next.replace("bonus=?,", "bonus=d,");
        assert!(engine.bga(&known, None).unwrap().contains("\"bonus_samples\":6"));
        assert!(engine.bga(&q.replace("h,i,j", "?,i,j"), None).is_err());
        assert!(engine.bga(&q.replace("h,i,j", "h,h,j"), None).is_err());
        assert!(engine
            .bga(&q.replace("unknown_bonus=1", "unknown_bonus=0"), None)
            .is_err());
    }

    #[test]
    fn spent_tiles_only_when_not_needed() {
        let mut q = parse(TABLE).unwrap();
        q.extend([
            ("state.phase".into(), "action".into()),
            ("state.round".into(), "3".into()),
            ("rounds".into(), "-,-,RS3,RS4,RS5,RS6".into()),
            ("displays".into(), "desert,plains".into()),
            ("factions".into(), "moles,blessed".into()),
            ("bonus".into(), "a,b,c,d,e".into()),
        ]);
        assert!(setup(&q).is_err()); // two-player neutral track needs to be known
        q.insert("ghost".into(), "4,4,4,4".into());
        let s = setup(&q).unwrap();
        assert_eq!(&s.round_tiles[..2], &[NONE, NONE]);
        assert!(setup_json_with_area(&s, false).contains("\"round_tiles\":[null,null,\"RS3\""));
        assert_eq!(s.colors.len(), 2);
        assert_eq!(s.bonus.len(), 5);
        q.insert("state.round".into(), "2".into());
        assert!(setup(&q).is_err());
    }
}
