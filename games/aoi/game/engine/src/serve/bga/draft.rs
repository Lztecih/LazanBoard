//! Standard draft. BGA can hide the bonuses bundled with unclaimed displays.
//! Average a balanced set of complete, legal deals without showing a sampled
//! deal to the user. Never assume a hidden bonus for an already chosen display.
use super::*;

#[derive(Default)]
pub(super) struct Hidden {
    positions: Vec<usize>,
    pool: Vec<u8>,
}

impl Hidden {
    pub(super) fn read(q: &mut Query) -> Result<Self, String> {
        if number(q, "unknown_bonus", Some(0), 1)? == 0 {
            return Ok(Self::default());
        }
        if q.get("draft").map(String::as_str) != Some("0") || q.get("state.phase").is_some_and(|p| p != "draft") {
            return Err("hidden bonuses are only supported in a Standard draft".into());
        }
        let mut tiles: Vec<_> = q
            .get("bonus")
            .ok_or("missing bonus")?
            .split(',')
            .map(|s| s.trim().to_owned())
            .collect();
        if tiles.len() != 10 || tiles[7..].iter().any(|s| s == "?") {
            return Err("expected seven display slots and three known spare bonuses".into());
        }
        let positions: Vec<_> = (0..7).filter(|&i| tiles[i] == "?").collect();
        let kinds = if number(q, "expansion", Some(0), 2)? > 0 { XBONUS } else { NBONUS };
        let mut pool: Vec<_> = (0..kinds)
            .filter(|&i| !tiles.contains(&bonus_id(i).to_string()))
            .map(|i| i as u8)
            .collect();
        // the expansion has three more than a table needs
        if pool.len() != positions.len() + kinds - NBONUS {
            return Err("invalid or duplicate bonus".into());
        }
        // Stratify across displays using a fixed shuffle, independent of the
        // previous table or any browser identity.
        Rng::new(0x414f49).shuffle(&mut pool);
        for (&i, &b) in positions.iter().zip(&pool) {
            tiles[i] = bonus_id(b as usize).to_string();
        }
        q.insert("bonus".into(), tiles.join(","));
        Ok(Self { positions, pool })
    }

    pub(super) fn count(&self) -> usize {
        self.positions.len()
    }

    pub(super) fn deals(&self) -> usize {
        self.pool.len()
    }

    pub(super) fn redact(&self, s: &mut Setup, st: &State) -> Result<(), String> {
        for &i in &self.positions {
            if st.phase != PH_DRAFT || st.colors & (1 << s.colors[i]) == 0 {
                return Err("missing bonus on a chosen display".into());
            }
            s.bonus[i] = NONE;
        }
        Ok(())
    }

    /// `st` with the hidden bonuses dealt out in the `r`th way.
    fn deal(&self, setup: &Setup, st: &State, r: usize) -> State {
        let mut position = st.clone();
        for (k, &i) in self.positions.iter().enumerate() {
            position.set_bonus[setup.colors[i] as usize] = self.pool[(k + r) % self.pool.len()];
        }
        position
    }

    /// Search all deals, then play the best few actions on for about so many
    /// `seconds`, if there are any.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn estimate(
        &self,
        server: &Server,
        cpu: Option<&Weights>,
        setup: &Setup,
        st: &State,
        legal: &[u16],
        sims: usize,
        seconds: f32,
        progress: &mut Progress,
    ) -> Result<(String, u16), String> {
        // as many deals as there are tiles: each lies on every display once
        let n = self.pool.len();
        // At least one visit per candidate on every sampled deal.
        let params = Params {
            sims: sims.div_ceil(n).max(legal.len()),
            top: legal.len(),
            c_scale: server.c_scale,
            amend: amend::current(),
            ..Params::default()
        };
        // Interleave all hidden deals. Even an early preview averages the
        // entire balanced sample instead of disclosing one arbitrary deal.
        let mut trees = Vec::with_capacity(n);
        for r in 0..n {
            let mut position = self.deal(setup, st, r);
            let mut rng = Rng::new(2457);
            hide(&mut position, &mut rng);
            let mut tree = Search::new(position, params);
            tree.nodes[0].edges.retain(|e| legal.contains(&e.act));
            trees.push((tree, rng));
        }
        loop {
            let mut advanced = false;
            for (tree, rng) in &mut trees {
                if tree.done() >= params.sims {
                    continue;
                }
                let cap = if tree.done() == 0 { (10 / n).max(1) } else { usize::MAX };
                advanced |= if let Some(weights) = cpu {
                    cpu::step(weights, tree, rng, cap)
                } else {
                    limited_step(server.gpu.as_ref().ok_or("no network loaded")?, tree, 4, rng, cap)
                };
            }
            let hurry = server.hurry.is_some_and(|f| f()) && trees.iter().all(|(t, _)| t.done() > 0);
            if !advanced || hurry || trees.iter().all(|(t, _)| t.done() >= params.sims) {
                break;
            }
            if progress.due(trees.iter().all(|(t, _)| t.done() > 0)) {
                let (preview, id) = average(&mut trees, params, st, legal)?.told(st, &[]);
                progress.report(&preview, &[step_json(st, id)])?;
            }
        }
        let found = average(&mut trees, params, st, legal)?;
        let best = found.list[0].worth;
        let close = found.list.iter().filter(|c| !c.incomplete && c.worth > best - BEHIND);
        let close: Vec<(u16, f32)> = close.take(OPENING_TRIED).map(|c| (c.id, c.worth)).collect();
        let (told, id) = found.told(st, &[]);
        if seconds <= 0.0 || cpu.is_some() || close.len() < 2 || close[0].0 != id {
            return Ok((told, id));
        }
        progress.report(&told, &[step_json(st, id)])?;
        let tried = server.weigh(&|k| self.deal(setup, st, k % n), &close, onward::DRAFT, OPENING_LONGER * seconds, 2457);
        Ok(found.told(st, &tried))
    }
}

/// What the searches of all deals say together.
struct Average {
    /// Best first.
    list: Vec<Candidate>,
    value: Outcome,
    visits: u32,
}

fn average(trees: &mut [(Search, Rng)], params: Params, st: &State, legal: &[u16]) -> Result<Average, String> {
    let weight = 1. / trees.len() as f32;
    let mut results: Vec<_> = legal
        .iter()
        .map(|&id| Candidate {
            id,
            ..Candidate::default()
        })
        .collect();
    let mut value = [0.; NV];
    let mut visits = 0;
    for (tree, _) in trees {
        let pi = tree.target().to_vec();
        for (v, y) in value.iter_mut().zip(tree.value()) {
            *v += weight * y;
        }
        visits += tree.root().visits;
        let edges = &tree.root().edges;
        let top = edges.iter().map(|e| e.logit).fold(f32::NEG_INFINITY, f32::max);
        let scale: f32 = edges.iter().map(|e| (e.logit - top).exp()).sum();
        for (i, (edge, p)) in edges.iter().zip(pi).enumerate() {
            let out = results
                .iter_mut()
                .find(|c| c.id == edge.act)
                .ok_or("invalid draft candidate")?;
            out.p += weight * p;
            out.more += weight * tree.amended(i);
            out.prior += weight * (edge.logit - top).exp() / scale;
            if let Some(child) = tree.nodes.get(edge.child as usize).filter(|c| c.visits > 0) {
                out.visits += child.visits;
                for (v, y) in out.value.iter_mut().zip(child.mean()) {
                    *v += weight * y;
                }
            } else {
                out.incomplete = true;
            }
        }
    }
    for c in &mut results {
        c.worth = params.util.of(&c.value, st.n())[st.to_move()] / PER_POINT + c.more;
    }
    results.sort_by(|a, b| b.p.total_cmp(&a.p));
    Ok(Average { list: results, value, visits })
}

impl Average {
    /// As JSON, and the best action; those `tried` were played on, best first.
    fn told(&self, st: &State, tried: &[Tried]) -> (String, u16) {
        let mut order: Vec<&Candidate> = self.list.iter().collect();
        for x in tried.iter().rev() {
            if let Some(i) = order.iter().position(|c| c.id == x.act) {
                order[..=i].rotate_right(1);
            }
        }
        // those played on are measured from the best of the searches
        let worth = |c: &Candidate| tried.iter().find(|x| x.act == c.id).map_or(c.worth, |x| self.list[0].worth + x.better);
        let (first, top) = (order[0], worth(order[0]));
        let actions: Vec<String> = order
            .iter()
            .map(|&c| {
                let name = describe(st, c.id as usize);
                let loss = if c.incomplete || first.incomplete {
                    "null".into()
                } else {
                    format!("{:.2}", (top - worth(c)).max(0.))
                };
                let value = if c.incomplete {
                    "null".into()
                } else {
                    Server::outcome(&c.value, st.n())
                };
                format!(
                    "{{\"id\":{},\"name\":\"{name}\",\"p\":{:.4},\"prior\":{:.4},\
                         \"visits\":{},\"loss\":{loss},\"value\":{value}}}",
                    c.id, c.p, c.prior, c.visits
                )
            })
            .collect();
        (
            format!(
                "{{\"visits\":{},\"value\":{},\"best\":{},\"actions\":[{}]{}}}",
                self.visits,
                Server::outcome(&self.value, st.n()),
                first.id,
                actions.join(","),
                Server::played_on(tried)
            ),
            first.id,
        )
    }
}

#[derive(Default)]
struct Candidate {
    incomplete: bool,
    id: u16,
    p: f32,
    prior: f32,
    /// By how many points it is better than the searches say.
    more: f32,
    /// To the player to move, in points.
    worth: f32,
    visits: u32,
    value: Outcome,
}
