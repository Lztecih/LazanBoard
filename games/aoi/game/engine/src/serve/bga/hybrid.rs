//! The FP32 policy root and the six-round benchmark profile are separate
//! from the optional accelerated MCTS. Hidden Standard drafts use sampling.
use super::*;
use crate::encode::{encode, half, policy_index, NIN};
use crate::terminal_hybrid::{choose_width, ranked, Choice};
use std::time::Duration;

fn infer(net: &Weights, st: &State) -> Vec<f32> {
    let mut x = vec![0; NIN];
    encode(st, &mut x);
    cpu::forward_precise(net, &x, true)
}

/// Supply only the first evaluation of a fresh tree. Interior evaluations keep
/// using the accelerated 110M model and the original search budget.
pub(super) fn seed_root(net: &Weights, tree: &mut Search, rng: &mut Rng) -> Result<(), String> {
    if tree.wave(1, 1, rng) != [0] {
        return Err("expected a fresh Go search root".into());
    }
    let mut x = vec![0; NIN];
    tree.write_input(0, &mut x);
    let row: Vec<_> = cpu::forward_precise(net, &x, true)
        .into_iter()
        .map(half)
        .collect();
    tree.land(std::iter::once(row.as_slice()));
    Ok(())
}

fn response(st: &State, id: u16, visits: usize, plan: Option<&Choice>, fallback: bool) -> String {
    let col = policy_index(id as usize);
    let mut out = format!(
        r#"{{"best":{id},"column":{col},"visits":{visits},"actions":[{{"id":{id},"name":"{}"}}]"#,
        escape(&describe(st, id as usize))
    );
    if let Some(c) = plan {
        let _ = write!(
            out,
            r#","plan":{{"vp":{},"scores":{:?},"width":{},"greedy":{},"evals":{},"projections":["#,
            c.vp, c.scores, c.width, c.greedy, c.evals
        );
        for (i, (action, scores, [area, science, leftover])) in c.projections.iter().enumerate() {
            let _ = write!(
                out,
                r#"{}{{"id":{action},"column":{},"name":"{}","scores":{scores:?},"area":{area},"science":{science},"leftover":{leftover}}}"#,
                if i == 0 { "" } else { "," },
                policy_index(*action as usize),
                escape(&describe(st, *action as usize))
            );
        }
        out.push_str("]}");
    } else if fallback {
        out.push_str(r#","fallback":"go""#);
    }
    out.push('}');
    out
}

pub(super) fn recommend(
    net: &Weights,
    st: &State,
    legal: &[u16],
    limit: usize,
    width: usize,
    seconds: usize,
    hurry: Option<fn() -> bool>,
    progress: &mut Progress,
) -> Result<(String, Vec<String>), String> {
    let start = Instant::now();
    let deadline = Duration::from_secs(if seconds == 0 { 5 } else { seconds as u64 });
    let logits = infer(net, st);
    let greedy = *ranked(st, legal, &logits)
        .first()
        .ok_or("invalid Go root")?;
    let preview = [step_json(st, greedy)];
    let want_plan = st.round == 6 && st.top().kind == T_MAIN;
    if progress.due(true) {
        progress.report(&response(st, greedy, 1, None, false), &preview)?;
    }
    let mut sent = Ok(());
    let evals = std::cell::Cell::new(1);
    let plan = if want_plan {
        choose_width(
            st,
            legal,
            &logits,
            width,
            |x| {
                let out = cpu::forward_precise(net, x, false);
                evals.set(evals.get() + x.len() / NIN);
                out
            },
            || {
                if hurry.is_some_and(|f| f()) || start.elapsed() >= deadline {
                    return true;
                }
                if progress.due(true) {
                    sent =
                        progress.report(&response(st, greedy, evals.get(), None, false), &preview);
                }
                sent.is_err()
            },
        )
    } else {
        None
    };
    sent?;
    let best = plan.as_ref().map_or(greedy, |c| c.id);
    let analysis = response(
        st,
        best,
        evals.get(),
        plan.as_ref(),
        want_plan && plan.is_none(),
    );
    // The forecast uses the base continuation. Only show the part of that
    // line the same player can execute now. Re-evaluate on the next request.
    let mut steps = Vec::new();
    let mut next = st.clone();
    let mut choices = Vec::new();
    for i in 0..limit {
        let id = if i == 0 {
            best
        } else {
            if hurry.is_some_and(|f| f()) || start.elapsed() >= deadline {
                break;
            }
            next.legal(&mut choices);
            if let Some(c) = &plan {
                let Some(&a) = c.line.get(i).filter(|a| choices.contains(a)) else {
                    break;
                };
                a
            } else if choices.len() == 1 {
                choices[0]
            } else {
                let values = infer(net, &next);
                let Some(a) = ranked(&next, &choices, &values).first().copied() else {
                    break;
                };
                a
            }
        };
        steps.push(step_json(&next, id));
        if i + 1 == limit {
            break;
        }
        let name = describe(&next, id as usize);
        next.apply(id as usize);
        if next.over()
            || next.to_move() != st.to_move()
            || next.round != st.round
            || next.phase != st.phase
            || (next.top().kind == T_MAIN
                && !name.starts_with("convert ")
                && !name.starts_with("river city ")
                && name != "special psychics")
        {
            break;
        }
    }
    Ok((analysis, steps))
}
