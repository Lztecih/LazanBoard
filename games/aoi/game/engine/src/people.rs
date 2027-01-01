//! Games of real tables as beginnings of self-play. Somewhere in a game that
//! people played on Board Game Arena the engine takes over all seats and plays
//! on to the end. What people did is not taught as good: such games show what
//! the positions are worth that people reach and that nobody finds who only
//! ever meets himself. On 2026-12-30 the network expected 4 points less for
//! four players than people made from there on, and was right about its own games.
//!
//! The games come from `bin/aoi-logs.rs`, which plays the logs of real tables
//! again (`python -m aoi.logs`). Openings alone can also be written by hand (`read`), a line for a table:
//! id;rounds;final;books;innovations;competencies;palaces;displays;factions;bonus;draft;placement
//! with the names of BGA for the tiles and those of `trace::describe` for the choices, in their
//! order. What follows (points and the like) is not read.

use crate::record::{read_file, GameRec};
use crate::rng::Rng;
use crate::state::*;
use crate::trace::{describe, BOOK_IDS, FACTION_IDS, FINAL_IDS, TERRAIN_IDS};

/// Games of people and where in them somebody else may take over.
pub struct Tables {
    games: Vec<Beginning>,
    /// Tables of the same kind: players, expansion or not, and which they are.
    kinds: Vec<((u8, bool), Vec<usize>)>,
}

struct Beginning {
    game: GameRec,
    /// Numbers of the choices to take over at, for the setup and each of the rounds 1 to 5.
    cuts: Vec<Vec<u16>>,
}

impl Beginning {
    fn new(game: GameRec) -> Beginning {
        let mut st = State::from_setup(&game.setup);
        let (mut legal, mut cuts) = (vec![], vec![vec![]; 6]);
        for (i, &a) in game.actions.iter().enumerate() {
            let r = st.round as usize;
            // conversions that wait for the end of a turn belong to what was played then
            if r < 6 && matches!(st.top().kind, T_DRAFT | T_PLACE | T_MAIN) && !st.has_late() {
                st.legal(&mut legal);
                if legal.len() > 1 {
                    cuts[r].push(i as u16);
                }
            }
            st.apply(a as usize);
        }
        cuts.retain(|c| !c.is_empty());
        Beginning { game, cuts }
    }
}

impl Tables {
    pub fn read(path: &str) -> std::io::Result<Tables> {
        let games: Vec<Beginning> = read_file(path)?.into_iter().map(Beginning::new).filter(|b| !b.cuts.is_empty()).collect();
        let mut kinds: Vec<((u8, bool), Vec<usize>)> = vec![];
        for (i, b) in games.iter().enumerate() {
            let kind = (b.game.setup.cfg.players, b.game.setup.cfg.exp > 0);
            match kinds.iter_mut().find(|k| k.0 == kind) {
                Some(k) => k.1.push(i),
                None => kinds.push((kind, vec![i])),
            }
        }
        Ok(Tables { games, kinds })
    }

    pub fn len(&self) -> usize {
        self.games.len()
    }

    pub fn is_empty(&self) -> bool {
        self.games.is_empty()
    }

    /// The kinds of tables there are, and how many of each.
    pub fn kinds(&self) -> impl Iterator<Item = ((u8, bool), usize)> + '_ {
        self.kinds.iter().map(|k| (k.0, k.1.len()))
    }

    /// Setup and first actions of a game. Kinds with many tables come more often, but not as much
    /// more as there are more of them.
    pub fn draw(&self, rng: &mut Rng) -> (Setup, Vec<u16>) {
        let share = |k: &((u8, bool), Vec<usize>)| (k.1.len() as f32).sqrt();
        let mut at = rng.unit() * self.kinds.iter().map(share).sum::<f32>();
        let k = self.kinds.iter().position(|k| {
            at -= share(k);
            at <= 0.0
        });
        self.draw_from(k.unwrap_or(self.kinds.len() - 1), rng)
    }

    /// The same from the tables of one kind.
    pub fn draw_from(&self, kind: usize, rng: &mut Rng) -> (Setup, Vec<u16>) {
        let k = &self.kinds[kind].1;
        let b = &self.games[k[rng.below(k.len())]];
        let c = &b.cuts[rng.below(b.cuts.len())];
        let to = c[rng.below(c.len())] as usize;
        (b.game.setup.clone(), b.game.actions[..to].to_vec())
    }
}

/// The beginning of a table, written by hand.
pub struct Opening {
    pub setup: Setup,
    /// Choices of the draft and of the first buildings, see `is_choice`.
    pub picks: Vec<u16>,
}

/// Is the decision at hand one of those an opening tells?
pub fn is_choice(st: &State) -> bool {
    matches!(st.top().kind, T_DRAFT | T_PLACE)
}

/// The tiles of a table: four players, the large map, Reverse Snake, no expansion.
pub fn setup(fields: &[&str]) -> Result<Setup, String> {
    let list = |i: usize| -> Result<Vec<&str>, String> { Ok(fields.get(i).ok_or("a part is missing")?.split(',').collect()) };
    let number = |x: &str, p: &str| x.strip_prefix(p).and_then(|x| x.parse::<u8>().ok()).ok_or(format!("unknown tile {x}"));
    let all = |i: usize, f: &dyn Fn(&str) -> Result<u8, String>| -> Result<Vec<u8>, String> { list(i)?.into_iter().map(f).collect() };
    let printed = |x: &str, p: &str| number(x, p)?.checked_sub(1).ok_or(format!("unknown tile {x}"));
    let at = |x: &str, p: &str, order: &[u8]| {
        let n = number(x, p)?;
        order.iter().position(|&y| y == n).map(|k| k as u8).ok_or(format!("unknown tile {x}"))
    };
    let find = |x: &str, v: &[&str]| v.iter().position(|y| *y == x).map(|k| k as u8).ok_or(format!("unknown name {x}"));
    let mut t = Setup::random(Config { players: 4, draft: DRAFT_REVERSE, map: 0, exp: 0 }, &mut Rng::new(1));
    let wrong = |_| "wrong number of tiles".to_string();
    t.round_tiles = all(1, &|x| printed(x, "RS"))?.try_into().map_err(wrong)?;
    t.final_tile = at(fields.get(2).ok_or("a part is missing")?, "FS", &FINAL_IDS)?;
    t.book_actions = all(3, &|x| at(x, "B", &BOOK_IDS))?.try_into().map_err(wrong)?;
    t.competencies = all(5, &|x| printed(x, "C"))?.try_into().map_err(wrong)?;
    let same = |new: Vec<u8>, old: &[u8]| if new.len() == old.len() { Ok(new) } else { Err("wrong number of tiles".to_string()) };
    t.innovations = same(all(4, &|x| printed(x, "I"))?, &t.innovations)?;
    t.palaces = same(all(6, &|x| x.parse().map_err(|_| format!("unknown palace {x}")))?, &t.palaces)?;
    t.colors = same(all(7, &|x| find(x, &TERRAIN_IDS))?, &t.colors)?;
    t.factions = same(all(8, &|x| find(x, &FACTION_IDS))?, &t.factions)?;
    t.bonus = same(all(9, &|x| x.bytes().next().and_then(|b| b.checked_sub(b'a')).ok_or(format!("unknown bonus {x}")))?, &t.bonus)?;
    Ok(t)
}

/// Every table of a file, its choices found among the legal ones.
pub fn read(text: &str) -> Result<Vec<Opening>, String> {
    text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')).map(|line| {
        let f: Vec<&str> = line.split(';').collect();
        opening(&f).map_err(|e| format!("table {}: {e}", f[0]))
    }).collect()
}

fn opening(f: &[&str]) -> Result<Opening, String> {
    let setup = setup(f)?;
    let mut st = State::from_setup(&setup);
    let (mut draft, mut place) = (f.get(10).ok_or("no draft")?.split(','), f.get(11).ok_or("no first buildings")?.split(','));
    let (mut picks, mut legal) = (vec![], vec![]);
    while st.phase == PH_DRAFT || st.round < 1 {
        st.legal(&mut legal);
        let name = match st.top().kind {
            T_DRAFT => draft.next(),
            T_PLACE => place.next(),
            // whatever else is asked is not known, and changes nothing about the rest
            _ => {
                st.apply(legal[0] as usize);
                continue;
            }
        };
        let name = name.ok_or("a choice is missing")?;
        let act = *legal.iter().find(|&&x| describe(&st, x as usize) == name).ok_or(format!("{name} is not allowed"))?;
        picks.push(act);
        st.apply(act as usize);
    }
    match (draft.next(), place.next()) {
        (None, None) => Ok(Opening { setup, picks }),
        _ => Err("choices are left over".into()),
    }
}
