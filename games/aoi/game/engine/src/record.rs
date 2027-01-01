//! Finished games on disk: the setup, every action, and what the search
//! thought at each decision. Positions are rebuilt by replaying the actions,
//! so files stay small and do not depend on the memory layout of `State`.

use crate::encode::{half, unhalf};
use crate::mcts::{Outcome, NV};
use crate::state::*;
use std::io::{self, Read, Seek, Write};

const MAGIC: u32 = 0x3147_4F41; // "AOG1"
/// The same, with games that have the expansion among them.
const MAGIC_X: u32 = 0x3247_4F41; // "AOG2"
/// With `Rec::looks` as well.
const MAGIC_L: u32 = 0x3347_4F41; // "AOG3"
/// With `Look::policy` as well.
const MAGIC_T: u32 = 0x3447_4F41; // "AOG4"

pub const FULL: u8 = 1; // policy target of a deep search present
pub const VALUED: u8 = 2; // search value present
pub const QUICK: u8 = 4; // policy target of a quick search present
/// The policy target is what a search says even where a plan was followed. In
/// older files it is the plan's move there.
pub const SEARCHED: u8 = 8;
/// Something was tried out here that the search would not have done.
pub const TRIED: u8 = 16;
/// Positions the search looked at come with it.
const LOOKS: u8 = 32;
/// Those say what to do there as well.
const TAUGHT: u8 = 64;

/// A position a search looked into beside the course of the game: the actions
/// that lead there from the decision, and the mean outcome of all simulations
/// that went through it.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub path: Vec<u16>,
    pub value: Outcome,
    /// What the search would do there, like `Rec::policy`; empty if it did not look long enough.
    pub policy: Vec<(u16, f32)>,
}

#[derive(Clone, Debug)]
pub struct Rec {
    /// Number of actions played before this decision.
    pub step: u16,
    pub flags: u8,
    /// Mean outcome at the root, in seat order.
    pub value: Outcome,
    /// (action, probability)
    pub policy: Vec<(u16, f32)>,
    pub looks: Vec<Look>,
}

#[derive(Clone, Debug)]
pub struct GameRec {
    pub setup: Setup,
    pub actions: Vec<u16>,
    pub recs: Vec<Rec>,
    pub vp: Vec<i16>,
}

struct Out(Vec<u8>);
impl Out {
    fn u8(&mut self, x: u8) {
        self.0.push(x);
    }
    fn u16(&mut self, x: u16) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn f32(&mut self, x: f32) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn list(&mut self, v: &[u8]) {
        self.u8(v.len() as u8);
        self.0.extend_from_slice(v);
    }
}

struct In<'a>(&'a [u8]);
impl In<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> Option<f32> {
        self.take(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn list(&mut self) -> Option<Vec<u8>> {
        let n = self.u8()? as usize;
        self.take(n).map(|b| b.to_vec())
    }
}

fn put_setup(o: &mut Out, s: &Setup) {
    let cfg = [s.cfg.players, s.cfg.draft, s.cfg.map, s.cfg.exp];
    // a game without the expansion looks as it always did
    o.list(&cfg[..3 + (s.cfg.exp > 0) as usize]);
    o.list(&s.round_tiles);
    o.u8(s.final_tile);
    o.list(&s.book_actions);
    o.list(&s.innovations);
    o.list(&s.competencies);
    o.list(&s.palaces);
    o.list(&s.colors);
    o.list(&s.factions);
    o.list(&s.bonus);
    o.u8(s.area_tile);
}

fn get_setup(i: &mut In) -> Option<Setup> {
    let c = i.list()?;
    Some(Setup {
        cfg: Config { players: *c.first()?, draft: *c.get(1)?, map: *c.get(2)?, exp: c.get(3).copied().unwrap_or(0) },
        round_tiles: i.list()?.try_into().ok()?,
        final_tile: i.u8()?,
        book_actions: i.list()?.try_into().ok()?,
        innovations: i.list()?,
        competencies: i.list()?.try_into().ok()?,
        palaces: i.list()?,
        colors: i.list()?,
        factions: i.list()?,
        bonus: i.list()?,
        area_tile: i.u8()?,
    })
}

impl GameRec {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = Out(Vec::with_capacity(4096));
        put_setup(&mut o, &self.setup);
        o.u16(self.actions.len() as u16);
        for &a in &self.actions {
            o.u16(a);
        }
        for &v in &self.vp {
            o.u16(v as u16);
        }
        o.u16(self.recs.len() as u16);
        for r in &self.recs {
            o.u16(r.step);
            let taught = r.looks.iter().any(|l| !l.policy.is_empty());
            o.u8(r.flags & !(LOOKS | TAUGHT) | if r.looks.is_empty() { 0 } else { LOOKS } | if taught { TAUGHT } else { 0 });
            if r.flags & VALUED != 0 {
                let n = self.vp.len();
                for part in 0..3 {
                    for q in 0..n {
                        o.f32(r.value[5 * part + q]);
                    }
                }
            }
            o.u16(r.policy.len() as u16);
            for &(a, p) in &r.policy {
                o.u16(a);
                o.u16((p * 65535.0).round() as u16);
            }
            if !r.looks.is_empty() {
                o.u8(r.looks.len() as u8);
                for l in &r.looks {
                    o.u8(l.path.len() as u8);
                    l.path.iter().for_each(|&a| o.u16(a));
                    for part in 0..3 {
                        (0..self.vp.len()).for_each(|q| o.u16(half(l.value[5 * part + q])));
                    }
                    if taught {
                        o.u8(l.policy.len() as u8);
                        for &(a, p) in &l.policy {
                            o.u16(a);
                            o.u16((p * 65535.0).round() as u16);
                        }
                    }
                }
            }
        }
        let mut b = (o.0.len() as u32).to_le_bytes().to_vec();
        b.extend_from_slice(&o.0);
        b
    }

    fn from_bytes(b: &[u8]) -> Option<GameRec> {
        let mut i = In(b);
        let setup = get_setup(&mut i)?;
        let n = setup.cfg.players as usize;
        if !(2..=5).contains(&n) {
            return None;
        }
        let k = i.u16()? as usize;
        let actions = (0..k).map(|_| i.u16()).collect::<Option<Vec<_>>>()?;
        let vp = (0..n).map(|_| i.u16().map(|x| x as i16)).collect::<Option<Vec<_>>>()?;
        let k = i.u16()? as usize;
        let mut recs = Vec::with_capacity(k);
        for _ in 0..k {
            let step = i.u16()?;
            let flags = i.u8()?;
            let mut value = [0.0; NV];
            if flags & VALUED != 0 {
                for part in 0..3 {
                    for q in 0..n {
                        value[5 * part + q] = i.f32()?;
                    }
                }
            }
            let m = i.u16()? as usize;
            let policy = (0..m)
                .map(|_| Some((i.u16()?, i.u16()? as f32 / 65535.0)))
                .collect::<Option<Vec<_>>>()?;
            let mut looks = Vec::new();
            for _ in 0..if flags & LOOKS != 0 { i.u8()? } else { 0 } {
                let k = i.u8()?;
                let path = (0..k).map(|_| i.u16()).collect::<Option<Vec<_>>>()?;
                let mut value = [0.0; NV];
                for part in 0..3 {
                    for q in 0..n {
                        value[5 * part + q] = unhalf(i.u16()?);
                    }
                }
                let k = if flags & TAUGHT != 0 { i.u8()? } else { 0 };
                let policy = (0..k).map(|_| Some((i.u16()?, i.u16()? as f32 / 65535.0))).collect::<Option<_>>()?;
                looks.push(Look { path, value, policy });
            }
            recs.push(Rec { step, flags: flags & !(LOOKS | TAUGHT), value, policy, looks });
        }
        Some(GameRec { setup, actions, recs, vp })
    }
}

/// Append-only file of games.
pub struct Writer {
    f: io::BufWriter<std::fs::File>,
    exp: bool,
    looks: bool,
    taught: bool,
}

impl Writer {
    pub fn create(path: &str) -> io::Result<Writer> {
        let mut f = io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(&MAGIC.to_le_bytes())?;
        Ok(Writer { f, exp: false, looks: false, taught: false })
    }

    pub fn push(&mut self, g: &GameRec) -> io::Result<()> {
        self.exp |= g.setup.cfg.exp > 0;
        self.looks |= g.recs.iter().any(|r| !r.looks.is_empty());
        self.taught |= g.recs.iter().flat_map(|r| &r.looks).any(|l| !l.policy.is_empty());
        self.f.write_all(&g.to_bytes())
    }

    pub fn finish(mut self) -> io::Result<()> {
        if self.exp || self.looks {
            // programs that do not know the expansion must not read these games
            self.f.seek(io::SeekFrom::Start(0))?;
            let kind = match (self.taught, self.looks) {
                (true, _) => MAGIC_T,
                (_, true) => MAGIC_L,
                _ => MAGIC_X,
            };
            self.f.write_all(&kind.to_le_bytes())?;
        }
        self.f.flush()
    }
}

impl GameRec {
    /// Where the actions lead, if today's rules allow them.
    pub fn end(&self) -> Option<State> {
        let mut st = State::from_setup(&self.setup);
        let mut legal = vec![];
        for &a in &self.actions {
            st.legal(&mut legal);
            if st.over() || a < PATCH as u16 && !legal.contains(&a) {
                return None;
            }
            st.apply(a as usize);
        }
        Some(st)
    }

    /// Can it be played by today's rules, with this end? Games recorded before
    /// a rule was corrected may hold what is not possible any more: the
    /// trainer turns those down, `examples/sift.rs` takes them out of files.
    pub fn sound(&self) -> bool {
        self.end().is_some_and(|st| st.over() && (0..st.n()).all(|q| st.p[q].vp == self.vp[q]))
    }
}

/// A game that was under way when self-play had to end, to go on with.
#[derive(Clone, Debug)]
pub struct Paused {
    /// What has been played and noted so far; the points are not known yet.
    pub game: GameRec,
    pub light: bool,
    /// What its players are like, see `Game::quirks` in play.rs.
    pub quirks: Vec<f32>,
}

const MAGIC_P: u32 = 0x5047_4F41; // "AOGP"

pub fn write_paused(path: &str, games: &[Paused]) -> io::Result<()> {
    let mut f = io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&MAGIC_P.to_le_bytes())?;
    for p in games {
        f.write_all(&p.game.to_bytes())?;
        let mut o = Out(vec![]);
        o.u8(p.light as u8);
        o.u16(p.quirks.len() as u16);
        p.quirks.iter().for_each(|&x| o.f32(x));
        f.write_all(&o.0)?;
    }
    f.flush()
}

pub fn read_paused(path: &str) -> io::Result<Vec<Paused>> {
    let b = std::fs::read(path)?;
    let mut i = In(&b);
    let mut out = vec![];
    let mut read = || {
        (i.u32()? == MAGIC_P).then_some(())?;
        while !i.0.is_empty() {
            let n = i.u32()? as usize;
            let game = GameRec::from_bytes(i.take(n)?)?;
            let light = i.u8()? > 0;
            let quirks = (0..i.u16()?).map(|_| i.f32()).collect::<Option<_>>()?;
            out.push(Paused { game, light, quirks });
        }
        Some(())
    };
    read().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: damaged")))?;
    Ok(out)
}

pub fn read_file(path: &str) -> io::Result<Vec<GameRec>> {
    let mut b = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut b)?;
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, format!("{path}: {m}"));
    if b.len() < 4 || ![MAGIC, MAGIC_X, MAGIC_L, MAGIC_T].contains(&u32::from_le_bytes(b[..4].try_into().unwrap())) {
        return Err(bad("not a game file"));
    }
    let mut at = 4;
    let mut out = Vec::new();
    while at + 4 <= b.len() {
        let n = u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        if at + n > b.len() {
            return Err(bad("truncated"));
        }
        out.push(GameRec::from_bytes(&b[at..at + n]).ok_or_else(|| bad("damaged game"))?);
        at += n;
    }
    Ok(out)
}
