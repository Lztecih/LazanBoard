//! Game state, legal actions and state transitions for Age of Innovation.
//!
//! The rules engine is a stack machine. Every pending choice is a `Task`; the
//! top task says who must decide and what they may choose. Applying an action
//! pops the task, changes the state, may push follow-up tasks, and then
//! `settle` resolves everything that needs no decision. Flow tasks at the
//! bottom of the stack carry the game from setup to final scoring.
//!
//! After setup the game is deterministic; the only hidden information is the
//! face-down area tile of the 2-player game.

mod future;
pub mod import;
mod mark;
mod sense;
#[cfg(test)]
mod spec_a;
#[cfg(test)]
mod spec_b;
#[cfg(test)]
mod spec_c;
use future::after_points;
pub(crate) use future::metropolis;
pub use sense::Bill;
use crate::data::*;
use crate::hex::*;
use crate::map::{map, Map};
use crate::rng::Rng;
use std::ops::RangeInclusive;

pub const MAXP: usize = 5;
pub const NONE: u8 = 255;

// ---------------------------------------------------------------- phases ----
pub const PH_DRAFT: u8 = 0;
pub const PH_SETUP: u8 = 1;
pub const PH_INCOME: u8 = 2;
pub const PH_ACTION: u8 = 3;
pub const PH_SCIENCE: u8 = 4;
pub const PH_OVER: u8 = 5;

// ------------------------------------------------------------ draft modes ----
pub const DRAFT_STANDARD: u8 = 0;
pub const DRAFT_DRAFTING: u8 = 1;
pub const DRAFT_SNAKE: u8 = 2;
pub const DRAFT_REVERSE: u8 = 3;
/// Snake over three laps with the round bonus tiles picked last. Board Game
/// Arena does not say in public which of the two snakes it plays.
pub const DRAFT_SNAKE_LAST: u8 = 4;
pub const NDRAFT: usize = 5;
pub const DRAFT_NAMES: [&str; NDRAFT] =
    ["Standard", "Drafting", "Snake draft", "Reverse Snake draft", "Snake draft (bonus last)"];

// ------------------------------------------------------------- action ids ----
// Actions aimed at a hex use one plane of 117 ids each.
pub const H_TB: usize = 0; // terraform to home terrain and build a Workshop (or place a starting Workshop)
pub const H_T: usize = 1; // terraform to home terrain, no Workshop
pub const H_TP: usize = 2; // terraform part of the way
pub const H_GUILD: usize = 3; // Workshop -> Guild
pub const H_SCHOOL: usize = 4; // Guild -> School
pub const H_PALACE: usize = 5; // Guild -> Palace
pub const H_UNIV: usize = 6; // School -> University
pub const H_PLACE: usize = 7; // place a special/neutral building; for Palace 14: found a city over this river hex
pub const H_ANNEX: usize = 8;
pub const H_DOWN: usize = 9; // School -> Guild (Palace 3)
pub const H_BRIDGE: usize = 10; // 3 planes, one per bridge direction
pub const PLANES: usize = 13;
pub const G0: usize = PLANES * N;

pub const A_SAIL: usize = G0;
pub const A_TERRA: usize = A_SAIL + 1;
pub const A_INNOV: usize = A_TERRA + 1;
pub const A_SCHOLAR: usize = A_INNOV + NINNOV; // discipline*3 + {0: 3-space, 1: 2-space, 2: return for 1}
pub const A_POWER: usize = A_SCHOLAR + 12;
pub const A_BOOK: usize = A_POWER + 6;
pub const A_SPECIAL: usize = A_BOOK + NBOOKACT;
pub const A_PASS: usize = A_SPECIAL + 16; // + round bonus tile, or +10 in the last round
pub const A_CONV: usize = A_PASS + 11;
pub const A_TUNNEL: usize = A_CONV + 13;
pub const A_FLIGHT: usize = A_TUNNEL + 1;
pub const A_SKIP: usize = A_FLIGHT + 1; // decline / stop
pub const A_YES: usize = A_SKIP + 1; // accept neighbour power / use a key
pub const A_FIRST: usize = A_YES + 1; // T_ORDER15: 0 spades first, 1 the other part first
pub const A_DISC: usize = A_FIRST + 2;
pub const A_GAIN: usize = A_DISC + 4; // gain a book of a discipline
pub const A_PAY: usize = A_GAIN + 4; // pay a book of a discipline
pub const A_CITY: usize = A_PAY + 4;
pub const A_COMP: usize = A_CITY + NCITY;
pub const A_PALACE: usize = A_COMP + NCOMP; // tile number - 1
pub const A_FACTION: usize = A_PALACE + NPALACES;
pub const A_COLOR: usize = A_FACTION + NFACTIONS;
pub const A_BONUS: usize = A_COLOR + 7;
/// Ids of the base game.
pub const NACT_BASE: usize = A_BONUS + NBONUS;
/// Passing in the last round, without a new bonus tile.
pub const A_LAST: usize = A_PASS + NBONUS;

// The pieces of the expansion follow behind all others, so that no id of the
// base game ever moves: networks, learnt tables and stored games know actions
// by them. `Block` turns a tile into its id and back.
const X_INNOV: usize = NACT_BASE;
const X_BOOK: usize = X_INNOV + XINNOV - NINNOV;
const X_SPECIAL: usize = X_BOOK + XBOOKACT - NBOOKACT;
const X_PASS: usize = X_SPECIAL + 1;
const X_COMP: usize = X_PASS + XBONUS - NBONUS;
pub const A_LIBELLA: usize = X_COMP + XCOMP - NCOMP; // the Libellas' own tile
const X_PALACE: usize = A_LIBELLA + NLIBELLA;
const X_FACTION: usize = X_PALACE + XPALACES - NPALACES;
const X_BONUS: usize = X_FACTION + XFACTIONS - NFACTIONS;
const X_CITY: usize = X_BONUS + XBONUS - NBONUS;
pub const A_FUTURE: usize = X_CITY + XCITY - NCITY; // the Futurists' income tile for a round
pub const NACT: usize = A_FUTURE + 3;
const _: () = assert!(NACT_BASE == 1688 && NACT == 1723);

/// The ids of one kind of tile or space: `n` from the base game in a row, the
/// `more` of the expansion in another.
#[derive(Clone, Copy)]
pub struct Block {
    old: usize,
    n: usize,
    new: usize,
    more: usize,
}

impl Block {
    /// The action for number `i`.
    #[inline]
    pub const fn act(self, i: usize) -> usize {
        debug_assert!(i < self.n + self.more);
        if i < self.n {
            self.old + i
        } else {
            self.new + i - self.n
        }
    }

    /// The number an action is about, if it belongs here.
    #[inline]
    pub const fn of(self, act: usize) -> Option<usize> {
        if act >= self.old && act < self.old + self.n {
            Some(act - self.old)
        } else if act >= self.new && act < self.new + self.more {
            Some(act - self.new + self.n)
        } else {
            None
        }
    }

    #[inline]
    pub const fn has(self, act: usize) -> bool {
        self.of(act).is_some()
    }
}

pub const INNOVS: Block = Block { old: A_INNOV, n: NINNOV, new: X_INNOV, more: XINNOV - NINNOV };
pub const BOOKS: Block = Block { old: A_BOOK, n: NBOOKACT, new: X_BOOK, more: XBOOKACT - NBOOKACT };
pub const SPECIALS: Block = Block { old: A_SPECIAL, n: 16, new: X_SPECIAL, more: 1 };
/// Passing for a bonus tile; not in the last round.
pub const PASSES: Block = Block { old: A_PASS, n: NBONUS, new: X_PASS, more: XBONUS - NBONUS };
pub const CITIES: Block = Block { old: A_CITY, n: NCITY, new: X_CITY, more: XCITY - NCITY };
pub const COMPS: Block = Block { old: A_COMP, n: NCOMP, new: X_COMP, more: XCOMP - NCOMP };
/// Palace tiles by their number - 1.
pub const PALACES: Block = Block { old: A_PALACE, n: NPALACES, new: X_PALACE, more: XPALACES - NPALACES };
pub const FACTIONS: Block = Block { old: A_FACTION, n: NFACTIONS, new: X_FACTION, more: XFACTIONS - NFACTIONS };
/// Bonus tiles in a draft.
pub const BONUSES: Block = Block { old: A_BONUS, n: NBONUS, new: X_BONUS, more: XBONUS - NBONUS };

/// Does the action end the player's round?
#[inline]
pub const fn is_pass(act: usize) -> bool {
    act == A_LAST || PASSES.has(act)
}

/// Is it one of the free conversions before an action?
#[inline]
pub const fn is_conversion(act: usize) -> bool {
    act >= A_CONV && act < A_CONV + NCONV
}

// special actions (A_SPECIAL + ...)
pub const S_BONUS_SPADE: usize = 0;
pub const S_BONUS_BRIDGE: usize = 1;
pub const S_BONUS_LEVEL: usize = 2;
pub const S_PAL_TOOLS: usize = 3; // Palace 1
pub const S_PAL_SPADES: usize = 4; // Palace 2
pub const S_PAL_DOWN: usize = 5; // Palace 3
pub const S_PAL_GUILD: usize = 6; // Palace 4
pub const S_PAL_LEVELS: usize = 7; // Palace 6
pub const S_PAL_BOOK: usize = 8; // Palace 13
pub const S_DEUS: usize = 9;
pub const S_PROF: usize = 10;
pub const S_COMP_POWER: usize = 11;
pub const S_PHILO: usize = 12;
pub const S_PSYCH: usize = 13;
pub const S_MOLE_BRIDGE: usize = 14;
pub const S_BONUS_CHRONO: usize = 15; // bonus tile m
pub const S_GUILDS: usize = 16; // competency C17
pub const NSPECIAL: usize = 17;
pub const SPECIAL_NAMES: [&str; NSPECIAL] = [
    "bonus: spade", "bonus: bridge", "bonus: level", "palace: 2 tools", "palace: 2 spades", "palace: School>Guild",
    "palace: free Guild", "palace: 2 levels", "palace: book+3c", "Deus Ex Machina: spade", "Professors: scholar+3VP",
    "competency: 4 power", "Philosophers: book", "Psychics: 5 power + action", "Moles: bridge for 1 tool",
    "bonus: projection", "competency: 1VP+1c per Guild",
];

// conversions (A_CONV + ...), in canonical order
pub const C_PW_SCHOLAR: usize = 0;
pub const C_PW_BOOK: usize = 1; // +discipline
pub const C_PW_TOOL: usize = 5;
pub const C_PW_COIN: usize = 6;
pub const C_SCHOLAR_TOOL: usize = 7;
pub const C_TOOL_COIN: usize = 8;
pub const C_BOOK_COIN: usize = 9; // +discipline
pub const NCONV: usize = 13;

// ---- conversions of a real table ----
/// In the actions of a game played again after a real table: what somebody
/// converted at a time when nothing of the kind is on offer here, for instance
/// after their action. `legal` never lists it, and nobody is taught it.
pub const PATCH: usize = 1 << 14;
/// Besides the conversions: a token of bowl II is given up for another.
pub const P_BURN: usize = NCONV;
/// And with Palace 14 a city over a river hex; kind and count tell the hex, see `river_code`.
pub const P_RIVER: usize = NCONV + 1;
/// Code for the city over river hex `x`, founded by `who` after their action.
pub const fn river_code(who: usize, x: usize) -> usize {
    patch_code(who, P_RIVER + x / 32, x % 32, true)
}
/// A benefit that is declined: the levels or books that could be chosen now are lost.
pub const P_DROP: usize = P_RIVER + N / 32 + 1;
pub const fn drop_code(who: usize) -> usize {
    patch_code(who, P_DROP, 0, false)
}
/// A tile and a city come with the same building: the one that waits is taken before the rest.
pub const P_SWAP: usize = P_DROP + 1;
pub const fn swap_code(who: usize) -> usize {
    patch_code(who, P_SWAP, 0, false)
}
/// Code of `count` conversions of a kind by `who`; `late`: when the turn is
/// over, before the neighbours are offered power.
pub const fn patch_code(who: usize, kind: usize, count: usize, late: bool) -> usize {
    PATCH | (late as usize) << 13 | who << 10 | kind << 5 | count
}
/// Conversions that can wait for the end of a turn.
const LATE: usize = 8;

// ------------------------------------------------------------------ tasks ----
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Task {
    pub kind: u8,
    pub who: u8,
    pub a: u8,
    pub b: u8,
    pub c: u8,
    pub d: u8,
}

pub const T_FLOW: u8 = 0; // a = stage, b = index
pub const T_DRAFT: u8 = 1; // a = pick index
pub const T_PLACE: u8 = 2; // starting building; a = 0 Workshop (Omar: or Tower), 1 University
/// a = 1 for the second action of the Psychics; b = 1 once a Lock Breaker was used this turn.
pub const T_MAIN: u8 = 3;
pub const T_ENDTURN: u8 = 4; // a = 1 when only the lowest-discipline passing score is still due
pub const T_LEECH: u8 = 5; // a = power on offer
pub const T_GAINBOOK: u8 = 6; // a = books left, b = lowest discipline allowed
pub const T_PAYBOOK: u8 = 7; // a = books left, b = lowest discipline allowed
pub const T_ADVANCE: u8 = 8; // a = levels left, each in any discipline
pub const T_ADVONE: u8 = 9; // a = levels, all in one discipline
pub const T_KEY: u8 = 10; // a = discipline, b = levels left (level 7 -> 8)
pub const T_CITY: u8 = 11; // a = 1 if the key is there already, c = hex in the new city, if its bridges count (Ponte Vecchio)
pub const T_COMP: u8 = 12;
pub const T_PALACE: u8 = 13;
pub const T_SPADES: u8 = 14; // a = free spades, b = flags, c = hex waiting for its Workshop, d = reach mode
pub const T_NEUTRAL: u8 = 15; // a = building kind
pub const T_FREEGUILD: u8 = 16; // b = 1 if it may be declined
pub const T_DOWN: u8 = 17;
pub const T_PLACEGUILD: u8 = 18; // Palace 16
/// a = 1 if land bridges are allowed, 2 for the White Bridge, b = 1 if it may be declined
pub const T_BRIDGE: u8 = 19;
/// Which part comes first? a = 0: Palace 15, spades or bridges; 1: setup of
/// Inventors in the Desert, spade or Tower; 2: Lizards, spades of the city tile or their own.
/// a = 3, 4: which side of the Futurists' tile for 30 or 40 points is up?
pub const T_ORDER15: u8 = 20;
/// Free Workshop of the Lizards; b = SP_NOMODE after a flight, c = hex reached by it, d = mode.
/// a = 1: that of the book action, on any home hex.
pub const T_LIZBUILD: u8 = 21;
pub const T_INNOV: u8 = 22; // a = tile, after its books are paid
pub const T_BOOKEFF: u8 = 23; // a = book action, after its books are paid
pub const T_PASS2: u8 = 24; // a = bonus tile (or NONE), after the pass levels
/// Kinds of the base game.
pub const TASK_KINDS: usize = 25;
pub const T_CHRONO: u8 = 25; // place a Chrono Projection
pub const T_LIBELLA: u8 = 26; // which of their own tiles the Libellas take
pub const T_FUTURE: u8 = 27; // a = round for which the Futurists lay down an income tile
pub const XTASK_KINDS: usize = 28;

pub const SP_BUILD: u8 = 1; // a Workshop may be built
pub const SP_NOBUY: u8 = 2; // no extra spades for tools
pub const SP_NOMODE: u8 = 4; // the tunnel or flight of this action is used up
// Only the BGA post-transform prompt imports zero spades with these flags.
// The player already paid for the terrain change, including any jump.
const SP_AFTER_TRANSFORM: u8 = SP_BUILD | SP_NOBUY | SP_NOMODE;
/// The first hex got no Workshop: a later one may, if it needs bought spades
/// (without them the player simply takes that hex first).
pub const SP_LATE: u8 = 8;
/// One more bought spade for hex c, two steps from home, or stop there.
pub const SP_MORE: u8 = 16;
pub const MODE_NORMAL: u8 = 0;
pub const MODE_TUNNEL: u8 = 1;
pub const MODE_FLIGHT: u8 = 2;

// flow stages
const F_BEGIN_SETUP: u8 = 0;
const F_SETUP_PLACE: u8 = 1;
const F_SETUP_COMP: u8 = 2;
const F_SETUP_SPADES: u8 = 3;
const F_INCOME: u8 = 4;
const F_ACTION: u8 = 5;
const F_SCIENCE: u8 = 6;
const F_NEXT_ROUND: u8 = 7;
const F_FINAL: u8 = 8;

const STACK: usize = 40;
const LEECH: usize = 40;

// ----------------------------------------------------------------- player ----
/// Direct costs plus the conversions made by the engine to meet them.
/// Each conversion counts units received, and each burn sacrifices one token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Payment {
    pub tools: i16,
    pub coins: i16,
    pub power: i16,
    pub keep_scholars: i16,
    pub burn: i16,
    pub power_tool: i16,
    pub power_coin: i16,
    pub scholar_tool: i16,
    pub tool_coin: i16,
}

#[derive(Clone, Copy, Debug)]
pub struct Player {
    /// Hexes with a building of this player, neutral ones included.
    pub occ: Mask,
    pub vp: i16,
    pub coins: i16,
    pub tools: i16,
    pub books: [u8; 4],
    pub scholars: u8,
    /// Scholars sent to the science display; they never come back.
    pub deployed: u8,
    pub bowl: [u8; 3],
    pub sail: u8,
    pub tf: u8,
    pub sci: [u8; 4],
    /// Unused city keys.
    pub keys: u8,
    pub cities: [u8; XCITY],
    /// Player-coloured buildings on the map.
    pub cnt: [u8; 5],
    pub faction: u8,
    pub home: u8,
    /// Palace tile number 1..=20, 0 if none yet.
    pub palace: u8,
    /// The palace tile only works once the Palace stands.
    pub palace_on: bool,
    pub bonus: u8,
    pub comps: u32,
    pub innov: u32,
    pub n_innov: u8,
    pub annex: u8,
    /// Own bridges on the map, the White Bridge included.
    pub bridges: u8,
    /// Special actions used this round.
    pub used: u32,
    /// Lock Breakers at hand.
    pub locks: u8,
    /// Hexes with an own Chrono Projection; a scholar stands on each.
    pub chrono: Mask,
    /// The Libellas' own tiles not taken yet, a bit for each.
    pub libella: u8,
    /// Futurists: income tile for rounds 2, 4 and 6, NONE if not there (any more).
    pub future: [u8; 3],
    /// Their tiles at 30 and 40 points: the side that is up, NONE if not there (any more).
    pub profit: [u8; 2],
    pub passed: bool,
    /// Omar: 1 once the starting Tower stands. Setup only: number of Workshops placed.
    pub start_tower: bool,
    pub start_ws: u8,
    pub start_spades: u8,
    /// During an action: how much of the power, scholars and tools at hand was
    /// there when it began. Only that can still be converted; what the action
    /// itself brings has to wait until it is over. NONE between actions.
    pub old: [u8; 3],
    /// During an action: the bowls when it began, and the power converted and
    /// gained since. Conversions happen before the action even if the need for
    /// them only shows up later, so the bowls are then worked out again.
    start_bowl: [u8; 3],
    converted: u8,
    gained: u8,
    new_tokens: u8,
}

impl Player {
    fn new() -> Self {
        Player {
            occ: 0,
            vp: 20,
            coins: 0,
            tools: 0,
            books: [0; 4],
            scholars: 0,
            deployed: 0,
            bowl: [0; 3],
            sail: 0,
            tf: 0,
            sci: [0; 4],
            keys: 0,
            cities: [0; XCITY],
            cnt: [0; 5],
            faction: NONE,
            home: NONE,
            palace: 0,
            palace_on: false,
            bonus: NONE,
            comps: 0,
            innov: 0,
            n_innov: 0,
            annex: 0,
            bridges: 0,
            used: 0,
            locks: 0,
            chrono: 0,
            libella: 0,
            future: [NONE; 3],
            profit: [NONE; 2],
            passed: false,
            start_tower: false,
            start_ws: 0,
            start_spades: 0,
            old: [NONE; 3],
            start_bowl: [0; 3],
            converted: 0,
            gained: 0,
            new_tokens: 0,
        }
    }

    /// An action begins (a power action once its power is paid): later gains
    /// cannot be converted before it is over.
    fn begin_action(&mut self) {
        self.old = [self.power_cap() as u8, self.scholars, self.tools.min(200) as u8];
        (self.start_bowl, self.converted, self.gained, self.new_tokens) = (self.bowl, 0, 0, 0);
    }

    fn end_action(&mut self) {
        self.old = [NONE; 3];
    }

    /// Coins, tools, scholars and power that the buildings bring every round, but for the Palace.
    pub(crate) fn income_of_buildings(&self) -> (i16, i16, u8, u8) {
        let [workshops, guilds] = [self.cnt[WORKSHOP] as usize, self.cnt[GUILD] as usize];
        let mountain = if self.home == MOUNTAIN { 2 + (guilds > 0) as i16 } else { 0 };
        (2 * guilds as i16 + mountain, WORKSHOP_INCOME[workshops] as i16, self.cnt[SCHOOL] + self.cnt[UNIVERSITY], GUILD_POWER[guilds])
    }

    fn score_lowest(&mut self) {
        if self.has_comp(CP_LOWEST) {
            self.vp += *self.sci.iter().min().unwrap() as i16;
        }
    }

    /// Power tokens from the supply, straight into bowl III.
    fn add_tokens(&mut self, n: u8) {
        self.bowl[2] += n;
        if self.old[0] != NONE {
            self.new_tokens += n;
        }
    }

    /// Call after every payment: what the action brought is used up first, so
    /// the goods of the start, which can still be converted, last longest.
    fn spent(&mut self) {
        if self.old[0] != NONE {
            self.old[1] = self.old[1].min(self.scholars);
            self.old[2] = self.old[2].min(self.tools.clamp(0, 200) as u8);
        }
    }

    fn use_scholar(&mut self, k: u8) {
        self.scholars -= k;
        self.spent();
    }

    pub fn gain_power(&mut self, n: u8) {
        if self.old[0] != NONE {
            self.gained += n;
        }
        self.move_up(n);
    }

    fn move_up(&mut self, n: u8) {
        let a = n.min(self.bowl[0]);
        self.bowl[0] -= a;
        self.bowl[1] += a;
        let b = (n - a).min(self.bowl[1]);
        self.bowl[1] -= b;
        self.bowl[2] += b;
    }

    /// Power that can be gained until everything is in bowl III.
    pub fn room(&self) -> u8 {
        2 * self.bowl[0] + self.bowl[1]
    }

    /// Power that can be spent right now, burning tokens in bowl II if needed.
    #[inline]
    pub fn power_cap(&self) -> i16 {
        self.bowl[2] as i16 + (self.bowl[1] / 2) as i16
    }

    #[inline]
    fn spend_power(&mut self, n: i16) -> Payment {
        let n = n as u8;
        let burn = n.saturating_sub(self.bowl[2]);
        if burn > 0 {
            debug_assert!(self.bowl[1] >= 2 * burn);
            self.bowl[1] -= 2 * burn;
            self.bowl[2] += burn;
        }
        self.bowl[2] -= n;
        self.bowl[0] += n;
        Payment { power: n as i16, burn: burn as i16, ..Payment::default() }
    }

    /// One free conversion, `P_BURN` included; None if it is not possible.
    fn exchange(&mut self, c: usize) -> Option<Payment> {
        let mut paid = Payment::default();
        match c {
            C_PW_SCHOLAR if self.power_cap() >= 5 && self.scholars_left() > 0 => {
                paid = self.spend_power(5);
                self.gain_scholars(1);
            }
            1..=4 if self.power_cap() >= 5 => {
                paid = self.spend_power(5);
                self.books[c - C_PW_BOOK] += 1;
            }
            C_PW_TOOL if self.power_cap() >= 3 => {
                paid = self.spend_power(3);
                self.tools += 1;
            }
            C_PW_COIN if self.power_cap() >= 1 => {
                paid = self.spend_power(1);
                self.coins += 1;
            }
            C_SCHOLAR_TOOL if self.scholars > 0 => {
                self.scholars -= 1;
                self.tools += 1;
            }
            C_TOOL_COIN if self.tools > 0 => {
                self.tools -= 1;
                self.coins += 1;
            }
            C_BOOK_COIN..NCONV if self.books[c - C_BOOK_COIN] > 0 => {
                self.books[c - C_BOOK_COIN] -= 1;
                self.coins += 1;
            }
            P_BURN if self.bowl[1] >= 2 => {
                self.bowl[1] -= 2;
                self.bowl[2] += 1;
            }
            _ => return None,
        }
        Some(paid)
    }

    /// The free conversions on offer, a bit for each. Those for tools and coins only while bowl
    /// III has the power.
    fn conversions(&self) -> u32 {
        let much = self.power_cap() >= 5;
        let books = (0..4).fold(0, |m, d| m | ((self.books[d] > 0) as u32) << d);
        ((much && self.scholars_left() > 0) as u32) << C_PW_SCHOLAR
            | (0b1111 * much as u32) << C_PW_BOOK
            | ((self.bowl[2] >= 3) as u32) << C_PW_TOOL
            | ((self.bowl[2] >= 1) as u32) << C_PW_COIN
            | ((self.scholars > 0) as u32) << C_SCHOLAR_TOOL
            | ((self.tools > 0) as u32) << C_TOOL_COIN
            | books << C_BOOK_COIN
    }

    /// The special actions a player has, used or not, a bit for each.
    fn specials(&self) -> u32 {
        let bonus = match self.bonus {
            RB_SPADE => 1 << S_BONUS_SPADE,
            RB_BRIDGE => 1 << S_BONUS_BRIDGE,
            RB_LEVEL => 1 << S_BONUS_LEVEL,
            RB_CHRONO => 1 << S_BONUS_CHRONO,
            _ => 0,
        };
        let palace = match self.palace {
            _ if !self.palace_on => 0,
            1 => 1 << S_PAL_TOOLS,
            2 => 1 << S_PAL_SPADES,
            3 => 1 << S_PAL_DOWN,
            4 => 1 << S_PAL_GUILD,
            6 => 1 << S_PAL_LEVELS,
            13 => 1 << S_PAL_BOOK,
            _ => 0,
        };
        let faction = match self.faction {
            PHILOSOPHERS => 1 << S_PHILO,
            PSYCHICS => 1 << S_PSYCH,
            MOLES => 1 << S_MOLE_BRIDGE,
            _ => 0,
        };
        bonus
            | palace
            | faction
            | (self.has_innov(IN_DEUS) as u32) << S_DEUS
            | (self.has_innov(IN_PROF) as u32) << S_PROF
            | (self.has_comp(CP_POWER) as u32) << S_COMP_POWER
            | (self.has_comp(CP_GUILDS) as u32) << S_GUILDS
    }

    #[inline]
    pub fn scholars_left(&self) -> u8 {
        7 - self.scholars - self.deployed - self.chrono.count_ones() as u8
    }

    pub(crate) fn gain_scholars(&mut self, n: u8) {
        self.scholars += n.min(self.scholars_left());
    }

    #[inline]
    pub fn has_comp(&self, c: usize) -> bool {
        self.comps >> c & 1 == 1
    }

    #[inline]
    pub fn has_innov(&self, i: usize) -> bool {
        self.innov >> i & 1 == 1
    }

    #[inline]
    pub fn palace_is(&self, tile: u8) -> bool {
        self.palace_on && self.palace == tile
    }

    #[inline]
    pub fn city_count(&self) -> u8 {
        self.cities.iter().sum()
    }

    #[inline]
    pub fn books_total(&self) -> u8 {
        self.books.iter().sum()
    }

    /// Tools for one spade.
    #[inline]
    pub fn spade_rate(&self) -> i16 {
        3 - self.tf as i16
    }

    /// How a cost is covered when the tools or coins at hand fall short:
    /// tools from power (3 each), then from scholars; coins from power, then
    /// from spare tools. Conversions are only possible before or after an
    /// action, so within one they are limited to what was there at its start.
    /// Returns (power spent, scholars returned, tools from power, tools turned
    /// into coins).
    fn plan(&self, tools: i16, coins: i16, power: i16, keep_scholars: i16) -> Option<(i16, i16, i16, i16)> {
        let cap = self.power_cap() - power;
        if cap < 0 {
            return None;
        }
        let cap = cap.min((self.old[0] as i16 - power).max(0));
        let dt = (tools - self.tools).max(0);
        let dc = (coins - self.coins).max(0);
        if dt == 0 && dc == 0 {
            return Some((power, 0, 0, 0));
        }
        let spare = (self.tools - tools).max(0).min(self.old[2] as i16);
        let scholars = (self.scholars as i16 - keep_scholars).min(self.old[1] as i16);
        let mut by_power = dt.min(cap / 3);
        loop {
            let by_scholar = dt - by_power;
            if by_scholar <= scholars {
                let c_power = dc.min(cap - 3 * by_power);
                let c_tools = dc - c_power;
                if c_tools <= spare {
                    return Some((power + 3 * by_power + c_power, by_scholar, by_power, c_tools));
                }
            }
            if by_power == 0 {
                return None;
            }
            by_power -= 1;
        }
    }

    /// Does `plan` find a way? With the fewest tools from power, so all scholars that can
    /// be spared, the most power is left for the coins: if not so, then not at all.
    #[inline]
    pub fn can_pay(&self, tools: i16, coins: i16, power: i16, keep_scholars: i16) -> bool {
        let cap = self.power_cap() - power;
        if cap < 0 {
            return false;
        }
        let (dt, dc) = ((tools - self.tools).max(0), (coins - self.coins).max(0));
        if dt == 0 && dc == 0 {
            return true;
        }
        let cap = cap.min((self.old[0] as i16 - power).max(0));
        let spare = (self.tools - tools).max(0).min(self.old[2] as i16);
        let scholars = (self.scholars as i16 - keep_scholars).min(self.old[1] as i16);
        let left = cap - 3 * (dt - scholars).max(0);
        scholars >= 0 && left >= 0 && dc <= left + spare
    }

    #[inline]
    fn pay(&mut self, tools: i16, coins: i16, power: i16, keep_scholars: i16) -> Payment {
        let (pw, sch, t_pw, t_coin) = self.plan(tools, coins, power, keep_scholars).expect("unaffordable action");
        let c_pw = pw - power - 3 * t_pw;
        // Later costs use what remained of the original bowl III. Do not
        // count new gains or repeat burns from an earlier step of the action.
        let available = if self.old[0] == NONE {
            self.bowl[2]
        } else {
            self.start_bowl[2].saturating_sub(self.converted)
        };
        if self.old[0] != NONE {
            // what is converted comes out of the resources of the start
            debug_assert_eq!(power, 0);
            self.old[0] -= pw as u8;
            self.old[1] -= sch as u8;
            self.old[2] -= t_coin as u8;
            if pw > 0 {
                self.converted += pw as u8;
                self.bowl = self.start_bowl;
                self.spend_power(self.converted as i16);
                self.move_up(self.gained);
                self.bowl[2] += self.new_tokens;
            }
        } else {
            self.spend_power(pw);
        }
        self.scholars -= sch as u8;
        self.tools += t_pw + sch - t_coin - tools;
        self.coins += c_pw + t_coin - coins;
        debug_assert!(self.tools >= 0 && self.coins >= 0);
        self.spent();
        Payment {
            tools, coins, power, keep_scholars,
            burn: (pw - available as i16).max(0),
            power_tool: t_pw, power_coin: c_pw, scholar_tool: sch, tool_coin: t_coin,
        }
    }
}

// ------------------------------------------------------------------ setup ----
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub players: u8,
    pub draft: u8,
    /// 0: board side for 3-5 players, 1: side for 1-3 players.
    pub map: u8,
    /// The expansion "Future & Past": 0 without it, 1 with its pieces mixed in,
    /// 2 with all of them that fit on the table.
    pub exp: u8,
}

impl Config {
    /// A game without the expansion.
    pub fn base(players: u8, draft: u8, map: u8) -> Config {
        Config { players, draft, map, exp: 0 }
    }
}

/// Everything that is drawn at random before the game starts.
#[derive(Clone, Debug, PartialEq)]
pub struct Setup {
    pub cfg: Config,
    pub round_tiles: [u8; 6],
    pub final_tile: u8,
    pub book_actions: [u8; 3],
    /// Innovation tiles in display order (see `innovation_cost_class`).
    pub innovations: Vec<u8>,
    /// Competency tile at each place: discipline * 3 + row.
    pub competencies: [u8; NCOMP],
    pub palaces: Vec<u8>,
    /// Drafting modes: 6 colours. Standard: all 7, set by set.
    pub colors: Vec<u8>,
    /// Drafting modes: players + 1. Standard: the faction of each set.
    pub factions: Vec<u8>,
    /// Drafting modes: players + 3. Standard: the bonus tile of each set, then the 3 spare tiles.
    pub bonus: Vec<u8>,
    pub area_tile: u8,
}

/// Kinds of price an innovation tile can have, see `State::innovation_cost`.
pub const INNOV_CLASSES: usize = 6;

/// Cost class of the innovation at display position `pos`: 0..=3 = 2 books of
/// that discipline + 3 any; 4 = 2 Banking + 2 Law + 1 any; 5 = 2 Engineering + 2 Medicine + 1 any.
pub fn innovation_cost_class(players: u8, pos: usize) -> u8 {
    if players % 2 == 0 {
        if pos < 2 {
            4 + pos as u8
        } else {
            ((pos - 2) % 4) as u8
        }
    } else {
        (pos % 4) as u8
    }
}

/// Round tiles for rounds 1..=6, dealt from round 6 down as in the rulebook
/// (p. 4): the spade tile waits until rounds 6 and 5 are filled, and the third
/// tile of a discipline is put away unless one of them lies in round 6.
fn deal_round_tiles(rng: &mut Rng) -> [u8; 6] {
    let mut deck: Vec<usize> = rng.sample(NROUND, NROUND);
    let mut out = [0u8; 6];
    let mut spade = false;
    for r in [5, 4] {
        let mut t = deck.pop().unwrap();
        if t == ROUND_SPADE_TILE as usize {
            spade = true;
            t = deck.pop().unwrap();
        }
        out[r] = t as u8;
    }
    if spade {
        deck.insert(rng.below(deck.len() + 1), ROUND_SPADE_TILE as usize);
    }
    let disc = |t: u8| ROUND_TILES[t as usize].disc;
    for r in (0..4).rev() {
        out[r] = loop {
            let t = deck.pop().unwrap() as u8;
            if disc(out[5]) == disc(t) || out[r + 1..5].iter().filter(|&&x| disc(x) == disc(t)).count() < 2 {
                break t;
            }
        };
    }
    out
}

/// `k` different kinds of tiles, of which those from `old` on belong to the
/// expansion. The draws of a base game do not depend on what else there is.
fn draw(rng: &mut Rng, exp: u8, old: usize, all: usize, k: usize) -> Vec<usize> {
    match exp {
        0 => rng.sample(old, k),
        1 => rng.sample(all, k),
        _ => {
            let new = (all - old).min(k);
            let mut v: Vec<usize> = rng.sample(all - old, new).into_iter().map(|x| x + old).collect();
            v.extend(rng.sample(old, k - new));
            rng.sample(k, k).into_iter().map(|i| v[i]).collect()
        }
    }
}

impl Setup {
    pub fn random(cfg: Config, rng: &mut Rng) -> Setup {
        let n = cfg.players as usize;
        let round_tiles = deal_round_tiles(rng);
        let last_event = ROUND_TILES[round_tiles[5] as usize].event;
        let final_tile = loop {
            let f = rng.below(NFINAL);
            let ev = FINAL_TILES[f].0;
            let building = if ev == EV_BORDER { EV_WORKSHOP } else { ev };
            if building != last_event {
                break f as u8;
            }
        };
        let kinds = |rng: &mut Rng, old: usize, all: usize, k: usize| -> Vec<u8> {
            draw(rng, cfg.exp, old, all, k).into_iter().map(|x| x as u8).collect()
        };
        let b = kinds(rng, NBOOKACT, XBOOKACT, 3);
        let innovations = kinds(rng, NINNOV, XINNOV, 2 * n + 2);
        // twelve kinds of competencies, whatever there is to choose from
        let competencies = kinds(rng, NCOMP, XCOMP, NCOMP).try_into().unwrap();
        // number 17 is only for the Standard game
        let mut palaces: Vec<u8> =
            kinds(rng, 16, XPALACES - 1, n + 1).into_iter().map(|x| if x < 16 { x + 1 } else { x + 2 }).collect();
        let (colors, factions, bonus);
        if cfg.draft == DRAFT_STANDARD {
            palaces.push(17);
            colors = (0..7).collect();
            factions = kinds(rng, NFACTIONS, XFACTIONS, 7);
            bonus = kinds(rng, NBONUS, XBONUS, NBONUS);
        } else {
            colors = rng.sample(7, 6).into_iter().map(|x| x as u8).collect();
            factions = kinds(rng, NFACTIONS, XFACTIONS, n + 1);
            bonus = kinds(rng, NBONUS, XBONUS, n + 3);
        }
        Setup {
            cfg,
            round_tiles,
            final_tile,
            book_actions: [b[0], b[1], b[2]],
            innovations,
            competencies,
            palaces,
            colors,
            factions,
            bonus,
            area_tile: 12 + rng.below(4) as u8,
        }
    }
}

/// More groups than a player has buildings.
const MAXGROUPS: usize = 32;

/// Groups of buildings, see `State::groups`.
pub struct Groups {
    g: [Mask; MAXGROUPS],
    n: usize,
}

impl Groups {
    pub fn none() -> Groups {
        Groups { g: [0; MAXGROUPS], n: 0 }
    }
}

impl std::ops::Deref for Groups {
    type Target = [Mask];
    fn deref(&self) -> &[Mask] {
        &self.g[..self.n]
    }
}

/// `from` and the hexes of `left` it touches over hex sides, one after the other; those are taken out of `left`.
#[inline]
fn touching(from: Mask, left: &mut Mask) -> Mask {
    let (mut all, mut todo) = (from, from);
    while todo != 0 {
        let near = NEXT_TO[todo.trailing_zeros() as usize] & *left;
        *left ^= near;
        all |= near;
        todo = todo & (todo - 1) | near;
    }
    all
}


// ------------------------------------------------------------------ state ----
#[derive(Clone)]
pub struct State {
    /// Hexes by current terrain.
    pub terr: [Mask; 7],
    /// Hexes by building kind.
    pub kinds: [Mask; KINDS],
    pub neutral: Mask,
    pub annex: Mask,
    /// Buildings that belong to a city, plus river hexes bridged by Palace 14 cities.
    pub city: Mask,
    pub p: [Player; MAXP],
    pub bridge: [(u8, u8); 16],
    pub bridge_owner: [u8; 16],
    pub n_bridge: u8,
    /// Seat with the White Bridge on the map, else NONE.
    pub white: u8,
    /// Chrono Projections placed in this turn: nothing can be built there yet.
    pub fresh: Mask,
    pub cfg: Config,
    pub phase: u8,
    /// 0 before the first round, then 1..=6.
    pub round: u8,
    /// Seats in turn order for this round, and the order in which players passed.
    pub order: [u8; MAXP],
    pub next_order: [u8; MAXP],
    pub n_passed: u8,
    pub round_tiles: [u8; 6],
    pub final_tile: u8,
    pub book_actions: [u8; 3],
    pub used_power: u8,
    pub used_book: u16,
    /// Cost class of each innovation tile still on display, else NONE.
    pub innov_at: [u8; XINNOV],
    /// Place of each competency tile: discipline * 3 + row, NONE if not in play.
    pub comp_at: [u8; XCOMP],
    pub comp_left: [u8; XCOMP],
    pub palaces: u32,
    pub colors: u8,
    pub factions: u32,
    pub bonus: u16,
    pub bonus_coins: [u8; XBONUS],
    pub set_faction: [u8; 7],
    pub set_bonus: [u8; 7],
    pub city_left: [u8; XCITY],
    /// Scholar spaces per discipline: bit 0..=3 taken (bit 0 is the 3-space).
    pub slots: [u8; 4],
    /// Player on level 12, or NONE.
    pub top12: [u8; 4],
    /// 2-player game: levels of the non-player faction and its (hidden) area size.
    pub ghost: [u8; 4],
    pub area_tile: u8,
    pub conv_min: u8,
    /// What the conversions of this turn were made for, see `sensible`.
    pub bill: Bill,
    /// Conversions for the end of this turn, see `PATCH`.
    late: [u16; LATE],
    n_late: u8,
    stack: [Task; STACK],
    sp: u8,
    leech: [(u8, u8); LEECH],
    leech_head: u8,
    leech_len: u8,
    /// Points gained in final scoring, for statistics: area, science, resources.
    pub final_parts: [[i16; 3]; MAXP],
    /// How often each kind of event has come up since somebody set this to 0 (`acts.rs`).
    pub did: [u8; EVENTS],
}

impl State {
    pub fn new(cfg: Config, rng: &mut Rng) -> State {
        State::from_setup(&Setup::random(cfg, rng))
    }

    pub fn from_setup(s: &Setup) -> State {
        let n = s.cfg.players as usize;
        assert!((2..=5).contains(&n));
        let m = map(s.cfg.map);
        let mut st = State {
            terr: m.terr,
            kinds: [0; KINDS],
            neutral: 0,
            annex: 0,
            city: 0,
            p: [Player::new(); MAXP],
            bridge: [(0, 0); 16],
            bridge_owner: [NONE; 16],
            n_bridge: 0,
            white: NONE,
            fresh: 0,
            cfg: s.cfg,
            phase: PH_DRAFT,
            round: 0,
            order: [0, 1, 2, 3, 4],
            next_order: [NONE; MAXP],
            n_passed: 0,
            round_tiles: s.round_tiles,
            final_tile: s.final_tile,
            book_actions: s.book_actions,
            used_power: 0,
            used_book: 0,
            innov_at: [NONE; XINNOV],
            comp_at: [NONE; XCOMP],
            comp_left: [0; XCOMP],
            palaces: 0,
            colors: 0,
            factions: 0,
            bonus: 0,
            bonus_coins: [0; XBONUS],
            set_faction: [NONE; 7],
            set_bonus: [NONE; 7],
            city_left: [3; XCITY],
            slots: [0; 4],
            top12: [NONE; 4],
            ghost: [0; 4],
            area_tile: s.area_tile,
            conv_min: 0,
            bill: Bill::default(),
            late: [0; LATE],
            n_late: 0,
            stack: [Task::default(); STACK],
            sp: 0,
            leech: [(0, 0); LEECH],
            leech_head: 0,
            leech_len: 0,
            final_parts: [[0; 3]; MAXP],
            did: [0; EVENTS],
        };
        for (pos, &t) in s.innovations.iter().enumerate() {
            st.innov_at[t as usize] = innovation_cost_class(s.cfg.players, pos);
        }
        for (pos, &t) in s.competencies.iter().enumerate() {
            st.comp_at[t as usize] = pos as u8;
            st.comp_left[t as usize] = 4;
        }
        if s.cfg.exp == 0 {
            st.city_left[CT_LOCK] = 0;
        }
        for &t in &s.palaces {
            st.palaces |= 1 << t;
        }
        for &c in &s.colors {
            st.colors |= 1 << c;
        }
        if s.cfg.draft == DRAFT_STANDARD {
            // On a midgame table only selected Standard sets may remain visible.
            for i in 0..s.colors.len() {
                st.set_faction[s.colors[i] as usize] = s.factions[i];
                st.set_bonus[s.colors[i] as usize] = s.bonus[i];
            }
            for &b in &s.bonus[s.colors.len()..] {
                st.bonus |= 1 << b;
            }
        } else {
            for &f in &s.factions {
                st.factions |= 1 << f;
            }
            for &b in &s.bonus {
                st.bonus |= 1 << b;
            }
        }
        if n == 2 {
            st.ghost = [2; 4];
            for r in 0..5 {
                // A spent tile may be hidden. Imported tables then supply the
                // neutral player's four actual levels directly.
                if s.round_tiles[r] == NONE {
                    continue;
                }
                let t = &ROUND_TILES[s.round_tiles[r] as usize];
                st.ghost[t.disc] += t.per;
            }
            // one scholar of the non-player faction stands on a 2-space of each discipline
            st.slots = [2; 4];
        }
        st.push(Task { kind: T_FLOW, a: F_BEGIN_SETUP, ..Default::default() });
        st.push(Task { kind: T_DRAFT, who: draft_picker(s.cfg, 0).unwrap().0, a: 0, ..Default::default() });
        st.settle();
        st
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.cfg.players as usize
    }

    #[inline]
    pub fn m(&self) -> &'static Map {
        map(self.cfg.map)
    }

    #[inline]
    pub fn over(&self) -> bool {
        self.phase == PH_OVER
    }

    // ---- stack ----
    #[inline]
    fn push(&mut self, t: Task) {
        self.stack[self.sp as usize] = t;
        self.sp += 1;
    }

    #[inline]
    fn pop(&mut self) -> Task {
        self.sp -= 1;
        self.stack[self.sp as usize]
    }

    /// As if all that is open were settled and this player had the turn: to look
    /// at what could be done next.
    pub fn as_turn_of(&mut self, who: usize) {
        (self.sp, self.leech_len, self.conv_min) = (0, 0, 0);
        self.bill = Bill::default();
        self.task(T_MAIN, who, 0, 0);
    }

    /// The pending decision.
    #[inline]
    pub fn top(&self) -> Task {
        if self.sp == 0 {
            Task::default()
        } else {
            self.stack[self.sp as usize - 1]
        }
    }

    pub fn tasks(&self) -> &[Task] {
        &self.stack[..self.sp as usize]
    }

    /// Seat of the player who decides now.
    #[inline]
    pub fn to_move(&self) -> usize {
        self.top().who as usize
    }

    /// Power offers that are not settled yet: (seat, power).
    pub fn pending_power(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        (0..self.leech_len).map(|i| self.leech[(self.leech_head + i) as usize % LEECH])
    }

    fn task(&mut self, kind: u8, who: usize, a: u8, b: u8) {
        self.push(Task { kind, who: who as u8, a, b, c: NONE, d: 0 });
    }

    // ---- board queries ----
    #[inline]
    pub fn occupied(&self) -> Mask {
        let mut m = 0;
        for q in 0..self.n() {
            m |= self.p[q].occ;
        }
        m
    }

    #[inline]
    fn others(&self, who: usize) -> Mask {
        let mut m = 0;
        for q in 0..self.n() {
            if q != who {
                m |= self.p[q].occ;
            }
        }
        m
    }

    pub fn kind_at(&self, x: usize) -> Option<usize> {
        (0..KINDS).find(|&k| self.kinds[k] >> x & 1 == 1)
    }

    pub fn terrain_at(&self, x: usize) -> u8 {
        (0..7).find(|&t| self.terr[t] >> x & 1 == 1).map(|t| t as u8).unwrap_or(self.m().terrain[x])
    }

    /// Hexes at the far end of a bridge from any hex of `from`, over bridges
    /// of player `who`, or of anybody if `who` is out of range.
    #[inline]
    pub fn bridged(&self, who: usize, from: Mask) -> Mask {
        let mut out = 0;
        if self.n_bridge == 0 || who < MAXP && self.p[who].bridges == 0 {
            return 0;
        }
        let mut left = self.ends_in(who, from);
        while left != 0 {
            let i = left.trailing_zeros() as usize;
            left &= left - 1;
            let (a, b) = self.bridge[i % 16];
            out |= bit(if i < 16 { b } else { a } as usize);
        }
        out
    }

    /// The bridges of player `who`, or of anybody, with their first end in `from`, a bit for each;
    /// then those with their second end there.
    #[inline]
    fn ends_in(&self, who: usize, from: Mask) -> u32 {
        use std::arch::aarch64::*;
        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        const PLACES: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let (owner, ends): (&[u8; 16], [[u8; 2]; 16]) = (&self.bridge_owner, self.bridge.map(|(a, b)| [a, b]));
        // SAFETY: every Apple chip has these instructions, and there are 16 owners and 32 ends to load
        unsafe {
            let bits = vld1q_u8(BITS.as_ptr());
            let from = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(from as u64), vcreate_u64((from >> 64) as u64)));
            let there = vcltq_u8(vld1q_u8(PLACES.as_ptr()), vdupq_n_u8(self.n_bridge));
            let own = if who < MAXP { vandq_u8(there, vceqq_u8(vld1q_u8(owner.as_ptr()), vdupq_n_u8(who as u8))) } else { there };
            // the byte of `from` a hex is in, and its bit there
            let on = |x: uint8x16_t| vtstq_u8(vqtbl1q_u8(from, vshrq_n_u8::<3>(x)), vqtbl1q_u8(bits, vandq_u8(x, vdupq_n_u8(7))));
            let ends = vld2q_u8(ends.as_flattened().as_ptr());
            let own = vandq_u8(own, bits);
            let sum = vpaddq_u8(vandq_u8(on(ends.0), own), vandq_u8(on(ends.1), own));
            let sum = vpaddq_u8(sum, sum);
            vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vpaddq_u8(sum, sum)))
        }
    }

    /// Hexes next to `from` for neighbours' power and the cheap Guild, where
    /// every bridge counts.
    #[inline]
    pub fn adjacent(&self, from: Mask) -> Mask {
        expand(from) | self.bridged(MAXP, from)
    }

    /// Hexes next to `from` for a player's own reach, groups, cities and area:
    /// only their own bridges connect.
    #[inline]
    pub fn beside(&self, who: usize, from: Mask) -> Mask {
        expand(from) | self.bridged(who, from)
    }

    /// The same for a single hex.
    #[inline]
    pub(crate) fn beside_one(&self, who: usize, x: usize) -> Mask {
        NEXT_TO[x] | self.bridged(who, bit(x))
    }

    /// Land hexes reachable over at most `s` consecutive river hexes.
    #[inline]
    pub fn by_sail(&self, from: Mask, s: u8) -> Mask {
        if s == 0 { 0 } else { self.from_water(expand(from), s) }
    }

    /// The same from the hexes `beside` it.
    #[inline]
    fn from_water(&self, beside: Mask, s: u8) -> Mask {
        let river = self.m().river;
        let water = (1..s).fold(beside & river, |w, _| w | expand(w) & river);
        expand(water) & self.m().land
    }

    pub fn sailing(&self, who: usize) -> u8 {
        let p = &self.p[who];
        p.range() + (self.phase == PH_ACTION && p.bonus == RB_RIVER) as u8
    }

    /// Land hexes in reach of a player's buildings and projections.
    #[inline]
    pub fn reach(&self, who: usize) -> Mask {
        let from = self.p[who].roots();
        (self.beside(who, from) | self.by_sail(from, self.sailing(who))) & self.m().land
    }

    /// What one more building on `x` adds to that.
    pub(crate) fn reach_from(&self, who: usize, x: usize) -> Mask {
        let s = self.sailing(who);
        let sail = if s == 0 { 0 } else { self.from_water(NEXT_TO[x], s) };
        (self.beside_one(who, x) | sail) & self.m().land
    }

    /// Empty land hexes a player may terraform or build on in the given mode.
    pub fn targets(&self, who: usize, mode: u8) -> Mask {
        let empty = self.m().land & !self.closed(who);
        match mode {
            // an own projection holds its hex, whatever the reach is now
            MODE_NORMAL => (self.reach(who) | self.p[who].chrono) & empty,
            _ => {
                // skipping one hex (tunnel) or one or two (flight)
                let Player { occ, chrono, .. } = self.p[who];
                let board = self.m().land | self.m().river;
                let over = |from: Mask| {
                    let r = expand(expand(from) & board);
                    if mode == MODE_FLIGHT { r | expand(r & board) } else { r }
                };
                // a projection is a start point for others, not for itself or what it touches
                let far = Bits(chrono).map(bit).fold(over(occ), |r, x| r | over(x) & !expand(x) & !x);
                far & empty & !self.beside(who, occ)
            }
        }
    }

    /// The hexes for free spades in reach, and for each distance what `spade_options` says.
    pub(crate) fn spade_sites(&self, who: usize, t: Task) -> (Mask, [(bool, bool, bool); 4]) {
        (self.targets(who, t.d), self.spade_options(&self.p[who], t.a, t.b, t.d))
    }

    pub fn power_sum(&self, m: Mask) -> u8 {
        // buildings by the binary digits of their value
        let mut digit = [0; 3];
        for k in 0..KINDS {
            for (b, x) in digit.iter_mut().enumerate() {
                if POWER_VALUE[k] >> b & 1 == 1 {
                    *x |= self.kinds[k];
                }
            }
        }
        let count = |x: Mask| (m & x).count_ones() as u8;
        count(self.annex) + count(digit[0]) + 2 * count(digit[1]) + 4 * count(digit[2])
    }

    /// Buildings of one kind owned by a player, neutral ones included.
    #[inline]
    pub fn count_kind(&self, who: usize, k: usize) -> u8 {
        (self.p[who].occ & self.kinds[k]).count_ones() as u8
    }

    /// Connected group of a player's buildings (by hex sides and own bridges)
    /// containing `seed`.
    pub fn group(&self, who: usize, seed: Mask) -> Mask {
        let mut left = self.p[who].occ;
        let mut g = 0;
        let mut more = seed & left;
        while more != 0 {
            left ^= more;
            g |= touching(more, &mut left);
            more = self.bridged(who, g) & left;
        }
        g
    }

    /// All such groups of a player, in the order of their first hexes.
    pub fn groups(&self, who: usize) -> Groups {
        let mut left = self.p[who].occ;
        let mut out = Groups::none();
        while left != 0 {
            let first = left & left.wrapping_neg();
            left ^= first;
            out.g[out.n] = touching(first, &mut left);
            out.n += 1;
        }
        if self.p[who].bridges > 0 {
            self.join(who, &mut out);
        }
        out
    }

    /// Groups with an own bridge between them become one, in the place of the first.
    fn join(&self, who: usize, all: &mut Groups) {
        for i in (0..self.n_bridge as usize).filter(|&i| self.bridge_owner[i] as usize == who) {
            let (a, b) = self.bridge[i];
            let with = |x: u8| all.iter().position(|&g| g >> x & 1 == 1);
            let (Some(a), Some(b)) = (with(a), with(b)) else { continue };
            if a != b {
                let (a, b) = (a.min(b), a.max(b));
                all.g[a] |= all.g[b];
                all.g.copy_within(b + 1..all.n, b);
                all.n -= 1;
            }
        }
    }

    /// Does a set of buildings (not yet in a city) qualify as a city?
    pub fn is_city(&self, who: usize, g: Mask) -> bool {
        let count = (g & self.p[who].occ).count_ones() + (g & self.annex).count_ones();
        let need = if g & self.kinds[MONUMENT] != 0 {
            2
        } else if g & self.kinds[UNIVERSITY] != 0 {
            3
        } else {
            4
        };
        let value = if self.p[who].palace_is(8) { 6 } else { 7 };
        count >= need && self.power_sum(g) + self.bridge_power(who, g) >= value
    }

    // ---- small effects ----
    fn event(&mut self, who: usize, ev: u8, times: i16) {
        if self.phase != PH_ACTION || times == 0 {
            return;
        }
        self.did[ev as usize] = self.did[ev as usize].saturating_add(times as u8);
        let t = &ROUND_TILES[self.round_tiles[self.round as usize - 1] as usize];
        if t.event == ev {
            self.p[who].vp += t.vp * times;
        }
        if self.round == 6 {
            let f = FINAL_TILES[self.final_tile as usize];
            if f.0 == ev {
                self.p[who].vp += f.1 * times;
            }
        }
    }

    fn spades_used(&mut self, who: usize, n: u8) {
        if self.p[who].faction == GOBLINS {
            self.p[who].coins += 2 * n as i16;
        }
        self.event(who, EV_SPADE, n as i16);
    }

    fn set_terrain(&mut self, x: usize, t: u8) {
        for k in 0..7 {
            self.terr[k] &= !bit(x);
        }
        self.terr[t as usize] |= bit(x);
    }

    // ---- science ----
    #[inline]
    pub fn can_advance(&self, who: usize, d: usize) -> bool {
        let p = &self.p[who];
        match p.sci[d] {
            12 => false,
            7 => p.keys > 0,
            11 => self.top12[d] == NONE,
            _ => true,
        }
    }

    fn can_advance_any(&self, who: usize) -> bool {
        (0..4).any(|d| self.can_advance(who, d))
    }

    fn level_up(&mut self, who: usize, d: usize) {
        self.p[who].sci[d] += 1;
        let l = self.p[who].sci[d];
        let pw = LEVEL_POWER[l as usize];
        if pw > 0 {
            self.p[who].gain_power(pw);
        }
        if l == 12 {
            self.top12[d] = who as u8;
        }
        if self.p[who].palace_is(18) {
            self.p[who].vp += 1;
        }
        if l == 9 && self.phase == PH_INCOME {
            self.track_income(who, d);
        }
        self.event(who, EV_LEVEL, 1);
    }

    /// Advance up to `n` levels in one discipline; asks before a key is used.
    fn advance(&mut self, who: usize, d: usize, n: u8) {
        for left in (1..=n).rev() {
            if !self.can_advance(who, d) {
                return;
            }
            if self.p[who].sci[d] == 7 {
                self.task(T_KEY, who, d as u8, left);
                return;
            }
            self.level_up(who, d);
        }
    }

    fn track_income(&mut self, who: usize, d: usize) {
        let p = &mut self.p[who];
        match d {
            BANKING => p.coins += 3,
            LAW => p.gain_power(6),
            ENGINEERING => p.tools += 1,
            _ => p.vp += 3,
        }
    }

    // ---- sailing and terraforming tracks ----
    fn sail_up(&mut self, who: usize) {
        if self.p[who].sail >= 3 {
            return;
        }
        self.p[who].sail += 1;
        self.event(who, EV_TRACK, 1);
        // Lake starts one step ahead and has other rewards printed
        match (self.p[who].sail, self.p[who].home == LAKE) {
            (1, _) => self.p[who].vp += 2,
            (2, false) | (3, true) => self.task(T_GAINBOOK, who, 2, 0),
            (2, true) => self.p[who].vp += 3,
            _ => self.p[who].vp += 4,
        }
    }

    fn terra_up(&mut self, who: usize) {
        if self.p[who].tf >= 2 {
            return;
        }
        self.p[who].tf += 1;
        self.event(who, EV_TRACK, 1);
        if self.p[who].tf == 1 {
            self.task(T_GAINBOOK, who, 2, 0);
        } else {
            self.p[who].vp += 6;
        }
    }

    // ---- buildings ----
    fn put(&mut self, who: usize, x: usize, kind: usize, neutral: bool) {
        self.leave_projection(who, x);
        self.p[who].occ |= bit(x);
        self.kinds[kind] |= bit(x);
        if neutral {
            self.neutral |= bit(x);
        } else {
            self.p[who].cnt[kind] += 1;
        }
    }

    fn swap_building(&mut self, who: usize, x: usize, from: usize, to: usize) {
        self.kinds[from] &= !bit(x);
        self.kinds[to] |= bit(x);
        self.p[who].cnt[from] -= 1;
        self.p[who].cnt[to] += 1;
    }

    /// Consequences of a finished build: points, neighbours' power, cities.
    fn built(&mut self, who: usize, x: usize, kind: usize) {
        if self.phase == PH_ACTION {
            let near_river = self.m().near_river >> x & 1 == 1;
            let border = self.m().border >> x & 1 == 1;
            match kind {
                WORKSHOP => {
                    self.event(who, EV_WORKSHOP, 1);
                    if border {
                        self.event(who, EV_BORDER, 1);
                    }
                    let p = &mut self.p[who];
                    if border && p.has_comp(CP_BORDER) {
                        p.vp += 3;
                    }
                    if near_river && p.faction == NAVIGATORS {
                        p.vp += 2;
                        p.coins += 1;
                    }
                    if near_river && p.bonus == RB_RIVER {
                        p.vp += 2;
                    }
                    if p.palace_is(12) {
                        p.vp += 2;
                    }
                }
                GUILD => {
                    self.event(who, EV_GUILD, 1);
                    let p = &mut self.p[who];
                    if p.bonus == RB_GUILD {
                        p.vp += 3;
                    }
                    if p.palace_is(13) {
                        p.vp += 3;
                    }
                }
                SCHOOL => self.event(who, EV_SCHOOL, 1),
                UNIVERSITY | PALACE => self.event(who, EV_BIG, 1),
                _ => {}
            }
        }
        if self.phase >= PH_INCOME {
            let near = self.beside_one(MAXP, x);
            let n = self.n();
            let at = (0..n).find(|&i| self.order[i] as usize == who).unwrap();
            for k in 1..n {
                let q = self.order[(at + k) % n] as usize;
                let m = near & self.p[q].occ;
                if m != 0 {
                    let pw = self.power_sum(m);
                    let slot = (self.leech_head + self.leech_len) as usize % LEECH;
                    self.leech[slot] = (q as u8, pw);
                    self.leech_len += 1;
                }
            }
        }
        self.check_city(who, x);
    }

    /// Found a city if the group at `x` qualifies, or let it join its city.
    fn check_city(&mut self, who: usize, x: usize) {
        let g = self.group(who, bit(x));
        // the river hex of a Palace 14 city belongs to that city
        let river = if self.p[who].palace_is(14) { expand(g) & self.m().river } else { 0 };
        if (g | river) & self.city != 0 {
            self.city |= g;
        } else if self.is_city(who, g) {
            self.city |= g;
            self.found_city(who, x);
        }
    }

    fn check_all_cities(&mut self, who: usize) {
        for &g in self.groups(who).iter() {
            if g & self.city == 0 && self.is_city(who, g) {
                self.city |= g;
                self.found_city(who, g.trailing_zeros() as usize);
            }
        }
    }

    /// Palace 14: the buildings around river hex `r` if together they make a city.
    pub fn river_city(&self, who: usize, r: usize) -> Mask {
        if !self.p[who].palace_is(14) || self.city >> r & 1 == 1 {
            return 0;
        }
        let mut g = 0;
        for x in Bits(expand(bit(r)) & self.p[who].occ) {
            if g >> x & 1 == 0 {
                g |= self.group(who, bit(x));
            }
        }
        // a new city may not touch an old one, river hexes included
        if (g | expand(bit(r)) & self.m().river) & self.city != 0 {
            return 0;
        }
        if g != 0 && self.is_city(who, g) {
            g
        } else {
            0
        }
    }

    fn river_city_spots(&self, who: usize) -> Mask {
        if !self.p[who].palace_is(14) {
            return 0;
        }
        let mut out = 0;
        for r in Bits(expand(self.p[who].occ & !self.city) & self.m().river) {
            if self.river_city(who, r) != 0 {
                out |= bit(r);
            }
        }
        out
    }

    // ---- bridges ----
    /// Start hexes of the legal bridges in each direction.
    pub fn bridge_spots(&self, who: usize, land: bool) -> [Mask; BRIDGE_DIRS] {
        if self.p[who].bridges >= 3 + (self.white as usize == who) as u8 {
            return [0; BRIDGE_DIRS];
        }
        self.bridge_places(who, land)
    }

    /// The same for a bridge that is not one of the player's three.
    fn bridge_places(&self, who: usize, land: bool) -> [Mask; BRIDGE_DIRS] {
        let mut out = [0; BRIDGE_DIRS];
        let from = self.p[who].roots();
        let m = self.m();
        let land = land || self.p[who].faction == MOLES;
        for d in 0..BRIDGE_DIRS {
            let all = if land { m.bridge_any[d] } else { m.bridge_river[d] };
            out[d] = all & (from | bridge_from(from, d));
        }
        for &(i, j) in &self.bridge[..self.n_bridge as usize] {
            out[bridge_dir(i, j)] &= !bit(i as usize);
        }
        out
    }

    fn any_bridge(&self, who: usize, land: bool) -> bool {
        self.bridge_spots(who, land).iter().any(|&m| m != 0)
    }

    fn add_bridge(&mut self, who: usize, i: usize, d: usize) {
        let j = bridge_target(i, d).unwrap();
        let k = self.n_bridge as usize;
        self.bridge[k] = (i as u8, j as u8);
        self.bridge_owner[k] = who as u8;
        self.n_bridge += 1;
        self.p[who].bridges += 1;
        let occ = self.p[who].occ;
        if self.p[who].has_innov(IN_PONTE) {
            // a bridge that ends at a group makes it stronger
            for x in [i, j] {
                if occ >> x & 1 == 1 {
                    self.check_city(who, x);
                }
            }
        } else if occ >> i & 1 == 1 && occ >> j & 1 == 1 {
            self.check_city(who, i);
        }
    }

    // ---- terraform and build ----
    /// For each distance 0..=3: may a player with the goods of `p` (terraform fully,
    /// terraform and build, terraform part of the way)?
    fn spade_options(&self, p: &Player, free: u8, flags: u8, mode: u8) -> [(bool, bool, bool); 4] {
        self.spade_options_at(p, free, flags, mode, 0..=3)
    }

    /// The same, but only for the distances in `ds`.
    #[inline(always)]
    fn spade_options_at(&self, p: &Player, free: u8, flags: u8, mode: u8, ds: RangeInclusive<u8>) -> [(bool, bool, bool); 4] {
        // what the points of a jump bring at 30 and 40 is there for the spades
        let jump = self.mode_points(mode);
        let jumped = after_points(p, jump);
        let p1 = jumped.as_ref().unwrap_or(p);
        let buy = flags & SP_NOBUY == 0;
        let build = flags & (SP_BUILD | SP_LATE) != 0 && p.cnt[WORKSHOP] < SUPPLY[WORKSHOP];
        let (mode_tools, keep) = match mode {
            MODE_TUNNEL => (1, 0),
            MODE_FLIGHT => (0, 1),
            _ => (0, 0),
        };
        let mut out = [(false, false, false); 4];
        if keep > p.scholars as i16 {
            return out;
        }
        for d in ds {
            let extra = d.saturating_sub(free) as i16;
            let mut o = (false, false, false);
            if extra == 0 || buy {
                let tools = mode_tools + extra * p.spade_rate();
                o.0 = d > 0 && p1.can_pay(tools, 0, 0, keep);
                let gain = if p.faction == GOBLINS { 2 * d as i16 } else { 0 };
                // what those of the spades bring comes once they are paid: it
                // meets the price of the Workshop, and is not exchanged for it
                let (tool, coins) = self.spade_goods(p, jump, d);
                o.1 = build
                    && (extra > 0 || flags & SP_LATE == 0)
                    && p1.can_pay(tools + 1 - tool, (2 - gain - coins).max(0), 0, keep);
            }
            // partial: use up the free spades, or a single bought spade (a
            // second one is asked for afterwards)
            if d > free {
                o.2 = if free > 0 {
                    p1.can_pay(mode_tools, 0, 0, keep)
                } else {
                    buy && d >= 2 && p1.can_pay(mode_tools + p.spade_rate(), 0, 0, keep)
                };
            }
            out[d as usize] = o;
        }
        out
    }

    fn spade_targets(&self, who: usize, free: u8, flags: u8, mode: u8) -> Mask {
        let mut targets = self.targets(who, mode);
        if free == 0 && flags == SP_AFTER_TRANSFORM && mode == MODE_NORMAL && self.phase == PH_ACTION {
            // The importer verifies the exact Build/Skip pair and the search
            // is restricted to it. Check reach here without replaying a jump:
            // its cost and points are already in the displayed balances.
            let p = &self.p[who];
            if p.faction == MOLES {
                targets |= self.targets(who, MODE_TUNNEL);
            }
            if p.palace_is(9) {
                targets |= self.targets(who, MODE_FLIGHT);
            }
            targets &= self.terr[p.home as usize];
        }
        targets
    }

    /// What to do on `targets`, the hexes in reach in this mode.
    fn push_terraform(&self, who: usize, targets: Mask, free: u8, flags: u8, mode: u8, out: &mut Vec<u16>) {
        if targets == 0 {
            return;
        }
        let o = self.spade_options(&self.p[who], free, flags, mode);
        let Player { home, chrono, .. } = self.p[who];
        let lizard = self.lizard_spade(who, self.top());
        for t in 0..7u8 {
            let m = targets & self.terr[t as usize];
            if m == 0 {
                continue;
            }
            let (full, build, part) = o[spades_between(t, home) as usize];
            each(m, |x| {
                // the free Workshop may follow on the same hex
                if build || lizard && full && chrono >> x & 1 == 1 {
                    out.push((H_TB * N + x) as u16);
                }
                // Board Game Arena lets the land under an own projection change without a building
                if full {
                    out.push((H_T * N + x) as u16);
                }
                if part {
                    out.push((H_TP * N + x) as u16);
                }
            });
        }
    }

    /// Is there a hex to terraform or build on with these free spades and the goods of `p`?
    fn spades_usable(&self, who: usize, p: &Player, free: u8, flags: u8, mode: u8) -> bool {
        // a free spade is of use on any land in reach but that of home, and
        // most often there is some next to what the player has: nothing yet
        // for who has not chosen a home
        let next = expand(p.roots()) & self.m().land & !self.closed(who);
        if mode == MODE_NORMAL && free > 0 && next != 0 && next & !self.terr[p.home as usize] != 0 {
            return true;
        }
        let targets = self.spade_targets(who, free, flags, mode);
        if targets == 0 {
            return false;
        }
        let o = self.spade_options(p, free, flags, mode);
        (0..7u8).any(|t| {
            let (full, build, part) = o[spades_between(t, p.home) as usize];
            let m = targets & self.terr[t as usize];
            (build || full || part) && m != 0
        })
    }

    /// Is `t` the spade of the Lizards' bonus, with a Workshop at hand for their projection?
    fn lizard_spade(&self, who: usize, t: Task) -> bool {
        self.p[who].chrono != 0 && self.lizard_build(who, t).is_some()
    }

    /// The free Workshop of the Lizards that waits below the spade `t` of the same bonus:
    /// it may come before the spade.
    fn lizard_site(&self, who: usize, t: Task) -> Option<usize> {
        self.lizard_build(who, t).filter(|_| t.d == MODE_NORMAL && t.b & SP_MORE == 0)
    }

    /// Where that Workshop waits, if `t` is the spade of the same bonus: not one that is left of a
    /// city tile, for which another Workshop may still be waiting. `t` may be on the stack or not.
    fn lizard_build(&self, who: usize, t: Task) -> Option<usize> {
        let p = &self.p[who];
        if p.faction != LIZARDS {
            return None;
        }
        let k = self.tasks().iter().rposition(|x| *x != t)?;
        (self.phase == PH_ACTION
            && t.kind == T_SPADES
            && t.c == NONE
            && t.b & (SP_BUILD | SP_LATE | SP_NOBUY) == 0
            && self.stack[k].kind == T_LIZBUILD
            && self.stack[k].a == 0
            && p.cnt[WORKSHOP] < SUPPLY[WORKSHOP])
            .then_some(k)
    }

    /// Tunnel (Moles) or flight (Palace 9) that would be of use: (mode, action).
    fn jumps<'a>(&'a self, who: usize, p: &'a Player, free: u8, flags: u8) -> impl Iterator<Item = (u8, usize)> + 'a {
        // Board Game Arena allows them with the spades of a science bonus as well
        let on = matches!(self.phase, PH_ACTION | PH_SCIENCE) && flags & SP_NOMODE == 0;
        [(MODE_TUNNEL, A_TUNNEL, on && p.faction == MOLES), (MODE_FLIGHT, A_FLIGHT, on && p.palace_is(9))]
            .into_iter()
            .filter(move |x| x.2 && self.spades_usable(who, p, free, flags, x.0))
            .map(|x| (x.0, x.1))
    }

    /// Is there anything to do with these free spades, jumps included?
    fn spade_target(&self, who: usize, p: &Player, free: u8, flags: u8) -> bool {
        self.spades_usable(who, p, free, flags, MODE_NORMAL) || self.jumps(who, p, free, flags).next().is_some()
    }

    /// Terraform (and maybe build) on `x`. `plane` is H_TB, H_T or H_TP.
    fn terraform(&mut self, t: Task, plane: usize, x: usize, record: impl FnOnce(Payment)) {
        let who = t.who as usize;
        let free = t.a;
        let home = self.p[who].home;
        let from = self.terrain_at(x);
        let d = spades_between(from, home);
        if let Some(k) = self.lizard_site(who, t).filter(|_| plane == H_TB && d == 0) {
            // the free Workshop first: the spade waits
            self.stack.copy_within(k + 1..self.sp as usize, k);
            self.sp -= 1;
            self.push(t);
            return self.finish_workshop(who, x);
        }
        let steps = if plane == H_TP {
            free.max(1)
        } else {
            d
        };
        let extra = steps.saturating_sub(free) as i16;
        let mut tools = extra * self.p[who].spade_rate();
        let mut keep = 0;
        match t.d {
            MODE_TUNNEL => tools += 1,
            MODE_FLIGHT => keep = 1,
            _ => {}
        }
        let jump = self.mode_points(t.d);
        let (tool, coins) = self.spade_goods(&self.p[who], jump, steps);
        self.p[who].vp += jump;
        self.profit_goods(who);
        if steps > 0 {
            self.set_terrain(x, step_towards(from, home, steps));
            self.spades_used(who, steps);
        }
        let mut pending = if t.b & SP_MORE != 0 { NONE } else { t.c };
        if let Some(k) = self.lizard_build(who, t).filter(|_| plane == H_TB && self.p[who].chrono != 0) {
            record(self.p[who].pay(tools, 0, 0, keep));
            self.p[who].use_scholar(keep as u8);
            self.stack.copy_within(k + 1..self.sp as usize, k);
            self.sp -= 1;
            return self.finish_workshop(who, x);
        }
        if plane == H_TB {
            // part of its price may be among the goods that come below
            let paid = self.p[who].pay(tools + 1 - tool, 2 - coins, 0, keep);
            self.p[who].tools -= tool;
            self.p[who].coins -= coins;
            record(Payment { tools: tools + 1, coins: 2, ..paid });
            pending = x as u8;
        } else {
            record(self.p[who].pay(tools, 0, 0, keep));
        }
        self.profit_goods(who);
        self.p[who].use_scholar(keep as u8);
        // a Workshop on land that already fits ends the action: the free
        // spades are lost
        let left = if steps == 0 { 0 } else { free.saturating_sub(steps) };
        if t.d != MODE_NORMAL && self.top().kind == T_LIZBUILD && t.b & SP_BUILD == 0 {
            let below = &mut self.stack[self.sp as usize - 1];
            below.b = SP_NOMODE;
            below.c = x as u8;
        }
        if left > 0 {
            let late = if plane == H_T && t.b & (SP_BUILD | SP_LATE) != 0 { SP_LATE } else { 0 };
            let mode = if t.d == MODE_NORMAL { 0 } else { SP_NOMODE };
            let b = t.b & !(SP_BUILD | SP_LATE) | late | mode;
            self.push(Task { kind: T_SPADES, who: t.who, a: left, b, c: pending, d: MODE_NORMAL });
        } else if pending != NONE {
            self.finish_workshop(who, pending as usize);
        } else if plane == H_TP && free == 0 && d == 3 {
            self.push(Task { kind: T_SPADES, who: t.who, a: 0, b: SP_MORE, c: x as u8, d: MODE_NORMAL });
        }
    }

    /// Points for using a tunnel (Moles) or a flight (Palace 9).
    fn mode_points(&self, mode: u8) -> i16 {
        match mode {
            MODE_TUNNEL => 2 + self.n() as i16,
            MODE_FLIGHT => 5,
            _ => 0,
        }
    }

    fn finish_workshop(&mut self, who: usize, x: usize) {
        self.put(who, x, WORKSHOP, false);
        self.built(who, x, WORKSHOP);
    }

    // ---- upgrades ----
    fn near_opponent(&self, who: usize) -> Mask {
        self.adjacent(self.others(who))
    }

    /// Has the player a building of this kind that can be upgraded?
    pub(crate) fn own_kind(&self, who: usize, k: usize) -> bool {
        self.p[who].occ & !self.neutral & self.kinds[k] != 0
    }

    /// Is one of the own Workshops next to somebody else's building?
    pub(crate) fn guild_is_cheap(&self, who: usize) -> bool {
        self.p[who].occ & !self.neutral & self.kinds[WORKSHOP] & self.near_opponent(who) != 0
    }

    fn upgrade(&mut self, who: usize, x: usize, to: usize, free: bool, record: impl FnOnce(Payment)) {
        let from = match to {
            GUILD => WORKSHOP,
            SCHOOL | PALACE => GUILD,
            _ => SCHOOL,
        };
        if !free {
            let (t, mut c) = COST[to];
            if to == GUILD && self.near_opponent(who) >> x & 1 == 1 {
                c = GUILD_COINS_NEAR;
            }
            record(self.p[who].pay(t, c, 0, 0));
        }
        self.swap_building(who, x, from, to);
        self.stately(who, to);
        match to {
            SCHOOL | UNIVERSITY => self.task(T_COMP, who, 0, 0),
            PALACE => {
                self.p[who].palace_on = self.p[who].palace != 0;
                if self.p[who].palace_on {
                    self.palace_effect(who);
                } else {
                    self.task(T_PALACE, who, 0, 0);
                }
            }
            _ => {}
        }
        self.built(who, x, to);
    }

    /// One-time bonus of the palace tile just activated.
    fn palace_effect(&mut self, who: usize) {
        match self.p[who].palace {
            5 => self.task(T_COMP, who, 0, 0),
            8 => self.check_all_cities(who),
            10 => {
                self.p[who].gain_power(12);
                self.task(T_GAINBOOK, who, 2, 0);
            }
            11 => self.task(T_CITY, who, 0, 0),
            14 => {
                self.sail_up(who);
                self.sail_up(who);
            }
            15 => self.task(T_ORDER15, who, 0, 0),
            16 => self.task(T_PLACEGUILD, who, 0, 0),
            17 => self.p[who].vp += 10,
            20 => {
                self.p[who].gain_scholars(1);
                self.task(T_ADVANCE, who, 4, 0);
            }
            _ => {}
        }
    }

    // ---- tiles ----
    /// `seed`: a hex of the new city if its bridges count, else NONE.
    fn take_city(&mut self, who: usize, i: usize, bridges: u8) {
        self.city_left[i] -= 1;
        self.p[who].cities[i] += 1;
        self.p[who].vp += CITY_VP[i];
        self.event(who, EV_CITY, 1);
        self.city_founded(who, bridges);
        match self.p[who].faction {
            FELINES => {
                self.task(T_GAINBOOK, who, 1, 0);
                self.task(T_ADVANCE, who, 3, 0);
            }
            // two separate actions if the tile brings spades too
            LIZARDS if i == CT_SPADES => return self.task(T_ORDER15, who, 2, 0),
            LIZARDS => self.lizard_bonus(who),
            _ => {}
        }
        match i {
            CT_TOOLS => self.p[who].tools += 3,
            CT_SPADES => self.task(T_SPADES, who, 2, SP_BUILD),
            CT_BOOKS => self.task(T_GAINBOOK, who, 2, 0),
            CT_COINS => self.p[who].coins += 6,
            CT_LEVELS => {
                for d in (0..4).rev() {
                    self.advance(who, d, 1);
                }
            }
            CT_POWER => self.p[who].gain_power(8),
            CT_SCHOLAR => self.p[who].gain_scholars(1),
            _ => self.gain_lock(who),
        }
    }

    /// Lizards: 1 spade, then a free Workshop.
    fn lizard_bonus(&mut self, who: usize) {
        self.task(T_LIZBUILD, who, 0, 0);
        self.task(T_SPADES, who, 1, 0);
    }

    /// Something else is taken before the city tile of task `k`: the key of that city is there already.
    fn key_first(&mut self, who: usize, k: usize) {
        let t = &mut self.stack[k];
        if t.kind == T_CITY && t.a == 0 && t.who as usize == who {
            t.a = 1;
            self.p[who].keys += 1;
        }
    }

    /// The School or University that founds a city brings a competency as
    /// well, and the player says which comes first. It matters for C14, that
    /// pays for every city founded from then on.
    fn found_first(&self, who: usize) -> bool {
        let k = self.sp as usize;
        self.comp_left[CP_FOUND] > 0
            && k > 1
            && (self.stack[k - 2].kind, self.stack[k - 2].who as usize) == (T_COMP, who)
            && !self.p[who].has_comp(CP_FOUND)
    }

    fn take_competency(&mut self, who: usize, c: usize) {
        self.comp_left[c] -= 1;
        self.p[who].comps |= 1 << c;
        let place = self.comp_at[c] as usize;
        let (d, row) = (place / 3, place % 3);
        self.p[who].books[d] += row as u8;
        if self.p[who].faction == PHILOSOPHERS {
            self.p[who].books[d] += 1;
        }
        // Libellas: one book, one level and one of their own tiles besides
        let own = (self.p[who].libella != 0) as u8;
        self.p[who].books[d] += own;
        match c {
            CP_ONCE => {
                self.p[who].tools += 1;
                self.p[who].vp += 5;
                self.p[who].coins += 2;
            }
            CP_SPADES => {
                if self.phase == PH_SETUP {
                    self.p[who].start_spades += 2;
                } else {
                    self.task(T_SPADES, who, 2, SP_BUILD);
                }
            }
            CP_ANNEX => self.p[who].annex += 2,
            // Inventors of the Desert may use their spade before the Tower
            CP_TOWER if self.phase == PH_SETUP && self.p[who].faction == INVENTORS && self.p[who].start_spades > 0 => {
                self.task(T_ORDER15, who, 1, 0)
            }
            CP_TOWER => self.task(T_NEUTRAL, who, TOWER as u8, 0),
            CP_LOCK => {
                self.gain_lock(who);
                self.task(T_GAINBOOK, who, 1, 0);
            }
            CP_CHRONO => {
                self.p[who].tools += 1;
                self.p[who].gain_power(6);
                let spade = self.phase == PH_SETUP && self.p[who].faction == INVENTORS && self.p[who].start_spades > 0;
                let (kind, a) = if spade { (T_ORDER15, 7) } else { (T_CHRONO, 0) };
                self.task(kind, who, a, 0);
            }
            CP_REACH => self.p[who].tools += 1,
            _ => {}
        }
        if own > 0 {
            self.task(T_LIBELLA, who, 0, 0);
        }
        self.advance(who, d, 3 - row as u8 + own);
    }

    /// (books of each discipline that must be paid, books of any discipline, coins)
    pub fn innovation_cost(&self, who: usize, i: usize) -> Option<([u8; 4], u8, i16)> {
        self.class_cost(who, self.innov_at[i])
    }

    /// The same for a cost class.
    fn class_cost(&self, who: usize, class: u8) -> Option<([u8; 4], u8, i16)> {
        let p = &self.p[who];
        if class == NONE || p.n_innov >= 3 {
            return None;
        }
        let mut fixed = [0u8; 4];
        let mut any;
        if class < 4 {
            fixed[class as usize] = 2;
            any = 3;
        } else {
            let first = 2 * (class as usize - 4);
            fixed[first] = 2;
            fixed[first + 1] = 2;
            any = 1;
        }
        any += match p.n_innov {
            0 => 0,
            1 => (p.home != WASTELAND) as u8,
            _ => 2,
        };
        Some((fixed, any, self.innovation_coins(who)))
    }

    fn innovation_coins(&self, who: usize) -> i16 {
        if self.has_palace(who) { 0 } else { 5 }
    }

    /// Does the player own a Palace on the map (needed to skip the 5 coins)?
    fn has_palace(&self, who: usize) -> bool {
        self.count_kind(who, PALACE) > 0
    }

    pub fn can_innovate(&self, who: usize, i: usize) -> bool {
        self.innov_at[i] != NONE && self.can_pay_innovation(who, self.innov_at[i])
    }

    /// Can a player pay for an innovation tile of this cost class?
    pub fn can_pay_innovation(&self, who: usize, class: u8) -> bool {
        self.pays_innovation(who, &self.p[who], class)
    }

    /// The same with the goods of `p`.
    fn pays_innovation(&self, who: usize, p: &Player, class: u8) -> bool {
        match self.class_cost(who, class) {
            None => false,
            Some((fixed, any, coins)) => {
                (0..4).all(|d| p.books[d] >= fixed[d])
                    && p.books_total() >= fixed.iter().sum::<u8>() + any
                    && p.can_pay(0, coins, 0, 0)
            }
        }
    }

    /// How many books a player lacks for a tile of this cost class.
    pub fn books_missing(&self, who: usize, class: u8) -> u8 {
        let Some((fixed, any, _)) = self.class_cost(who, class) else { return NONE };
        let b = &self.p[who].books;
        let short: u8 = (0..4).map(|d| fixed[d].saturating_sub(b[d])).sum();
        let rest: u8 = (0..4).map(|d| b[d].saturating_sub(fixed[d])).sum();
        short + any.saturating_sub(rest)
    }

    /// The kinds of tasks that wait for a player, a bit for each.
    pub fn open_tasks(&self, who: usize) -> u32 {
        self.tasks().iter().filter(|t| t.who as usize == who).fold(0, |m, t| m | 1 << t.kind)
    }

    fn take_innovation(&mut self, who: usize, i: usize) {
        self.p[who].innov |= 1 << i;
        self.p[who].n_innov += 1;
        self.event(who, EV_INNOVATION, 1);
        let occ = self.p[who].occ;
        match i {
            IN_DEUS => {
                self.task(T_GAINBOOK, who, 1, 0);
                for d in (0..4).rev() {
                    self.advance(who, d, 1);
                }
            }
            IN_ARCH => {
                let shapes = (0..KINDS).filter(|&k| occ & self.kinds[k] != 0).count() as u8;
                self.p[who].vp += 10;
                self.task(T_ADVANCE, who, shapes, 0);
            }
            IN_CENSUS => {
                self.p[who].vp += match occ.count_ones() {
                    0..=6 => 0,
                    7..=8 => 8,
                    9..=10 => 12,
                    _ => 18,
                }
            }
            IN_COLLEGE => self.p[who].vp += 5 * self.count_kind(who, SCHOOL) as i16,
            IN_COMMS => {
                self.p[who].vp += match self.groups(who).len() {
                    0..=3 => 0,
                    4 => 8,
                    5 => 12,
                    _ => 18,
                }
            }
            IN_LEAGUE => self.p[who].vp += 5 * self.p[who].city_count() as i16,
            IN_LIBRARY => {
                let mut s = self.p[who].sci;
                s.sort_unstable();
                self.p[who].vp += (s[2] + s[3]) as i16;
            }
            IN_SEWER => self.p[who].vp += 2 * self.count_kind(who, WORKSHOP) as i16,
            IN_STEAM => {
                self.p[who].gain_scholars(1);
                self.terra_up(who);
                self.sail_up(who);
            }
            IN_STEEL => {
                let mut k = 0;
                for b in 0..self.n_bridge as usize {
                    let (a, c) = self.bridge[b];
                    if self.bridge_owner[b] as usize == who && (occ >> a | occ >> c) & 1 == 1 {
                        k += 1;
                    }
                }
                self.p[who].vp += [0, 8, 12, 18][k.min(3)];
            }
            IN_WORKSHOP => self.task(T_NEUTRAL, who, WORKSHOP as u8, 0),
            IN_GUILD => self.task(T_NEUTRAL, who, GUILD as u8, 0),
            IN_SCHOOL => {
                self.task(T_COMP, who, 0, 0);
                self.task(T_NEUTRAL, who, SCHOOL as u8, 0);
            }
            IN_UNIVERSITY => self.task(T_NEUTRAL, who, UNIVERSITY as u8, 0),
            IN_PALACE => {
                self.p[who].add_tokens(2);
                self.task(T_NEUTRAL, who, PALACE as u8, 0);
            }
            IN_MONUMENT => {
                self.p[who].vp += 7;
                self.task(T_NEUTRAL, who, MONUMENT as u8, 0);
            }
            IN_PONTE => {
                // the bridges can make cities, once the White Bridge stands
                self.task(T_BRIDGE, who, 2, 1);
            }
            IN_METROPOLIS => self.p[who].vp += self.metropolis(who),
            IN_CONSTITUTION => self.p[who].vp += self.power_sum(occ) as i16,
            _ => {}
        }
    }

    /// (tools, scholars) for a neutral building `d` spades from home terrain.
    fn neutral_cost(&self, who: usize, d: u8, mode: u8) -> (i16, i16) {
        let tools = d as i16 * self.p[who].spade_rate();
        match mode {
            MODE_TUNNEL => (tools + 1, 0),
            MODE_FLIGHT => (tools, 1),
            _ => (tools, 0),
        }
    }

    /// Hexes where a neutral building can go. Missing spades must be bought
    /// with tools, which is not possible before the first round.
    fn neutral_spots(&self, who: usize, mode: u8) -> Mask {
        let p = &self.p[who];
        let targets = self.targets(who, mode);
        let mut out = 0;
        if targets == 0 || mode == MODE_FLIGHT && p.scholars == 0 {
            return 0;
        }
        for t in 0..7u8 {
            let d = spades_between(t, p.home);
            let (tools, keep) = self.neutral_cost(who, d, mode);
            if (d == 0 || self.phase != PH_SETUP) && p.can_pay(tools, 0, 0, keep) {
                out |= targets & self.terr[t as usize];
            }
        }
        out
    }

    /// Tunnel or flight for a neutral building: (mode, action).
    fn neutral_modes(&self, who: usize) -> impl Iterator<Item = (u8, usize)> + '_ {
        let p = &self.p[who];
        let on = self.phase == PH_ACTION;
        [(MODE_TUNNEL, A_TUNNEL, on && p.faction == MOLES), (MODE_FLIGHT, A_FLIGHT, on && p.palace_is(9))]
            .into_iter()
            .filter(move |x| x.2 && self.neutral_spots(who, x.0) != 0)
            .map(|x| (x.0, x.1))
    }

    // ---- legal actions ----
    pub fn legal(&self, out: &mut Vec<u16>) {
        out.clear();
        let t = self.top();
        let who = t.who as usize;
        let hex = |out: &mut Vec<u16>, plane: usize, m: Mask| {
            for x in Bits(m) {
                out.push((plane * N + x) as u16);
            }
        };
        match t.kind {
            T_DRAFT => self.legal_draft(who, t.a, out),
            T_PLACE => {
                let spots = self.terr[self.p[who].home as usize] & !self.developed();
                if t.a == 1 {
                    hex(out, H_PLACE, spots);
                } else {
                    let p = &self.p[who];
                    if p.start_ws < 2 {
                        hex(out, H_TB, spots);
                    }
                    if p.faction == OMAR && !p.start_tower {
                        hex(out, H_PLACE, spots);
                    }
                }
            }
            T_MAIN => self.legal_main(who, out),
            T_LEECH | T_KEY => {
                out.push(A_YES as u16);
                out.push(A_SKIP as u16);
            }
            T_GAINBOOK => (t.b as usize..4).for_each(|d| out.push((A_GAIN + d) as u16)),
            T_PAYBOOK => {
                let b = &self.p[who].books;
                for d in t.b as usize..4 {
                    if b[d] > 0 && b[d..].iter().sum::<u8>() >= t.a {
                        out.push((A_PAY + d) as u16);
                    }
                }
            }
            T_ADVANCE | T_ADVONE => {
                for d in 0..4 {
                    if self.can_advance(who, d) {
                        out.push((A_DISC + d) as u16);
                    }
                }
            }
            T_CITY => {
                (0..XCITY).filter(|&i| self.city_left[i] > 0).for_each(|i| out.push(CITIES.act(i) as u16));
                if self.found_first(who) {
                    out.push(COMPS.act(CP_FOUND) as u16);
                }
            }
            T_COMP => {
                for c in 0..XCOMP {
                    if self.comp_left[c] > 0 && !self.p[who].has_comp(c) {
                        out.push(COMPS.act(c) as u16);
                    }
                }
            }
            T_PALACE => (1..=XPALACES).filter(|&i| self.palaces >> i & 1 == 1).for_each(|i| out.push(PALACES.act(i - 1) as u16)),
            T_SPADES if t.b & SP_MORE != 0 => {
                out.push((H_TP * N + t.c as usize) as u16);
                out.push(A_SKIP as u16);
            }
            T_SPADES => {
                self.push_terraform(who, self.spade_targets(who, t.a, t.b, t.d), t.a, t.b, t.d, out);
                if t.d == MODE_NORMAL {
                    if let Some(k) = self.lizard_site(who, t) {
                        hex(out, H_TB, self.lizard_spots(who, self.stack[k]));
                    }
                    out.extend(self.jumps(who, &self.p[who], t.a, t.b).map(|x| x.1 as u16));
                    out.push(A_SKIP as u16);
                }
            }
            T_NEUTRAL => {
                hex(out, H_PLACE, self.neutral_spots(who, t.d));
                if t.d == MODE_NORMAL {
                    out.extend(self.neutral_modes(who).map(|x| x.1 as u16));
                    out.push(A_SKIP as u16);
                }
            }
            T_FREEGUILD => {
                hex(out, H_GUILD, self.kinds[WORKSHOP] & self.p[who].occ & !self.neutral);
                if t.b == 1 {
                    out.push(A_SKIP as u16);
                }
            }
            T_DOWN => hex(out, H_DOWN, self.kinds[SCHOOL] & self.p[who].occ & !self.neutral),
            T_PLACEGUILD => {
                hex(out, H_PLACE, self.terr[self.p[who].home as usize] & !self.developed());
                out.push(A_SKIP as u16);
            }
            T_BRIDGE => {
                for (d, m) in self.bridges_for(who, t.a).into_iter().enumerate() {
                    hex(out, H_BRIDGE + d, m);
                }
                if t.b == 1 {
                    out.push(A_SKIP as u16);
                }
            }
            T_ORDER15 => {
                out.push(A_FIRST as u16);
                out.push((A_FIRST + 1) as u16);
            }
            T_CHRONO => {
                hex(out, H_PLACE, self.chrono_spots(who));
                out.push(A_SKIP as u16);
            }
            T_LIBELLA => (0..NLIBELLA)
                .filter(|&i| self.p[who].libella >> i & 1 == 1)
                .for_each(|i| out.push((A_LIBELLA + i) as u16)),
            T_FUTURE => (0..3u8)
                .filter(|i| !self.p[who].future.contains(i))
                .for_each(|i| out.push((A_FUTURE + i as usize) as u16)),
            T_LIZBUILD => {
                hex(out, H_TB, self.lizard_spots(who, t));
                if t.d == MODE_NORMAL {
                    if self.lizard_flight(who, t) {
                        out.push(A_FLIGHT as u16);
                    }
                    out.push(A_SKIP as u16);
                }
            }
            _ => {}
        }
    }

    /// Hexes for the Lizards' free Workshop.
    fn lizard_spots(&self, who: usize, t: Task) -> Mask {
        if t.a == 1 {
            return self.home_spots(who);
        }
        let flown = if t.c != NONE { bit(t.c as usize) & !self.occupied() } else { 0 };
        (self.targets(who, t.d) | flown) & self.terr[self.p[who].home as usize]
    }

    fn lizard_flight(&self, who: usize, t: Task) -> bool {
        let p = &self.p[who];
        t.a == 0
            && t.b & SP_NOMODE == 0
            && p.palace_is(9)
            && p.scholars > 0
            && self.targets(who, MODE_FLIGHT) & self.terr[p.home as usize] != 0
    }

    fn legal_draft(&self, who: usize, pick: u8, out: &mut Vec<u16>) {
        let stage = draft_picker(self.cfg, pick as usize).unwrap().1;
        let p = &self.p[who];
        if stage != STAGE_BONUS && p.home == NONE {
            (0..7).filter(|&c| self.colors >> c & 1 == 1).for_each(|c| out.push((A_COLOR + c) as u16));
        }
        if self.cfg.draft == DRAFT_STANDARD {
            return;
        }
        if stage != STAGE_BONUS {
            if p.faction == NONE {
                (0..XFACTIONS).filter(|&f| self.factions >> f & 1 == 1).for_each(|f| out.push(FACTIONS.act(f) as u16));
            }
            if p.palace == 0 {
                (1..=XPALACES).filter(|&i| self.palaces >> i & 1 == 1).for_each(|i| out.push(PALACES.act(i - 1) as u16));
            }
        }
        if stage != STAGE_PARTS && p.bonus == NONE {
            (0..XBONUS).filter(|&b| self.bonus >> b & 1 == 1).for_each(|b| out.push(BONUSES.act(b) as u16));
        }
    }

    /// What `who` could do as a main action, were it their turn; added to `out`.
    pub fn legal_main(&self, who: usize, out: &mut Vec<u16>) {
        self.main_acts(who, self.targets(who, MODE_NORMAL), out);
    }

    /// The same; `land`: the hexes in reach.
    fn main_acts(&self, who: usize, land: Mask, out: &mut Vec<u16>) {
        let p = &self.p[who];
        let hex = |out: &mut Vec<u16>, plane: usize, m: Mask| each(m, |x| out.push((plane * N + x) as u16));
        // terraform and build with tools
        self.push_terraform(who, land, 0, SP_BUILD, MODE_NORMAL, out);
        out.extend(self.jumps(who, p, 0, SP_BUILD).map(|x| x.1 as u16));
        for plane in [H_GUILD, H_SCHOOL, H_PALACE, H_UNIV] {
            hex(out, plane, self.upgrades(who, p, plane));
        }
        for act in [A_SAIL, A_TERRA] {
            if self.can_step(who, p, act) {
                out.push(act as u16);
            }
        }
        // innovations
        if p.n_innov < 3 && p.books_total() >= 5 {
            for i in 0..XINNOV {
                if self.innov_at[i] != NONE && self.pays_innovation(who, p, self.innov_at[i]) {
                    out.push(INNOVS.act(i) as u16);
                }
            }
        }
        // scholars
        if p.scholars > 0 {
            for k in 0..12 {
                if self.can_send(k) {
                    out.push((A_SCHOLAR + k) as u16);
                }
            }
        }
        // power actions, also for their own sake
        // a Lock Breaker opens a space that has been used
        let unlock = self.can_unlock(who);
        for k in 0..6 {
            if self.can_power(p, k, unlock) {
                out.push((A_POWER + k) as u16);
            }
        }
        // book actions
        for &k in &self.book_actions {
            if self.can_book(who, p, k as usize, unlock) {
                out.push(BOOKS.act(k as usize) as u16);
            }
        }
        // special actions
        each(p.specials() as Mask, |s| {
            if self.special_ok(who, p, s, unlock) {
                out.push(SPECIALS.act(s) as u16);
            }
        });
        // annexes and cities across a river hex
        if p.annex > 0 {
            hex(out, H_ANNEX, p.occ & !self.annex);
        }
        hex(out, H_PLACE, self.river_city_spots(who));
        // free conversions, only in canonical order
        each((p.conversions() >> self.conv_min << self.conv_min) as Mask, |c| out.push((A_CONV + c) as u16));
        // pass (also as the second action of the Psychics)
        if self.round < 6 {
            (0..XBONUS).filter(|&b| self.bonus >> b & 1 == 1).for_each(|b| out.push(PASSES.act(b) as u16));
        } else {
            out.push(A_LAST as u16);
        }
    }

    /// Is `act` a main action for `who`, whose turn it is, with the goods of `p`? The same as to
    /// look for it in `legal_main`, but without working out all the others.
    pub(crate) fn may(&self, who: usize, p: &Player, act: usize) -> bool {
        debug_assert!(self.top().kind == T_MAIN && self.to_move() == who);
        if act < G0 {
            let (plane, x) = (act / N, act % N);
            let there = match plane {
                H_TB | H_T | H_TP => return self.may_terraform(who, p, plane, x),
                H_GUILD | H_SCHOOL | H_PALACE | H_UNIV => self.upgrades(who, p, plane),
                H_ANNEX if p.annex > 0 => p.occ & !self.annex,
                H_PLACE => self.river_city_spots(who),
                _ => 0,
            };
            return there >> x & 1 == 1;
        }
        if let Some(i) = INNOVS.of(act) {
            return self.innov_at[i] != NONE && self.pays_innovation(who, p, self.innov_at[i]);
        }
        if let Some(k) = BOOKS.of(act) {
            return self.book_actions.contains(&(k as u8)) && self.can_book(who, p, k, self.can_unlock(who));
        }
        if let Some(s) = SPECIALS.of(act) {
            return self.special_ok(who, p, s, self.can_unlock(who));
        }
        match act {
            A_SAIL | A_TERRA => self.can_step(who, p, act),
            A_TUNNEL | A_FLIGHT => self.jumps(who, p, 0, SP_BUILD).any(|x| x.1 == act),
            A_SCHOLAR..A_POWER => p.scholars > 0 && self.can_send(act - A_SCHOLAR),
            A_POWER..A_BOOK => self.can_power(p, act - A_POWER, self.can_unlock(who)),
            A_CONV..A_TUNNEL => act - A_CONV >= self.conv_min as usize && p.conversions() >> (act - A_CONV) & 1 == 1,
            A_LAST => self.round >= 6,
            _ => self.round < 6 && PASSES.of(act).is_some_and(|b| self.bonus >> b & 1 == 1),
        }
    }

    fn may_terraform(&self, who: usize, p: &Player, plane: usize, x: usize) -> bool {
        // most often it touches something the player has
        let near = NEXT_TO[x] & p.roots() != 0 && self.m().land & !self.closed(who) & bit(x) != 0;
        if !near && self.targets(who, MODE_NORMAL) >> x & 1 == 0 {
            return false;
        }
        let d = spades_between(self.terrain_at(x), p.home);
        let (full, build, part) = self.spade_options_at(p, 0, SP_BUILD, MODE_NORMAL, d..=d)[d as usize];
        [build, full, part][plane]
    }

    /// Does `who`, whose turn it is, have more than one main action for sure? A quick look: false
    /// says nothing.
    pub(crate) fn has_choice(&self, who: usize) -> bool {
        let p = &self.p[who];
        // besides passing: a scholar for a level, or a conversion
        p.scholars > 0 || p.conversions() >> self.conv_min != 0
    }

    /// The own buildings that could become a building `to`, whatever it takes.
    fn upgradable(&self, p: &Player, to: usize) -> Mask {
        let from = match to {
            GUILD => WORKSHOP,
            SCHOOL | PALACE => GUILD,
            _ => SCHOOL,
        };
        if p.cnt[to] < SUPPLY[to] { p.occ & !self.neutral & self.kinds[from] } else { 0 }
    }

    /// Buildings that the goods of `p` can turn into what `plane` stands for.
    fn upgrades(&self, who: usize, p: &Player, plane: usize) -> Mask {
        let to = match plane {
            H_GUILD => GUILD,
            H_SCHOOL => SCHOOL,
            H_PALACE => PALACE,
            _ => UNIVERSITY,
        };
        let own = self.upgradable(p, to);
        let (tools, coins) = COST[to];
        if own == 0 {
            0
        } else if p.can_pay(tools, coins, 0, 0) {
            own
        } else if to == GUILD && p.can_pay(tools, GUILD_COINS_NEAR, 0, 0) {
            own & self.near_opponent(who)
        } else {
            0
        }
    }

    /// A step in sailing or terraforming.
    fn can_step(&self, who: usize, p: &Player, act: usize) -> bool {
        p.scholars > 0
            && if act == A_SAIL {
                p.sail < 3 && p.can_pay(0, 4, 0, 1)
            } else {
                p.tf < 2 && p.can_pay(1, self.terra_coins(who), 0, 1)
            }
    }

    /// Is there room for a scholar at `k` (discipline * 3 + 0 for 3 levels, 1 for 2, 2 for 1)?
    fn can_send(&self, k: usize) -> bool {
        match k % 3 {
            0 => self.slots[k / 3] & 1 == 0,
            1 => self.slots[k / 3] & 0b1110 != 0b1110,
            _ => true,
        }
    }

    /// `unlock`: a Lock Breaker can open a space that has been used.
    fn can_power(&self, p: &Player, k: usize, unlock: bool) -> bool {
        let discount = (p.faction == ILLUSIONISTS) as i16;
        (self.used_power >> k & 1 == 0 || unlock) && p.can_pay(0, 0, POWER_COST[k] as i16 - discount, 0)
    }

    fn can_book(&self, who: usize, p: &Player, k: usize, unlock: bool) -> bool {
        (self.used_book >> k & 1 == 0 || unlock) && p.books_total() >= BOOK_COST[k] && self.book_aim(who, p, k)
    }

    pub(crate) fn terra_coins(&self, who: usize) -> i16 {
        if self.p[who].home == PLAINS {
            1
        } else {
            5
        }
    }

    /// Is there something for a book action to do? The Mechas are rewarded for
    /// any of them, but two need their target first.
    pub fn book_target(&self, who: usize, k: usize) -> bool {
        self.book_aim(who, &self.p[who], k)
    }

    /// The same with the goods of `p`.
    fn book_aim(&self, who: usize, p: &Player, k: usize) -> bool {
        let ok = match k {
            BA_LEVELS => self.can_advance_any(who),
            BA_GUILD => self.own_kind(who, WORKSHOP) && p.cnt[GUILD] < SUPPLY[GUILD],
            BA_VP => self.count_kind(who, GUILD) > 0,
            BA_SPADES => self.spade_target(who, p, 3, SP_BUILD),
            BA_SCHOLAR => p.scholars_left() > 0,
            BA_WORKSHOPS => self.count_kind(who, WORKSHOP) > 0,
            BA_HOME => p.cnt[WORKSHOP] < SUPPLY[WORKSHOP] && self.home_spots(who) != 0,
            _ => true,
        };
        ok || p.faction == MECHAS && !matches!(k, BA_GUILD | BA_HOME)
    }

    fn special_ok(&self, who: usize, p: &Player, s: usize, unlock: bool) -> bool {
        if p.used >> s & 1 == 1 && !unlock {
            return false;
        }
        match s {
            S_BONUS_SPADE => p.bonus == RB_SPADE && self.spade_target(who, p, 1, SP_BUILD),
            S_BONUS_BRIDGE => p.bonus == RB_BRIDGE && self.any_bridge(who, false),
            S_BONUS_LEVEL => p.bonus == RB_LEVEL && self.can_advance_any(who),
            S_PAL_TOOLS => p.palace_is(1),
            S_PAL_SPADES => p.palace_is(2) && self.spade_target(who, p, 2, SP_BUILD),
            S_PAL_DOWN => {
                p.palace_is(3)
                    && p.cnt[GUILD] < SUPPLY[GUILD]
                    && p.occ & !self.neutral & self.kinds[SCHOOL] != 0
            }
            S_PAL_GUILD => p.palace_is(4) && p.cnt[GUILD] < SUPPLY[GUILD] && self.own_kind(who, WORKSHOP),
            S_PAL_LEVELS => p.palace_is(6) && self.can_advance_any(who),
            S_PAL_BOOK => p.palace_is(13),
            S_DEUS => p.has_innov(IN_DEUS) && self.spade_target(who, p, 1, SP_BUILD),
            S_PROF => p.has_innov(IN_PROF),
            S_COMP_POWER => p.has_comp(CP_POWER),
            S_PHILO => p.faction == PHILOSOPHERS,
            S_PSYCH => p.faction == PSYCHICS,
            S_MOLE_BRIDGE => p.faction == MOLES && p.can_pay(1, 0, 0, 0) && self.any_bridge(who, true),
            S_BONUS_CHRONO => p.bonus == RB_CHRONO && p.scholars_left() > 0 && self.chrono_places(who) != 0,
            S_GUILDS => p.has_comp(CP_GUILDS) && self.count_kind(who, GUILD) > 0,
            _ => false,
        }
    }

    // ---- transitions ----
    /// Apply a legal action.
    pub fn apply(&mut self, act: usize) {
        if act >= PATCH {
            assert!(self.patch(act), "impossible conversion");
            if act >> 13 & 1 == 0 && act >> 5 & 31 >= P_DROP {
                self.settle();
            }
            return;
        }
        self.apply_choice(act, |_| {});
        self.settle();
    }

    /// Conversions as `patch_code` tells them: now, or noted for the end of
    /// the turn. False if they are not possible.
    pub fn patch(&mut self, act: usize) -> bool {
        if act >> 13 & 1 == 1 {
            let k = self.n_late as usize;
            if k < LATE {
                self.late[k] = act as u16;
                self.n_late += 1;
            }
            return k < LATE;
        }
        let (who, kind) = (act >> 10 & 7, act >> 5 & 31);
        if kind == P_DROP {
            let t = self.top();
            let some = t.who as usize == who && matches!(t.kind, T_ADVANCE | T_ADVONE | T_GAINBOOK);
            if some {
                self.pop();
            }
            return some;
        }
        if kind == P_SWAP {
            let k = self.sp as usize;
            let below = |t: &Task| t.who as usize == who && matches!(t.kind, T_CITY | T_COMP | T_PALACE);
            let Some(j) = self.stack[..k.max(1) - 1].iter().rposition(below) else { return false };
            self.key_first(who, k - 1);
            self.stack[j..k].rotate_left(1);
            return true;
        }
        if kind >= P_RIVER {
            let x = 32 * (kind - P_RIVER) + (act & 31);
            if x >= N || self.river_city_spots(who) >> x & 1 == 0 {
                return false;
            }
            let g = self.river_city(who, x);
            self.city |= g | bit(x);
            self.p[who].begin_action();
            self.found_city(who, x);
            return true;
        }
        let p = &mut self.p[who];
        if (0..act & 31).any(|_| p.exchange(kind).is_none()) {
            return false;
        }
        // in the middle of an action: what is there now can be used up
        if p.old[0] != NONE {
            p.begin_action();
        }
        true
    }

    /// The player to move after a free conversion in the main phase of the turn, which goes on: `apply` changes
    /// nothing else, but for what the conversions are for, and the tiles of Futurists whose points have come.
    pub(crate) fn traded(&self, act: usize) -> Player {
        let mut p = self.p[self.to_move()];
        p.exchange(act - A_CONV).expect("impossible conversion");
        p.end_action();
        p
    }

    /// `apply`, but if the turn is over with it, that is where it stops: true
    /// then. `go_on` does the rest.
    pub fn apply_held(&mut self, act: usize) -> bool {
        if act >= PATCH {
            assert!(self.patch(act), "impossible patch");
        } else {
            self.apply_choice(act, |_| {});
        }
        self.settle_to(true);
        self.top().kind == T_ENDTURN
    }

    pub fn go_on(&mut self) {
        self.settle();
    }

    /// Does a patch wait for the end of the turn?
    pub fn has_late(&self) -> bool {
        self.n_late > 0
    }

    /// Patches that wait for the end of the turn are gone.
    pub fn forget_late(&mut self) {
        self.n_late = 0;
    }

    /// Trace a single recommendation on a copy, without resolving the
    /// following tasks. This uses the same prices, discounts and timing as
    /// play. The empty callback in the search path compiles away.
    pub(crate) fn payment(&self, act: usize) -> Option<Payment> {
        let mut cost = Payment::default();
        self.clone().apply_choice(act, |paid| cost = paid);
        (cost != Payment::default()).then_some(cost)
    }

    /// Coins this choice gets by exchanging power, tools or books one for one.
    pub fn exchanged(&self, act: usize) -> i16 {
        match act.wrapping_sub(A_CONV) {
            C_PW_COIN | C_TOOL_COIN | C_BOOK_COIN..NCONV => 1,
            _ => self.payment(act).map_or(0, |p| p.power_coin + p.tool_coin),
        }
    }

    fn apply_choice(&mut self, act: usize, record: impl FnOnce(Payment)) {
        let t = self.pop();
        let who = t.who as usize;
        let (plane, x) = if act < G0 { (act / N, act % N) } else { (PLANES, 0) };
        match t.kind {
            T_DRAFT => self.apply_draft(who, t.a, act),
            T_PLACE => {
                if t.a == 1 {
                    self.put(who, x, UNIVERSITY, false);
                    // An imported table can already have resolved this choice.
                    // The Futurists' projection comes before it.
                    if self.p[who].comps == 0 && self.futurists().is_none() {
                        self.task(T_COMP, who, 0, 0);
                    }
                } else if plane == H_TB {
                    self.put(who, x, WORKSHOP, false);
                    self.p[who].start_ws += 1;
                } else {
                    self.put(who, x, TOWER, true);
                    self.p[who].start_tower = true;
                }
            }
            T_MAIN => self.apply_main(t, act, plane, x, record),
            T_LEECH => {
                if act == A_YES {
                    self.p[who].gain_power(t.a);
                    self.p[who].vp -= t.a as i16 - 1;
                }
            }
            T_KEY => {
                if act == A_YES {
                    self.p[who].keys -= 1;
                    self.level_up(who, t.a as usize);
                    self.advance(who, t.a as usize, t.b - 1);
                }
            }
            T_GAINBOOK => {
                let d = act - A_GAIN;
                self.p[who].books[d] += 1;
                self.push(Task { a: t.a - 1, b: d as u8, ..t });
            }
            T_PAYBOOK => {
                let d = act - A_PAY;
                self.p[who].books[d] -= 1;
                self.push(Task { a: t.a - 1, b: d as u8, ..t });
            }
            T_ADVANCE => {
                self.push(Task { a: t.a - 1, ..t });
                self.advance(who, act - A_DISC, 1);
            }
            T_ADVONE => self.advance(who, act - A_DISC, t.a),
            T_CITY => match CITIES.of(act) {
                Some(i) => {
                    self.p[who].keys += 1 - t.a;
                    // cities founded together: all their keys are there
                    (0..self.sp as usize).for_each(|k| self.key_first(who, k));
                    self.take_city(who, i, t.b)
                }
                None => {
                    // the tile first: it counts for this city
                    self.pop();
                    self.push(t);
                    self.key_first(who, self.sp as usize - 1);
                    self.take_competency(who, CP_FOUND);
                }
            },
            T_COMP => self.take_competency(who, COMPS.of(act).unwrap()),
            T_PALACE => {
                let tile = PALACES.of(act).unwrap() + 1;
                self.palaces &= !(1 << tile);
                self.p[who].palace = tile as u8;
                self.p[who].palace_on = true;
                self.palace_effect(who);
            }
            T_SPADES => match act {
                A_SKIP => {
                    if t.c != NONE && t.b & SP_MORE == 0 {
                        self.finish_workshop(who, t.c as usize);
                    }
                }
                A_TUNNEL => self.push(Task { d: MODE_TUNNEL, ..t }),
                A_FLIGHT => self.push(Task { d: MODE_FLIGHT, ..t }),
                _ => self.terraform(t, plane, x, record),
            },
            T_NEUTRAL => match act {
                A_SKIP => {}
                A_TUNNEL => self.push(Task { d: MODE_TUNNEL, ..t }),
                A_FLIGHT => self.push(Task { d: MODE_FLIGHT, ..t }),
                _ => {
                    let d = spades_between(self.terrain_at(x), self.p[who].home);
                    let (tools, keep) = self.neutral_cost(who, d, t.d);
                    record(self.p[who].pay(tools, 0, 0, keep));
                    self.p[who].use_scholar(keep as u8);
                    self.p[who].vp += self.mode_points(t.d);
                    if d > 0 {
                        self.set_terrain(x, self.p[who].home);
                        self.spades_used(who, d);
                    }
                    self.put(who, x, t.a as usize, true);
                    self.stately(who, t.a as usize);
                    self.built(who, x, t.a as usize);
                }
            },
            T_FREEGUILD => {
                if act != A_SKIP {
                    self.upgrade(who, x, GUILD, true, record);
                }
            }
            T_DOWN => {
                self.swap_building(who, x, SCHOOL, GUILD);
                self.p[who].vp += 3;
                self.p[who].tools += 1;
                self.built(who, x, GUILD);
            }
            T_PLACEGUILD => {
                if act != A_SKIP {
                    self.put(who, x, GUILD, false);
                    self.built(who, x, GUILD);
                }
            }
            T_BRIDGE => {
                if act != A_SKIP {
                    if t.a == 2 {
                        self.white = t.who;
                    }
                    self.add_bridge(who, x, plane - H_BRIDGE);
                }
                if t.a == 2 {
                    self.check_all_cities(who);
                }
            }
            // Inventors of the Desert with a projection of the setup
            T_ORDER15 if t.a == 7 => {
                self.task(T_CHRONO, who, 0, 0);
                if act == A_FIRST {
                    self.setup_spades(who);
                }
            }
            T_ORDER15 if t.a == 1 => {
                self.task(T_NEUTRAL, who, TOWER as u8, 0);
                if act == A_FIRST {
                    self.setup_spades(who);
                }
            }
            T_ORDER15 if t.a == 2 => {
                if act == A_FIRST {
                    self.lizard_bonus(who);
                    self.task(T_SPADES, who, 2, SP_BUILD);
                } else {
                    self.task(T_SPADES, who, 2, SP_BUILD);
                    self.lizard_bonus(who);
                }
            }
            // Libellas: the regular tile first, or the bridge / the scholar of their own
            T_ORDER15 if t.a == 5 => {
                if act == A_FIRST {
                    let k = self.sp as usize;
                    self.stack.swap(k - 1, k - 2);
                }
            }
            T_ORDER15 if t.a == 6 => {
                // first: he goes on the projection, or stays in the supply if that is declined
                if act != A_FIRST {
                    self.p[who].gain_scholars(1);
                }
            }
            T_ORDER15 if t.a >= 3 => self.p[who].profit[t.a as usize - 3] = (act - A_FIRST) as u8,
            T_ORDER15 => {
                self.task(T_GAINBOOK, who, 2, 0);
                if act == A_FIRST {
                    self.task(T_BRIDGE, who, 0, 1);
                    self.task(T_BRIDGE, who, 0, 1);
                    self.task(T_SPADES, who, 2, SP_BUILD);
                } else {
                    self.task(T_SPADES, who, 2, SP_BUILD);
                    self.task(T_BRIDGE, who, 0, 1);
                    self.task(T_BRIDGE, who, 0, 1);
                }
            }
            T_LIZBUILD => match act {
                A_SKIP => {}
                A_FLIGHT => self.push(Task { b: SP_NOMODE, d: MODE_FLIGHT, ..t }),
                _ => {
                    if t.d == MODE_FLIGHT {
                        self.p[who].use_scholar(1);
                        self.p[who].vp += self.mode_points(t.d);
                    }
                    self.finish_workshop(who, x);
                }
            },
            T_CHRONO => {
                if act != A_SKIP {
                    self.project(who, x);
                }
            }
            T_LIBELLA => self.take_libella(who, act - A_LIBELLA),
            T_FUTURE => self.plan_future(who, t.a, (act - A_FUTURE) as u8),
            _ => unreachable!("no decision pending"),
        }
    }

    fn apply_draft(&mut self, who: usize, pick: u8, act: usize) {
        if let Some(b) = BONUSES.of(act) {
            self.bonus &= !(1 << b);
            self.p[who].bonus = b as u8;
        } else if (A_COLOR..A_BONUS).contains(&act) {
            let c = act - A_COLOR;
            self.colors &= !(1 << c);
            self.p[who].home = c as u8;
            if self.cfg.draft == DRAFT_STANDARD {
                self.p[who].faction = self.set_faction[c];
                self.p[who].bonus = self.set_bonus[c];
            }
        } else if let Some(f) = FACTIONS.of(act) {
            self.factions &= !(1 << f);
            self.p[who].faction = f as u8;
        } else {
            let tile = PALACES.of(act).unwrap() + 1;
            self.palaces &= !(1 << tile);
            self.p[who].palace = tile as u8;
        }
        if let Some((q, _)) = draft_picker(self.cfg, pick as usize + 1) {
            self.task(T_DRAFT, q as usize, pick + 1, 0);
        }
    }

    fn apply_main(&mut self, t: Task, act: usize, plane: usize, x: usize, record: impl FnOnce(Payment)) {
        let who = t.who as usize;
        // free conversions keep the turn
        if is_conversion(act) {
            let c = act - A_CONV;
            self.note(who, c);
            self.conv_min = c as u8;
            record(self.p[who].exchange(c).expect("impossible conversion"));
            self.push(t);
            return;
        }
        if plane == H_PLACE {
            // Palace 14: found a city over a river hex, then go on with the turn
            let g = self.river_city(who, x);
            self.city |= g | bit(x);
            self.p[who].begin_action();
            // a Lock Breaker it brings waits for the next turn
            let late = self.cfg.exp > 0 && self.p[who].locks == 0;
            self.push(Task { b: t.b | late as u8, ..t });
            self.found_city(who, x);
            return;
        }
        if act == A_SPECIAL + S_PSYCH {
            self.unlock(who, self.p[who].used >> S_PSYCH & 1 == 1);
            self.p[who].used |= 1 << S_PSYCH;
            self.p[who].gain_power(5);
            (self.conv_min, self.bill) = (0, Bill::default());
            self.push(Task { a: 1, ..t });
            return;
        }
        self.p[who].begin_action();
        self.task(T_ENDTURN, who, 0, 0);
        match plane {
            H_TB | H_T | H_TP => {
                let t = Task { kind: T_SPADES, who: t.who, a: 0, b: SP_BUILD, c: NONE, d: MODE_NORMAL };
                self.terraform(t, plane, x, record);
                return;
            }
            H_GUILD => return self.upgrade(who, x, GUILD, false, record),
            H_SCHOOL => return self.upgrade(who, x, SCHOOL, false, record),
            H_PALACE => return self.upgrade(who, x, PALACE, false, record),
            H_UNIV => return self.upgrade(who, x, UNIVERSITY, false, record),
            H_ANNEX => {
                self.p[who].annex -= 1;
                self.annex |= bit(x);
                return self.check_city(who, x);
            }
            _ => {}
        }
        match act {
            A_SAIL => {
                record(self.p[who].pay(0, 4, 0, 1));
                self.p[who].use_scholar(1);
                self.sail_up(who);
            }
            A_TERRA => {
                let c = self.terra_coins(who);
                record(self.p[who].pay(1, c, 0, 1));
                self.p[who].use_scholar(1);
                self.terra_up(who);
            }
            A_TUNNEL | A_FLIGHT => {
                let d = if act == A_TUNNEL { MODE_TUNNEL } else { MODE_FLIGHT };
                self.push(Task { kind: T_SPADES, who: t.who, a: 0, b: SP_BUILD, c: NONE, d });
            }
            _ if INNOVS.has(act) => {
                let i = INNOVS.of(act).unwrap();
                let (fixed, any, coins) = self.innovation_cost(who, i).unwrap();
                record(self.p[who].pay(0, coins, 0, 0));
                for d in 0..4 {
                    self.p[who].books[d] -= fixed[d];
                }
                self.innov_at[i] = NONE;
                self.task(T_INNOV, who, i as u8, 0);
                self.task(T_PAYBOOK, who, any, 0);
            }
            A_SCHOLAR..A_POWER => {
                let (d, k) = ((act - A_SCHOLAR) / 3, (act - A_SCHOLAR) % 3);
                let p = &mut self.p[who];
                p.use_scholar(1);
                if p.bonus == RB_SEND {
                    p.vp += 2;
                }
                if p.has_comp(CP_SEND) {
                    p.vp += 2;
                }
                if k < 2 {
                    p.deployed += 1;
                    let free = if k == 0 { 0 } else { (1..4).find(|&i| self.slots[d] >> i & 1 == 0).unwrap() };
                    self.slots[d] |= 1 << free;
                }
                self.advance(who, d, 3 - k as u8);
            }
            A_POWER..A_BOOK => {
                let k = act - A_POWER;
                self.unlock(who, self.used_power >> k & 1 == 1);
                self.used_power |= 1 << k;
                let mut cost = POWER_COST[k] as i16;
                if self.p[who].faction == ILLUSIONISTS {
                    cost -= 1;
                    self.p[who].vp += if self.n() >= 4 { 2 } else { 1 };
                }
                record(self.p[who].spend_power(cost));
                self.p[who].begin_action();
                match k {
                    PA_BRIDGE => self.task(T_BRIDGE, who, 0, 1),
                    PA_SCHOLAR => self.p[who].gain_scholars(1),
                    PA_TOOLS => self.p[who].tools += 2,
                    PA_COINS => self.p[who].coins += 7,
                    PA_SPADE1 => self.task(T_SPADES, who, 1, SP_BUILD),
                    _ => self.task(T_SPADES, who, 2, SP_BUILD),
                }
            }
            _ if BOOKS.has(act) => {
                let k = BOOKS.of(act).unwrap();
                self.unlock(who, self.used_book >> k & 1 == 1);
                self.used_book |= 1 << k;
                self.task(T_BOOKEFF, who, k as u8, 0);
                self.task(T_PAYBOOK, who, BOOK_COST[k], 0);
            }
            _ if SPECIALS.has(act) => {
                let s = SPECIALS.of(act).unwrap();
                if s != S_MOLE_BRIDGE {
                    self.unlock(who, self.p[who].used >> s & 1 == 1);
                    self.p[who].used |= 1 << s;
                }
                match s {
                    S_BONUS_SPADE | S_DEUS => self.task(T_SPADES, who, 1, SP_BUILD),
                    S_BONUS_BRIDGE => self.task(T_BRIDGE, who, 0, 0),
                    S_BONUS_LEVEL => self.task(T_ADVONE, who, 1, 0),
                    S_PAL_TOOLS => self.p[who].tools += 2,
                    S_PAL_SPADES => self.task(T_SPADES, who, 2, SP_BUILD),
                    S_PAL_DOWN => self.task(T_DOWN, who, 0, 0),
                    S_PAL_GUILD => self.task(T_FREEGUILD, who, 0, 0),
                    S_PAL_LEVELS => self.task(T_ADVONE, who, 2, 0),
                    S_PAL_BOOK => {
                        self.p[who].coins += 3;
                        self.task(T_GAINBOOK, who, 1, 0);
                    }
                    S_PROF => {
                        self.p[who].gain_scholars(1);
                        self.p[who].vp += 3;
                    }
                    S_COMP_POWER => self.p[who].gain_power(4),
                    S_PHILO => self.task(T_GAINBOOK, who, 1, 0),
                    S_BONUS_CHRONO => self.task(T_CHRONO, who, 0, 0),
                    S_GUILDS => {
                        let k = self.count_kind(who, GUILD) as i16;
                        self.p[who].vp += k;
                        self.p[who].coins += k;
                    }
                    _ => {
                        record(self.p[who].pay(1, 0, 0, 0));
                        self.task(T_BRIDGE, who, 1, 0);
                    }
                }
            }
            _ => {
                debug_assert!(is_pass(act));
                self.task(T_PASS2, who, PASSES.of(act).map_or(NONE, |b| b as u8), 0);
                if self.p[who].bonus == RB_SCHOOL {
                    let n = self.count_kind(who, SCHOOL);
                    self.task(T_ADVANCE, who, n, 0);
                }
            }
        }
    }

    fn book_effect(&mut self, who: usize, k: usize) {
        match k {
            BA_POWER => self.p[who].gain_power(5),
            BA_LEVELS => self.task(T_ADVONE, who, 2, 0),
            BA_COINS => self.p[who].coins += 6,
            BA_GUILD => self.task(T_FREEGUILD, who, 0, 0),
            BA_VP => self.p[who].vp += 2 * self.count_kind(who, GUILD) as i16,
            BA_SCHOLAR => self.p[who].gain_scholars(1),
            BA_WORKSHOPS => self.p[who].vp += self.count_kind(who, WORKSHOP) as i16,
            BA_HOME => self.task(T_LIZBUILD, who, 1, 0),
            _ => self.task(T_SPADES, who, 3, SP_BUILD),
        }
    }

    /// `b`: the new bonus tile, NONE in the last round.
    fn finish_pass(&mut self, who: usize, b: u8) {
        let workshops = self.count_kind(who, WORKSHOP) as i16;
        let schools = self.count_kind(who, SCHOOL) as i16;
        let guilds = self.count_kind(who, GUILD) as i16;
        let big = (self.count_kind(who, UNIVERSITY) + self.count_kind(who, PALACE)) as i16;
        let p = &mut self.p[who];
        if p.bonus == RB_BIG {
            p.vp += 4 * big;
        }
        if p.palace_is(7) {
            p.vp += 3 * schools;
        }
        if p.has_innov(IN_TRADE) {
            p.vp += 2 * guilds;
        }
        if p.has_comp(CP_CITY) {
            p.vp += 2 * p.city_count() as i16;
        }
        match p.bonus {
            RB_BRIDGES => p.vp += 3 * p.bridges as i16,
            RB_WORKSHOPS => p.vp += workshops,
            _ => {}
        }
        if p.palace_is(19) {
            p.vp += 3 * p.city_count() as i16;
        }
        // what the points bring the Futurists comes before the lowest level
        // counts, and with the old bonus tile
        let end = self.sp as usize - 1;
        if self.cfg.exp > 0 {
            self.profits();
        }
        if self.sp as usize > end + 1 {
            self.stack[end].a = 1;
        } else {
            self.p[who].score_lowest();
            if self.cfg.exp > 0 {
                self.profits();
            }
        }
        let p = &mut self.p[who];
        p.passed = true;
        if b != NONE {
            p.coins += self.bonus_coins[b as usize] as i16;
            self.bonus_coins[b as usize] = 0;
            let old = p.bonus;
            p.bonus = b;
            self.bonus &= !(1 << b);
            self.bonus |= 1 << old;
        }
        self.next_order[self.n_passed as usize] = who as u8;
        self.n_passed += 1;
    }

    /// Resolve every pending task that needs no decision.
    fn settle(&mut self) {
        self.settle_to(false);
    }

    /// The same; `hold`: up to the end of the turn only.
    fn settle_to(&mut self, hold: bool) {
        while self.sp > 0 {
            if self.cfg.exp > 0 {
                self.profits();
            }
            let t = self.top();
            let who = t.who as usize;
            match t.kind {
                T_MAIN => {
                    // back from a river city: conversions are free again
                    self.p[who].end_action();
                    return;
                }
                T_FLOW => {
                    self.pop();
                    self.flow(t.a, t.b);
                }
                T_ENDTURN => {
                    self.p[who].end_action();
                    if hold {
                        return;
                    }
                    if self.n_late > 0 {
                        let act = self.late[0] as usize & !(1 << 13);
                        self.late.rotate_left(1);
                        self.n_late -= 1;
                        assert!(self.patch(act), "impossible conversion");
                        continue;
                    }
                    if self.leech_len > 0 {
                        let (q, pw) = self.leech[self.leech_head as usize % LEECH];
                        self.leech_head = (self.leech_head + 1) % LEECH as u8;
                        self.leech_len -= 1;
                        self.offer_power(q as usize, pw);
                    } else {
                        self.pop();
                        if t.a == 1 {
                            self.p[who].score_lowest();
                        }
                        self.next_turn(who);
                    }
                }
                T_GAINBOOK if t.a == 0 => {
                    self.pop();
                }
                T_PAYBOOK => {
                    let from = t.b as usize;
                    let have: u8 = self.p[who].books[from..].iter().sum();
                    if t.a == 0 {
                        self.pop();
                    } else if have == t.a {
                        self.pop();
                        self.p[who].books[from..].fill(0);
                    } else {
                        return;
                    }
                }
                T_ADVANCE | T_ADVONE => {
                    if t.a == 0 || !self.can_advance_any(who) {
                        self.pop();
                    } else {
                        return;
                    }
                }
                T_CITY => {
                    if self.city_left.iter().any(|&k| k > 0) {
                        return;
                    }
                    self.pop();
                }
                T_KEY => {
                    if self.p[who].sci[t.a as usize] > 7 {
                        // other levels have opened the way: these go on from there
                        self.pop();
                        self.advance(who, t.a as usize, t.b);
                    } else if self.p[who].keys == 0 {
                        self.pop();
                    } else {
                        return;
                    }
                }
                T_COMP => {
                    let owned = self.p[who].comps;
                    if (0..XCOMP).any(|c| self.comp_left[c] > 0 && owned >> c & 1 == 0) {
                        return;
                    }
                    self.pop();
                }
                T_SPADES if t.b & SP_MORE != 0 => {
                    if self.p[who].can_pay(self.p[who].spade_rate(), 0, 0, 0) {
                        return;
                    }
                    self.pop();
                }
                T_SPADES => {
                    if t.d != MODE_NORMAL || self.spade_target(who, &self.p[who], t.a, t.b) {
                        return;
                    }
                    if let Some(k) = self.lizard_site(who, t) {
                        if self.lizard_spots(who, self.stack[k]) != 0 {
                            return;
                        }
                    }
                    self.pop();
                    if t.c != NONE {
                        self.finish_workshop(who, t.c as usize);
                    }
                }
                T_NEUTRAL => {
                    if self.neutral_spots(who, t.d) != 0 || self.neutral_modes(who).next().is_some() {
                        return;
                    }
                    self.pop();
                }
                T_PLACEGUILD => {
                    let p = &self.p[who];
                    if p.cnt[GUILD] < SUPPLY[GUILD] && self.terr[p.home as usize] & !self.developed() != 0 {
                        return;
                    }
                    self.pop();
                }
                T_FREEGUILD => {
                    if self.own_kind(who, WORKSHOP) && self.p[who].cnt[GUILD] < SUPPLY[GUILD] {
                        return;
                    }
                    self.pop();
                }
                T_BRIDGE => {
                    if self.bridges_for(who, t.a).iter().any(|&m| m != 0) {
                        return;
                    }
                    self.pop();
                    if t.a == 2 {
                        self.check_all_cities(who);
                    }
                }
                T_CHRONO => {
                    if self.chrono_spots(who) != 0 {
                        return;
                    }
                    self.pop();
                }
                T_LIBELLA => {
                    if self.p[who].libella != 0 {
                        return;
                    }
                    self.pop();
                }
                T_LIZBUILD => {
                    if self.p[who].cnt[WORKSHOP] < SUPPLY[WORKSHOP]
                        && (self.lizard_spots(who, t) != 0 || self.lizard_flight(who, t))
                    {
                        return;
                    }
                    self.pop();
                }
                T_INNOV => {
                    self.pop();
                    self.take_innovation(who, t.a as usize);
                }
                T_BOOKEFF => {
                    self.pop();
                    if self.p[who].faction == MECHAS {
                        // asked after the effect of the action itself
                        self.p[who].vp += 3;
                        self.task(T_ADVONE, who, 1, 0);
                    }
                    self.book_effect(who, t.a as usize);
                }
                T_PASS2 => {
                    self.pop();
                    self.finish_pass(who, t.a);
                }
                _ => return,
            }
        }
    }

    /// A neighbour's build offers power: free for 1, a choice for more.
    fn offer_power(&mut self, q: usize, pw: u8) {
        let p = &mut self.p[q];
        let room = 2 * p.bowl[0] + p.bowl[1];
        let g = pw.min(room).min((p.vp + 1).min(200) as u8);
        if g == 1 {
            p.gain_power(1);
        } else if g > 1 {
            self.task(T_LEECH, q, g, 0);
        }
    }

    fn next_turn(&mut self, who: usize) {
        let n = self.n();
        self.fresh = 0;
        if self.n_passed as usize == n {
            let stage = if self.round < 6 { F_SCIENCE } else { F_FINAL };
            self.push(Task { kind: T_FLOW, a: stage, ..Default::default() });
            return;
        }
        let at = (0..n).find(|&i| self.order[i] as usize == who).unwrap();
        for k in 1..=n {
            let q = self.order[(at + k) % n] as usize;
            if !self.p[q].passed {
                (self.conv_min, self.bill) = (0, Bill::default());
                self.task(T_MAIN, q, 0, 0);
                return;
            }
        }
    }

    fn flow(&mut self, stage: u8, i: u8) {
        let n = self.n();
        let then = |st: &mut State, a: u8, b: u8| st.push(Task { kind: T_FLOW, a, b, ..Default::default() });
        match stage {
            F_BEGIN_SETUP => {
                self.phase = PH_SETUP;
                if self.cfg.draft == DRAFT_STANDARD {
                    self.colors = 0;
                }
                for b in 0..XBONUS {
                    if self.bonus >> b & 1 == 1 {
                        self.bonus_coins[b] = 1;
                    }
                }
                then(self, F_SETUP_PLACE, 0);
                for q in (0..n).rev() {
                    self.personal_setup(q);
                }
            }
            F_SETUP_PLACE => {
                let queue = self.placement_queue();
                match queue.get(i as usize) {
                    Some(&(q, kind)) => {
                        then(self, F_SETUP_PLACE, i + 1);
                        self.setup_task(q as usize, kind);
                    }
                    None => then(self, F_SETUP_COMP, 0),
                }
            }
            // the last steps of the setup, player by player
            F_SETUP_COMP => {
                then(self, F_SETUP_SPADES, i);
                if self.p[i as usize].faction == INVENTORS && self.p[i as usize].comps == 0 {
                    self.task(T_COMP, i as usize, 0, 0);
                }
            }
            F_SETUP_SPADES => {
                if i as usize + 1 < n {
                    then(self, F_SETUP_COMP, i + 1);
                } else {
                    then(self, F_INCOME, 0);
                }
                self.setup_spades(i as usize);
                if self.p[i as usize].faction == RIVER_GUARDS && self.p[i as usize].bridges == 0 {
                    self.task(T_BRIDGE, i as usize, 0, 1);
                }
            }
            F_INCOME => {
                self.phase = PH_INCOME;
                self.round += 1;
                then(self, F_ACTION, 0);
                for k in (0..n).rev() {
                    let q = self.order[k] as usize;
                    self.income(q);
                }
            }
            F_ACTION => {
                self.phase = PH_ACTION;
                self.n_passed = 0;
                self.future_over();
                (self.conv_min, self.bill) = (0, Bill::default());
                let first = self.order[0] as usize;
                self.task(T_MAIN, first, 0, 0);
            }
            F_SCIENCE => {
                self.phase = PH_SCIENCE;
                then(self, F_NEXT_ROUND, 0);
                let tile = &ROUND_TILES[self.round_tiles[self.round as usize - 1] as usize];
                for k in (0..n).rev() {
                    let q = self.next_order[k] as usize;
                    let p = &mut self.p[q];
                    let level = p.sci[tile.disc] + if p.faction == BLESSED { 3 } else { 0 };
                    let k = level / tile.per;
                    match tile.reward {
                        RW_SCHOLAR => p.gain_scholars(k),
                        RW_POWER4 => p.gain_power(4 * k),
                        RW_POWER3 => p.gain_power(3 * k),
                        RW_COIN => p.coins += k as i16,
                        RW_TOOL => p.tools += k as i16,
                        RW_BOOK => self.task(T_GAINBOOK, q, k, 0),
                        _ => {
                            if k > 0 {
                                self.task(T_SPADES, q, k, SP_NOBUY)
                            }
                        }
                    }
                }
            }
            F_NEXT_ROUND => {
                self.used_power = 0;
                self.used_book = 0;
                for q in 0..n {
                    self.p[q].used = 0;
                    self.p[q].passed = false;
                }
                for b in 0..XBONUS {
                    if self.bonus >> b & 1 == 1 {
                        self.bonus_coins[b] += 1;
                    }
                }
                self.order = self.next_order;
                self.next_order = [NONE; MAXP];
                self.n_passed = 0;
                then(self, F_INCOME, 0);
            }
            _ => {
                self.final_scoring();
                self.phase = PH_OVER;
                self.sp = 0;
            }
        }
    }

    fn setup_spades(&mut self, q: usize) {
        let s = std::mem::take(&mut self.p[q].start_spades);
        if s > 0 {
            self.task(T_SPADES, q, s, SP_NOBUY);
        }
    }

    fn personal_setup(&mut self, q: usize) {
        let p = &mut self.p[q];
        p.tools = 3;
        p.coins = 15;
        p.bowl = [5, 7, 0];
        match p.home {
            SWAMP => {
                p.scholars = 1;
                p.bowl = [3, 9, 0];
            }
            FOREST => p.bowl = [4, 8, 0],
            LAKE => p.sail = 1,
            WASTELAND => p.tools += 1,
            DESERT => p.start_spades = 1,
            _ => {}
        }
        if p.faction == GOBLINS || p.faction == PSYCHICS {
            p.tools += 1;
        }
        let (home, faction) = (p.home, p.faction);
        for d in 0..4 {
            let n = FACTION_SCIENCE[faction as usize][d] + (home == FOREST) as u8;
            self.advance(q, d, n);
        }
        if home == WASTELAND {
            self.task(T_GAINBOOK, q, 1, 0);
        }
        if faction == LIZARDS {
            self.task(T_ADVANCE, q, 2, 0);
        }
        self.future_setup(q);
    }

    /// Order of the starting buildings: (seat, 0 Workshop or Omar's choice / 1 University).
    /// If the Futurists play, 2 is their projection, and 3 the Monks' competency
    /// that has to wait for it.
    fn placement_queue(&self) -> Vec<(u8, u8)> {
        let n = self.n();
        let mut v = Vec::with_capacity(12);
        for pass in 0..2 {
            for i in 0..n {
                let q = if pass == 0 { i } else { n - 1 - i };
                if self.p[q].faction != MONKS {
                    v.push((q as u8, 0));
                }
            }
        }
        for q in 0..n {
            if self.p[q].faction == OMAR {
                v.push((q as u8, 0));
            }
        }
        for q in 0..n {
            if self.p[q].faction == MONKS {
                v.push((q as u8, 1));
            }
        }
        if let Some(f) = self.futurists() {
            v.push((f as u8, 2));
            v.extend((0..n).filter(|&q| self.p[q].faction == MONKS).map(|q| (q as u8, 3)));
        }
        v
    }

    /// Fixed income per round: (coins, tools, scholars, power, books of choice, VP).
    pub fn income_of(&self, q: usize) -> (i16, i16, u8, u8, u8, i16) {
        let p = &self.p[q];
        let (mut coins, mut tools, mut scholars, mut power) = p.income_of_buildings();
        let mut books = 0;
        let mut vp = 0;
        if p.faction == OMAR {
            power += 2;
            coins += 2;
        }
        if p.faction == RIVER_GUARDS {
            tools += p.bridges as i16;
        }
        if p.palace_on {
            let (c, t, s, w, b) = PALACE_INCOME[p.palace as usize];
            coins += c;
            tools += t;
            scholars += s;
            power += w;
            books += b;
        }
        if p.bonus != NONE {
            let (c, t, s, w, b) = BONUS_INCOME[p.bonus as usize];
            coins += c;
            tools += t;
            scholars += s;
            power += w;
            books += b;
        }
        if p.has_comp(CP_TOOL_LEVEL) {
            tools += 1;
        }
        if p.has_comp(CP_VP_COINS) {
            vp += 3;
            coins += 2;
        }
        if p.has_comp(CP_BOOK_POWER) {
            books += 1;
            power += 1;
        }
        if p.has_comp(CP_TOWER) {
            power += 2;
            coins += 2;
        }
        if p.has_innov(IN_WORKSHOP) {
            tools += 3;
        }
        if p.has_innov(IN_GUILD) {
            coins += 5;
        }
        if p.has_innov(IN_UNIVERSITY) {
            vp += 2;
        }
        if p.has_innov(IN_PALACE) {
            power += 4;
        }
        if p.sci[BANKING] >= 9 {
            coins += 3;
        }
        if p.sci[LAW] >= 9 {
            power += 6;
        }
        if p.sci[ENGINEERING] >= 9 {
            tools += 1;
        }
        if p.sci[MEDICINE] >= 9 {
            vp += 3;
        }
        (coins, tools, scholars, power, books, vp)
    }

    fn income(&mut self, q: usize) {
        let (coins, tools, scholars, power, mut books, vp) = self.income_of(q);
        books += self.future_books(q);
        self.future_income(q);
        let p = &mut self.p[q];
        p.coins += coins;
        p.tools += tools;
        p.gain_scholars(scholars);
        p.gain_power(power);
        p.vp += vp;
        if books > 0 {
            self.task(T_GAINBOOK, q, books, 0);
        }
        let levels = self.p[q].income_levels();
        if levels > 0 {
            self.task(T_ADVANCE, q, levels, 0);
        }
    }

    // ---- final scoring ----
    /// Size of the largest group of buildings within reach of each other.
    pub fn area(&self, q: usize) -> u8 {
        self.area_of(q, &self.groups(q))
    }

    /// Is there nothing but sailing that joins the groups of a player?
    pub(crate) fn only_sails(&self, q: usize) -> bool {
        let p = &self.p[q];
        p.chrono == 0 && p.faction != MOLES && !p.palace_is(9)
    }

    /// The size of that area if so: over `s` river hexes, between `n` groups. `of` gives the hexes
    /// of each and those beside it.
    #[inline]
    pub(crate) fn sailed_area(&self, s: u8, n: usize, of: impl Fn(usize) -> (Mask, Mask)) -> u8 {
        if s == 0 {
            return (0..n).map(|i| of(i).0.count_ones()).max().unwrap_or(0) as u8;
        }
        let river = self.m().river;
        // groups not yet part of an area
        let mut left = (1u64 << n) - 1;
        let mut best = 0;
        while left != 0 {
            let (g, by) = of(left.trailing_zeros() as usize);
            left &= left - 1;
            // the river hexes beside what was joined last
            let (mut size, mut edge) = (g.count_ones(), by & river);
            while edge != 0 && left != 0 {
                // the last one on the way lies beside the other group
                let water = (1..s).fold(edge, |w, _| w | expand(w) & river);
                edge = 0;
                let mut rest = left;
                while rest != 0 {
                    let k = rest.trailing_zeros();
                    rest &= rest - 1;
                    let (g, by) = of(k as usize);
                    if by & water != 0 {
                        size += g.count_ones();
                        edge |= by & river;
                        left &= !(1 << k);
                    }
                }
            }
            best = best.max(size);
        }
        best as u8
    }

    /// The same if the player's groups are known already.
    pub fn area_of(&self, q: usize, groups: &[Mask]) -> u8 {
        let p = &self.p[q];
        if groups.len() < 2 {
            return p.occ.count_ones() as u8;
        }
        if self.only_sails(q) {
            let mut by = [0; MAXGROUPS];
            if p.range() > 0 {
                by.iter_mut().zip(groups).for_each(|(by, &g)| *by = expand(g));
            }
            return self.sailed_area(p.range(), groups.len(), |i| (groups[i], by[i]));
        }
        // projections join buildings but do not count
        let mut all = Groups::none();
        let groups = if p.chrono == 0 {
            groups
        } else {
            for g in groups.iter().copied().chain(Bits(p.chrono).map(bit)) {
                all.g[all.n] = g;
                all.n += 1;
            }
            &all[..]
        };
        let board = self.m().land | self.m().river;
        // groups not yet part of an area
        let mut left = (1u64 << groups.len()) - 1;
        let mut best = 0;
        while left != 0 {
            let mut area = groups[left.trailing_zeros() as usize];
            left &= left - 1;
            // what was joined last, and has to be looked around from
            let mut edge = area;
            while edge != 0 && left != 0 {
                let mut near = self.by_sail(edge, p.range());
                if p.chrono != 0 {
                    near |= self.beside(q, edge);
                }
                if p.palace_is(9) || p.faction == MOLES {
                    let two = expand(expand(edge) & board);
                    near |= two;
                    if p.palace_is(9) {
                        near |= expand(two & board);
                    }
                }
                edge = 0;
                let mut rest = left;
                while rest != 0 {
                    let k = rest.trailing_zeros();
                    rest &= rest - 1;
                    if near & groups[k as usize] != 0 {
                        edge |= groups[k as usize];
                        left &= !(1 << k);
                    }
                }
                area |= edge;
            }
            best = best.max((area & p.occ).count_ones() as u8);
        }
        best
    }

    /// The same as `area`, but remembered: the lines of a plan end with the same buildings again
    /// and again.
    fn area_again(&self, q: usize) -> u8 {
        let p = &self.p[q];
        let mut bridges = [(0, 0); 4];
        if p.bridges as usize > bridges.len() {
            return self.area(q);
        }
        if p.bridges > 0 {
            let own = (0..self.n_bridge as usize).filter(|&i| self.bridge_owner[i] as usize == q);
            bridges.iter_mut().zip(own).for_each(|(b, i)| *b = self.bridge[i]);
        }
        let site = Site {
            map: self.cfg.map,
            occ: p.occ,
            chrono: p.chrono,
            bridges,
            range: p.range(),
            flight: p.palace_is(9),
            tunnel: p.faction == MOLES,
        };
        let place = ((p.occ ^ p.occ >> 64) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58;
        AREAS.with_borrow_mut(|known| {
            let (last, area) = &mut known[place as usize];
            if *last != site {
                (*last, *area) = (site, self.area(q));
            }
            *area
        })
    }

    fn final_scoring(&mut self) {
        let n = self.n();
        let mut area = [0u8; MAXP + 1];
        for q in 0..n {
            area[q] = self.area_again(q);
        }
        let mut m = n;
        if n == 2 {
            area[2] = self.area_tile;
            m = 3;
        }
        for q in 0..n {
            let v = share(&area[..m], &[18, 12, 6], area[q]);
            self.p[q].vp += v;
            self.final_parts[q][0] = v;
        }
        for d in 0..4 {
            let mut l = [0u8; MAXP + 1];
            for q in 0..n {
                l[q] = self.p[q].sci[d];
            }
            if n == 2 {
                l[2] = self.ghost[d];
            }
            for q in 0..n {
                let v = share(&l[..m], &[8, 4, 2], l[q]);
                self.p[q].vp += v;
                self.final_parts[q][1] += v;
            }
        }
        for q in 0..n {
            let v = self.leftover_coins(q) / 5 - 5 * self.p[q].chrono.count_ones() as i16;
            self.p[q].vp += v;
            self.final_parts[q][2] = v;
        }
    }

    /// Coins if every leftover resource is converted.
    pub fn leftover_coins(&self, q: usize) -> i16 {
        let p = &self.p[q];
        p.coins + p.tools + p.scholars as i16 + p.books_total() as i16 + p.power_cap()
    }

    // ---- debugging ----
    /// Check internal consistency; returns the first problem found.
    pub fn check(&self) -> Result<(), String> {
        let n = self.n();
        let m = self.m();
        let mut all = 0;
        let mut terr = 0;
        for t in 0..7 {
            if terr & self.terr[t] != 0 {
                return Err("terrain overlap".into());
            }
            terr |= self.terr[t];
        }
        if terr != m.land {
            return Err("terrain does not cover the land".into());
        }
        for q in 0..n {
            let p = &self.p[q];
            if p.occ & all != 0 {
                return Err("two players on one hex".into());
            }
            all |= p.occ;
            if p.home != NONE && p.occ & !self.terr[p.home as usize] != 0 {
                return Err(format!("player {q} building off home terrain"));
            }
            for k in 0..5 {
                let c = (p.occ & self.kinds[k] & !self.neutral).count_ones() as u8;
                if c != p.cnt[k] || c > SUPPLY[k] {
                    return Err(format!("player {q} count of {} is {c}/{}", KIND_NAMES[k], p.cnt[k]));
                }
            }
            if p.coins < 0 || p.tools < 0 || p.vp < 0 && self.phase != PH_OVER {
                return Err(format!("player {q} negative resources {p:?}"));
            }
            if p.scholars + p.deployed + p.chrono.count_ones() as u8 > 7 {
                return Err(format!("player {q} too many scholars"));
            }
            let bridges = 3 + (self.white as usize == q) as u8;
            if p.sci.iter().any(|&l| l > 12) || p.n_innov > 3 || p.bridges > bridges || p.sail > 3 || p.tf > 2 {
                return Err(format!("player {q} track out of range"));
            }
            let used_keys = p.sci.iter().filter(|&&l| l >= 8).count() as u8;
            // the key may be there before the tile of the city is chosen
            let early = self.tasks().iter().filter(|t| t.kind == T_CITY && t.who as usize == q && t.a == 1).count() as u8;
            if p.keys + used_keys != p.city_count() + early {
                return Err(format!("player {q} keys {} used {used_keys} cities {:?} and {early}", p.keys, p.cities));
            }
        }
        let mut kinds = 0;
        for k in 0..KINDS {
            if kinds & self.kinds[k] != 0 {
                return Err("two buildings on one hex".into());
            }
            kinds |= self.kinds[k];
        }
        if kinds != all || all & !m.land != 0 || self.annex & !all != 0 {
            return Err("building masks disagree".into());
        }
        for i in 0..XCITY {
            let used: u8 = (0..n).map(|q| self.p[q].cities[i]).sum();
            if used + self.city_left[i] != if i < NCITY || self.cfg.exp > 0 { 3 } else { 0 } {
                return Err("city tiles".into());
            }
        }
        self.check_future()?;
        if self.round >= 1 && self.phase != PH_OVER {
            let held = (0..n).fold(0u16, |a, q| a | 1 << self.p[q].bonus);
            if held & self.bonus != 0 || self.bonus.count_ones() != 3 || held.count_ones() as usize != n {
                return Err("round bonus tiles".into());
            }
        }
        Ok(())
    }
}

/// All that `area_of` looks at.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Site {
    map: u8,
    occ: Mask,
    chrono: Mask,
    /// Own ones.
    bridges: [(u8, u8); 4],
    range: u8,
    flight: bool,
    tunnel: bool,
}

/// Without buildings there is no area.
const NO_SITE: (Site, u8) = (Site { map: 0, occ: 0, chrono: 0, bridges: [(0, 0); 4], range: 0, flight: false, tunnel: false }, 0);

thread_local! {
    /// The latest areas, each in the place its buildings lead to.
    static AREAS: std::cell::RefCell<[(Site, u8); 64]> = const { std::cell::RefCell::new([NO_SITE; 64]) };
}

/// Points for places 1, 2, 3 by descending value; ties share the places they
/// cover, rounded down. Zero scores nothing.
pub fn shares(v: &[u8], points: &[i16; 3]) -> Vec<i16> {
    v.iter().map(|&x| share(v, points, x)).collect()
}

/// What one of them gets, with `x`.
fn share(v: &[u8], points: &[i16; 3], x: u8) -> i16 {
    if x == 0 {
        return 0;
    }
    let above = v.iter().filter(|&&y| y > x).count();
    let same = v.iter().filter(|&&y| y == x).count();
    let sum: i16 = (above..above + same).filter(|&i| i < 3).map(|i| points[i]).sum();
    sum / same as i16
}

// ------------------------------------------------------------------ draft ----
pub const STAGE_PARTS: u8 = 0; // colour, faction, palace
pub const STAGE_BONUS: u8 = 1; // round bonus tile
pub const STAGE_ANY: u8 = 2; // any of the four

/// Seat and stage of the `i`-th pick, or None when the draft is over. Seat 0 is
/// the start player.
pub fn draft_picker(cfg: Config, i: usize) -> Option<(u8, u8)> {
    let n = cfg.players as usize;
    let (row, k) = (i / n, i % n);
    let up = k as u8;
    let down = (n - 1 - k) as u8;
    match cfg.draft {
        DRAFT_STANDARD => (row < 1).then_some((down, STAGE_PARTS)),
        DRAFT_DRAFTING => match row {
            0..=2 => Some((up, STAGE_PARTS)),
            3 => Some((down, STAGE_BONUS)),
            _ => None,
        },
        DRAFT_SNAKE => match row {
            0 | 2 => Some((up, STAGE_ANY)),
            1 | 3 => Some((down, STAGE_ANY)),
            _ => None,
        },
        DRAFT_SNAKE_LAST => match row {
            0 | 2 => Some((up, STAGE_PARTS)),
            1 => Some((down, STAGE_PARTS)),
            3 => Some((down, STAGE_BONUS)),
            _ => None,
        },
        _ => match row {
            0 | 2 => Some((down, STAGE_ANY)),
            1 | 3 => Some((up, STAGE_ANY)),
            _ => None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hex::parse;

    /// A position in round 2 with one player to move, resources as given.
    fn table(faction: u8, home: u8, tools: i16, coins: i16, bowl: [u8; 3], scholars: u8) -> State {
        let mut rng = Rng::new(3);
        let mut st = State::new(Config { players: 3, draft: DRAFT_STANDARD as u8, map: 0, exp: 0 }, &mut rng);
        let mut legal = Vec::new();
        while st.phase != PH_ACTION {
            st.legal(&mut legal);
            st.apply(legal[0] as usize);
        }
        st.round = 2;
        let q = st.to_move();
        // an empty map with a single Workshop of the player
        for k in 0..KINDS {
            st.kinds[k] = 0;
        }
        for p in &mut st.p {
            p.occ = 0;
            p.cnt = [0; 5];
        }
        st.city = 0;
        let p = &mut st.p[q];
        (p.faction, p.home, p.tools, p.coins, p.bowl, p.scholars) = (faction, home, tools, coins, bowl, scholars);
        (p.tf, p.sail, p.palace, p.palace_on, p.comps, p.innov, p.deployed) = (0, 0, 0, false, 0, 0, 0);
        st
    }

    fn names(st: &State) -> Vec<String> {
        let mut legal = Vec::new();
        st.legal(&mut legal);
        legal.iter().map(|&a| crate::trace::describe(st, a as usize)).collect()
    }

    fn act(st: &mut State, name: &str) {
        let mut legal = Vec::new();
        st.legal(&mut legal);
        let a = legal.iter().find(|&&a| crate::trace::describe(st, a as usize) == name);
        let a = *a.unwrap_or_else(|| panic!("{name} is not possible: {:?}", names(st)));
        st.apply(a as usize);
    }

    fn put(st: &mut State, name: &str) {
        let q = st.to_move();
        st.put(q, parse(name).unwrap(), WORKSHOP, false);
    }

    // Around D0 (Desert) lie E0 (Plains, 1 spade), C0 (Wasteland, 1),
    // D1 (Mountain, 2), C1 (Lake, 3) and E1 (Forest, 3).

    /// The Workshop of a granted action on native land uses up its free spades.
    /// The shifts agree with counting hex by hex.
    #[test]
    fn board_queries_match_slow_versions() {
        let power = |st: &State, m: Mask| -> u8 {
            Bits(m).map(|x| {
                let kind = (0..KINDS).find(|&k| st.kinds[k] >> x & 1 == 1);
                kind.map_or(0, |k| POWER_VALUE[k]) + (st.annex >> x & 1) as u8
            }).sum()
        };
        let spots = |st: &State, who: usize, land: bool| -> [Mask; BRIDGE_DIRS] {
            let mut out = [0; BRIDGE_DIRS];
            for d in 0..BRIDGE_DIRS {
                for i in Bits(st.m().bridge_any[d]) {
                    let j = bridge_target(i, d).unwrap();
                    // the printed places are for all, those across land for every bridge of the Moles
                    let place = land || st.m().bridge_river[d] & bit(i) != 0 || st.p[who].faction == MOLES;
                    let own = (bit(i) | bit(j)) & st.p[who].occ != 0;
                    let built = st.bridge[..st.n_bridge as usize].contains(&(i as u8, j as u8));
                    if st.p[who].bridges < 3 && place && own && !built {
                        out[d] |= bit(i);
                    }
                }
            }
            out
        };
        let area = |st: &State, q: usize| -> u8 {
            let p = &st.p[q];
            let board = st.m().land | st.m().river;
            let (mut left, mut best) = (p.occ, 0);
            while left != 0 {
                let mut g = left & left.wrapping_neg();
                loop {
                    let mut near = st.beside(q, g) | st.by_sail(g, p.sail);
                    if p.palace_is(9) {
                        near |= expand(expand(expand(g) & board) & board);
                    }
                    if p.palace_is(9) || p.faction == MOLES {
                        near |= expand(expand(g) & board);
                    }
                    let next = g | (near & p.occ);
                    if next == g {
                        break;
                    }
                    g = next;
                }
                best = best.max(g.count_ones() as u8);
                left &= !g;
            }
            best
        };
        let mut legal = Vec::new();
        for seed in 0..60 {
            let mut rng = Rng::new(seed);
            let players = 2 + (seed % 4) as u8;
            let mut st = State::new(Config { players, draft: (seed / 4 % 5) as u8, map: (seed % 2) as u8, exp: 0 }, &mut rng);
            while !st.over() {
                for q in 0..st.n() {
                    assert_eq!(st.power_sum(st.p[q].occ), power(&st, st.p[q].occ));
                    assert_eq!(st.area(q), area(&st, q), "seed {seed}");
                    for land in [false, true] {
                        assert_eq!(st.bridge_spots(q, land), spots(&st, q, land), "seed {seed}");
                    }
                }
                st.legal(&mut legal);
                let pass = |a: u16| (A_PASS..A_CONV + NCONV).contains(&(a as usize));
                let rich = legal.iter().copied().filter(|&a| !pass(a)).collect::<Vec<_>>();
                let from = if rich.is_empty() || rng.unit() < 0.04 { &legal } else { &rich };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
    }

    /// To ask for a single main action says the same as to look for it among all, and an area
    /// that is remembered is the right one.
    #[test]
    fn single_questions_match_the_list() {
        let mut legal = Vec::new();
        for i in 0..150 {
            let mut rng = Rng::new(7000 + i);
            let players = 2 + (i % 4) as u8;
            let cfg = Config { players, draft: (i / 4 % 5) as u8, map: (i % 4 == 0) as u8, exp: (i % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            while !st.over() {
                let who = st.to_move();
                let main = st.top().kind == T_MAIN;
                if main && rng.below(4) == 0 {
                    // goods from nowhere, or random players never get far
                    let p = &mut st.p[who];
                    (p.coins, p.tools) = (p.coins + 4, p.tools + 2);
                    p.books[rng.below(4)] += 1;
                    p.gain_scholars(1);
                }
                st.legal(&mut legal);
                if main {
                    for a in 0..NACT {
                        assert_eq!(st.may(who, &st.p[who], a), legal.contains(&(a as u16)), "game {i}, action {a}");
                    }
                    assert!(legal.len() > 1 || !st.has_choice(who));
                }
                for q in 0..st.n() {
                    assert_eq!(st.area_again(q), st.area(q), "game {i}");
                }
                let more = legal.iter().copied().filter(|&a| !is_pass(a as usize)).collect::<Vec<_>>();
                let from = if more.is_empty() || rng.below(20) == 0 { &legal } else { &more };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
    }

    /// Who has not chosen a home has nowhere to use a spade, and may be asked all the same.
    #[test]
    fn no_spades_before_there_is_a_home() {
        let (mut legal, mut asked) = (Vec::new(), 0);
        for i in 0..20 {
            let mut rng = Rng::new(i);
            let cfg = Config { players: 2 + (i % 4) as u8, draft: (i % 5) as u8, map: 0, exp: (i % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            while st.phase == PH_DRAFT {
                for q in (0..st.n()).filter(|&q| st.p[q].home == NONE) {
                    asked += 1;
                    assert_eq!(st.book_target(q, BA_SPADES), st.p[q].faction == MECHAS);
                    legal.clear();
                    st.legal_main(q, &mut legal);
                    assert!(!legal.contains(&((A_SPECIAL + S_BONUS_SPADE) as u16)));
                }
                st.legal(&mut legal);
                st.apply(legal[rng.below(legal.len())] as usize);
            }
        }
        assert!(asked > 0);
    }

    #[test]
    fn native_workshop_loses_the_free_spades() {
        let mut st = table(BLESSED as u8, 0, 6, 9, [0, 0, 7], 0);
        put(&mut st, "E0");
        let who = st.to_move();
        act(&mut st, "power P6");
        act(&mut st, "build D0");
        assert_ne!(st.to_move(), who);
        assert_eq!(st.p[who].cnt[WORKSHOP], 2);
    }

    /// After a hex without a Workshop, a later one can get it if that hex
    /// needs bought spades; the other cases are played in the other order.
    #[test]
    fn workshop_on_a_later_hex() {
        let mut st = table(BLESSED as u8, 0, 6, 9, [0, 0, 7], 0);
        put(&mut st, "D0");
        let who = st.to_move();
        act(&mut st, "power P6");
        act(&mut st, "terraform E0");
        let now = names(&st);
        assert!(now.contains(&"build D1".into()) && !now.contains(&"build C0".into()), "{now:?}");
        act(&mut st, "build D1");
        assert_eq!((st.p[who].tools, st.p[who].coins), (2, 7));
        assert_ne!(st.to_move(), who);
    }

    /// Two of the three spades a hex needs can be bought in one action.
    #[test]
    fn two_of_three_spades() {
        let mut st = table(BLESSED as u8, 0, 9, 0, [7, 0, 0], 0);
        put(&mut st, "D0");
        let who = st.to_move();
        act(&mut st, "partial C1");
        assert_eq!(names(&st), ["partial C1", "skip"]);
        act(&mut st, "partial C1");
        assert_eq!(spades_between(st.terrain_at(parse("C1").unwrap()), 0), 1);
        assert_eq!(st.p[who].tools, 3);
        assert_ne!(st.to_move(), who);
    }

    #[test]
    fn payment_previews_match_the_actual_upgrade_and_leave_the_request_unchanged() {
        let mut st = table(ILLUSIONISTS, DESERT, 6, 3, [0, 1, 5], 2);
        let who = st.to_move();
        let x = parse("D5").unwrap();
        st.put(who, x, GUILD, false);
        let action = H_SCHOOL * N + x;
        let expected = Payment { tools: 3, coins: 5, power_coin: 2, ..Payment::default() };
        assert_eq!(st.payment(action), Some(expected));
        assert_eq!(st.payment(action), Some(expected));
        assert_eq!((st.p[who].coins, st.p[who].bowl), (3, [0, 1, 5]));
        st.apply(action);
        assert_eq!((st.p[who].tools, st.p[who].coins, st.p[who].bowl), (3, 0, [2, 1, 3]));
    }

    #[test]
    fn payment_previews_respect_free_actions_and_discounts() {
        let mut st = table(ILLUSIONISTS, DESERT, 6, 3, [0, 4, 1], 1);
        let who = st.to_move();
        put(&mut st, "D0");
        let x = parse("D0").unwrap();
        let guild = H_GUILD * N + x;
        assert_eq!(st.payment(guild), Some(Payment {
            tools: 2, coins: 6, power_coin: 3, burn: 2, ..Payment::default()
        }));
        st.put((who + 1) % st.n(), parse("E0").unwrap(), WORKSHOP, false);
        assert_eq!(st.payment(guild), Some(Payment { tools: 2, coins: 3, ..Payment::default() }));
        assert_eq!(st.payment(A_POWER + PA_SCHOLAR), Some(Payment { power: 2, burn: 1, ..Payment::default() }));
        assert_eq!(st.payment(A_CONV + C_PW_COIN), Some(Payment { power: 1, ..Payment::default() }));
        st.task(T_FREEGUILD, who, 0, 0);
        assert_eq!(st.payment(guild), None);
    }

    #[test]
    fn payment_previews_include_only_additional_conversions() {
        let mut p = Player::new();
        p.bowl = [0, 6, 2];
        p.scholars = 2;
        p.begin_action();
        let cost = p.pay(2, 1, 0, 1);
        assert_eq!((cost.power_tool, cost.scholar_tool, cost.power_coin, cost.burn), (1, 1, 1, 2));
        p.gain_power(4);
        assert_eq!(p.pay(0, 1, 0, 0).burn, 1);
        p.end_action();
        p.bowl = [0; 3];
        p.tools = 4;
        assert_eq!(p.pay(2, 2, 0, 0).tool_coin, 2);
    }

    /// What an action brings cannot be converted before the action is over.
    #[test]
    fn gains_are_not_converted_inside_an_action() {
        let mut p = Player::new();
        (p.tools, p.scholars, p.bowl) = (5, 1, [9, 0, 3]);
        p.begin_action();
        assert!(p.can_pay(6, 0, 0, 0));
        p.pay(5, 0, 0, 0);
        p.gain_power(9);
        p.gain_scholars(1);
        // 3 old power and 1 old scholar are worth two tools, no more
        assert!(p.can_pay(2, 0, 0, 0));
        assert!(!p.can_pay(3, 0, 0, 0));
        p.pay(1, 0, 0, 0);
        assert!(p.can_pay(1, 0, 0, 0));
        assert!(!p.can_pay(2, 0, 0, 0));
        p.pay(1, 0, 0, 0);
        assert!(!p.can_pay(1, 0, 0, 0));
        p.end_action();
        assert!(p.can_pay(1, 0, 0, 0));
    }

    /// A conversion needed late in an action moves the tokens as if it had
    /// been made before the action.
    #[test]
    fn late_conversions_count_as_made_before() {
        let mut p = Player::new();
        p.bowl = [0, 1, 3];
        p.begin_action();
        p.gain_power(3);
        assert_eq!(p.bowl, [0, 0, 4]);
        p.pay(1, 0, 0, 0);
        assert_eq!(p.bowl, [0, 4, 0]);
        assert!(!p.can_pay(0, 1, 0, 0));
        // tokens new to the game stay
        p.bowl = [0, 7, 0];
        p.begin_action();
        p.add_tokens(2);
        p.pay(1, 0, 0, 0);
        assert_eq!(p.bowl, [3, 1, 2]);
    }
}
