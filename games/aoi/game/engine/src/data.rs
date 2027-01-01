//! Component data: terrains, tiles, factions and their numbers.
//!
//! Numbers follow the official rulebook v1.2 (the version Board Game Arena
//! plays), which rebalanced Illusionists, Moles and Navigators.
//! See docs/RULES.md for sources and rulings.
//!
//! The pieces of the expansion "Future & Past" are numbered on from those of
//! the base game. The totals `NFACTIONS`, `NCOMP`, .. stay those of the base
//! game: inputs of networks, learnt tables and stored games are laid out by
//! them. Those with an X count all pieces there are.

// ---- terrains, in the order of the terraforming circle ----
pub const DESERT: u8 = 0;
pub const PLAINS: u8 = 1;
pub const SWAMP: u8 = 2;
pub const LAKE: u8 = 3;
pub const FOREST: u8 = 4;
pub const MOUNTAIN: u8 = 5;
pub const WASTELAND: u8 = 6;
pub const RIVER: u8 = 7;
pub const VOID: u8 = 8;
pub const TERRAIN_NAMES: [&str; 7] = ["Desert", "Plains", "Swamp", "Lake", "Forest", "Mountain", "Wasteland"];

/// Spades needed to turn terrain `a` into terrain `b`.
#[inline(always)]
pub const fn spades_between(a: u8, b: u8) -> u8 {
    let d = if a > b { a - b } else { b - a };
    if d > 3 {
        7 - d
    } else {
        d
    }
}

/// Terrain after `steps` spades on the shortest way from `from` to `home`.
pub const fn step_towards(from: u8, home: u8, steps: u8) -> u8 {
    let up = (home + 7 - from) % 7;
    if up <= 3 {
        (from + if steps < up { steps } else { up }) % 7
    } else {
        let down = 7 - up;
        (from + 7 - if steps < down { steps } else { down }) % 7
    }
}

// ---- disciplines ----
pub const BANKING: usize = 0;
pub const LAW: usize = 1;
pub const ENGINEERING: usize = 2;
pub const MEDICINE: usize = 3;
pub const DISC_NAMES: [&str; 4] = ["Banking", "Law", "Engineering", "Medicine"];

/// Power gained when a marker reaches a level (index = level).
pub const LEVEL_POWER: [u8; 13] = [0, 0, 0, 1, 0, 2, 0, 2, 0, 0, 0, 0, 3];

// ---- buildings ----
pub const WORKSHOP: usize = 0;
pub const GUILD: usize = 1;
pub const SCHOOL: usize = 2;
pub const UNIVERSITY: usize = 3;
pub const PALACE: usize = 4;
pub const TOWER: usize = 5;
pub const MONUMENT: usize = 6;
pub const KINDS: usize = 7;
pub const KIND_NAMES: [&str; KINDS] = ["Workshop", "Guild", "School", "University", "Palace", "Tower", "Monument"];
/// Pieces of each player-coloured building.
pub const SUPPLY: [u8; 5] = [9, 4, 3, 1, 1];
/// Power value by building kind.
pub const POWER_VALUE: [u8; KINDS] = [1, 2, 2, 3, 3, 2, 4];

/// Tool income by number of Workshops on the map (slot 5 is blank).
pub const WORKSHOP_INCOME: [u8; 10] = [1, 2, 3, 4, 5, 5, 6, 7, 8, 9];
/// Power income by number of Guilds on the map (coins are 2 each).
pub const GUILD_POWER: [u8; 5] = [0, 1, 2, 4, 6];

/// (tools, coins) for each building; Guild coins drop to 3 next to an opponent.
pub const COST: [(i16, i16); 5] = [(1, 2), (2, 6), (3, 5), (5, 8), (4, 6)];
pub const GUILD_COINS_NEAR: i16 = 3;

// ---- factions ----
pub const BLESSED: u8 = 0;
pub const FELINES: u8 = 1;
pub const GOBLINS: u8 = 2;
pub const ILLUSIONISTS: u8 = 3;
pub const INVENTORS: u8 = 4;
pub const LIZARDS: u8 = 5;
pub const MOLES: u8 = 6;
pub const MONKS: u8 = 7;
pub const NAVIGATORS: u8 = 8;
pub const OMAR: u8 = 9;
pub const PHILOSOPHERS: u8 = 10;
pub const PSYCHICS: u8 = 11;
pub const NFACTIONS: usize = 12;
pub const ARISTOCRATS: u8 = 12; // Palace or University: 1 tool, terraform and build with 2 or 3 spades
pub const FUTURISTS: u8 = 13; // three income tiles for rounds 2, 4, 6, and two for 30 and 40 points
pub const LIBELLAS: u8 = 14; // four times a competency brings 1 book, 1 level and one of their tiles
pub const MECHAS: u8 = 15; // book action: 3 VP and 1 level
pub const RIVER_GUARDS: u8 = 16; // a bridge at the start, income 1 tool per bridge
pub const URBANEERS: u8 = 17; // city: 3 power and a free Guild
pub const XFACTIONS: usize = 18;
pub const FACTION_NAMES: [&str; XFACTIONS] = [
    "Blessed", "Felines", "Goblins", "Illusionists", "Inventors", "Lizards", "Moles", "Monks", "Navigators", "Omar",
    "Philosophers", "Psychics", "Aristocrats", "Futurists", "Libellas", "Mechas", "River Guards", "Urbaneers",
];
/// Starting levels per faction (Lizards choose 2 levels freely).
pub const FACTION_SCIENCE: [[u8; 4]; XFACTIONS] = [
    [1, 1, 1, 1],
    [1, 0, 0, 1],
    [1, 0, 1, 0],
    [0, 0, 0, 2],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 2, 0],
    [0, 1, 0, 0],
    [0, 3, 0, 0],
    [1, 0, 1, 0],
    [2, 0, 0, 0],
    [1, 0, 0, 1],
    [0, 1, 1, 0],
    [0, 1, 0, 1],
    [0, 0, 0, 0],
    [0, 0, 2, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
];
/// The Futurists' tiles for the income of round 2, 4 and 6.
pub const FUTURE_NAMES: [&str; 3] = ["2 tools", "2 books", "Lock Breaker"];
/// Points at which they turn over a tile, and what is on its two sides.
pub const PROFIT_AT: [i16; 2] = [30, 40];
pub const PROFIT_NAMES: [[&str; 2]; 2] = [["4 coins", "Chrono Projection"], ["3 tools", "4 levels"]];
/// The Libellas' own tiles.
pub const NLIBELLA: usize = 4;
pub const LIBELLA_NAMES: [&str; NLIBELLA] = ["tool+Lock Breaker", "tool+3 coins", "scholar", "4 power+bridge"];
/// Pieces for all players together.
pub const LOCKS: u8 = 9;
pub const PROJECTIONS: u32 = 9;

// ---- palace tiles (numbered 1..17 as printed, 18..20 in the expansion) ----
pub const NPALACES: usize = 17;
pub const XPALACES: usize = 20;
/// (coins, tools, scholars, power, books) income of each palace tile.
pub const PALACE_INCOME: [(i16, i16, u8, u8, u8); XPALACES + 1] = [
    (0, 0, 0, 0, 0),
    (0, 0, 0, 5, 0),
    (0, 0, 0, 0, 0),
    (0, 0, 0, 2, 0),
    (0, 0, 0, 2, 0),
    (0, 0, 0, 4, 0),
    (0, 0, 0, 2, 1),
    (0, 0, 0, 4, 0),
    (2, 1, 0, 2, 0),
    (0, 0, 1, 0, 0),
    (6, 0, 0, 0, 0),
    (0, 1, 0, 0, 0),
    (0, 0, 0, 8, 0),
    (0, 0, 0, 0, 0),
    (0, 0, 0, 6, 0),
    (0, 0, 0, 6, 0),
    (0, 0, 0, 2, 1),
    (0, 0, 0, 2, 0),
    (0, 0, 1, 4, 0), // 18: 1 VP per level
    (0, 0, 0, 2, 1), // 19: pass 3 VP per city tile
    (4, 0, 0, 4, 0), // 20: 1 scholar and 4 levels at once
];

// ---- round bonus tiles ----
pub const RB_RIVER: u8 = 0; // Workshop next to river 2 VP, reach +1
pub const RB_SEND: u8 = 1; // send scholar 2 VP, income 1 scholar
pub const RB_GUILD: u8 = 2; // Guild 3 VP, income 3 power
pub const RB_BIG: u8 = 3; // pass: 4 VP per University/Palace, income 1 tool
pub const RB_SPADE: u8 = 4; // action: 1 spade, income 1 book
pub const RB_BRIDGE: u8 = 5; // action: bridge, income 1 book
pub const RB_LEVEL: u8 = 6; // action: 1 level, income 2 tools
pub const RB_SCHOOL: u8 = 7; // pass: 1 level per School, income 4 coins
pub const RB_POWER: u8 = 8; // income 4 power + 2 coins
pub const RB_COINS: u8 = 9; // income 6 coins
pub const NBONUS: usize = 10;
pub const RB_BRIDGES: u8 = 10; // pass: 3 VP per own bridge, income 3 coins
pub const RB_WORKSHOPS: u8 = 11; // pass: 1 VP per Workshop, income 1 level
pub const RB_CHRONO: u8 = 12; // action: 1 projection, income 4 power
pub const XBONUS: usize = 13;
pub const BONUS_NAMES: [&str; XBONUS] = [
    "River-workshops/+1 reach",
    "Send-scholar 2VP/+1 scholar",
    "Guild 3VP/+3 power",
    "Pass 4VP per Uni+Palace/+1 tool",
    "Spade action/+1 book",
    "Bridge action/+1 book",
    "Level action/+2 tools",
    "Pass 1 level per School/+4 coins",
    "+4 power +2 coins",
    "+6 coins",
    "Pass 3VP per bridge/+3 coins",
    "Pass 1VP per Workshop/+1 level",
    "Projection action/+4 power",
];
/// (coins, tools, scholars, power, books)
pub const BONUS_INCOME: [(i16, i16, u8, u8, u8); XBONUS] = [
    (0, 0, 0, 0, 0),
    (0, 0, 1, 0, 0),
    (0, 0, 0, 3, 0),
    (0, 1, 0, 0, 0),
    (0, 0, 0, 0, 1),
    (0, 0, 0, 0, 1),
    (0, 2, 0, 0, 0),
    (4, 0, 0, 0, 0),
    (2, 0, 0, 4, 0),
    (6, 0, 0, 0, 0),
    (3, 0, 0, 0, 0),
    (0, 0, 0, 0, 0),
    (0, 0, 0, 4, 0),
];

// ---- scoring events ----
pub const EV_WORKSHOP: u8 = 0;
pub const EV_GUILD: u8 = 1;
pub const EV_SCHOOL: u8 = 2;
pub const EV_BIG: u8 = 3; // Palace or University
pub const EV_SPADE: u8 = 4;
pub const EV_LEVEL: u8 = 5;
pub const EV_CITY: u8 = 6;
pub const EV_TRACK: u8 = 7; // sailing or terraforming step
pub const EV_INNOVATION: u8 = 8;
pub const EV_BORDER: u8 = 9; // Workshop on a border hex (final round tile)
pub const EVENTS: usize = 10;
pub const NEVENTS: usize = 10;

// ---- science bonus rewards on round tiles ----
pub const RW_SCHOLAR: u8 = 0;
pub const RW_POWER4: u8 = 1;
pub const RW_BOOK: u8 = 2;
pub const RW_SPADE: u8 = 3;
pub const RW_COIN: u8 = 4;
pub const RW_TOOL: u8 = 5;
pub const RW_POWER3: u8 = 6;

pub struct RoundTile {
    pub event: u8,
    pub vp: i16,
    pub disc: usize,
    pub per: u8,
    pub reward: u8,
}
pub const NROUND: usize = 12;
pub const ROUND_TILES: [RoundTile; NROUND] = [
    RoundTile { event: EV_WORKSHOP, vp: 2, disc: LAW, per: 3, reward: RW_SCHOLAR },
    RoundTile { event: EV_WORKSHOP, vp: 2, disc: BANKING, per: 3, reward: RW_POWER4 },
    RoundTile { event: EV_GUILD, vp: 3, disc: LAW, per: 3, reward: RW_BOOK },
    RoundTile { event: EV_GUILD, vp: 3, disc: MEDICINE, per: 4, reward: RW_SPADE },
    RoundTile { event: EV_SCHOOL, vp: 4, disc: BANKING, per: 1, reward: RW_COIN },
    RoundTile { event: EV_BIG, vp: 5, disc: MEDICINE, per: 2, reward: RW_TOOL },
    RoundTile { event: EV_BIG, vp: 5, disc: BANKING, per: 2, reward: RW_TOOL },
    RoundTile { event: EV_SPADE, vp: 2, disc: ENGINEERING, per: 1, reward: RW_COIN },
    RoundTile { event: EV_LEVEL, vp: 1, disc: MEDICINE, per: 3, reward: RW_BOOK },
    RoundTile { event: EV_CITY, vp: 5, disc: ENGINEERING, per: 4, reward: RW_SPADE },
    RoundTile { event: EV_TRACK, vp: 3, disc: ENGINEERING, per: 3, reward: RW_SCHOLAR },
    RoundTile { event: EV_INNOVATION, vp: 5, disc: LAW, per: 2, reward: RW_POWER3 },
];
pub const ROUND_SPADE_TILE: u8 = 7;
pub const ROUND_NAMES: [&str; NROUND] = [
    "Workshop2|Law3>scholar",
    "Workshop2|Bank3>4pw",
    "Guild3|Law3>book",
    "Guild3|Med4>spade",
    "School4|Bank1>coin",
    "Palace/Uni5|Med2>tool",
    "Palace/Uni5|Bank2>tool",
    "Spade2|Eng1>coin",
    "Level1|Med3>book",
    "City5|Eng4>spade",
    "Track3|Eng3>scholar",
    "Innovation5|Law2>3pw",
];

/// Final round tiles: (event, vp).
pub const NFINAL: usize = 4;
pub const FINAL_TILES: [(u8, i16); NFINAL] = [(EV_WORKSHOP, 2), (EV_GUILD, 3), (EV_BORDER, 3), (EV_SCHOOL, 4)];
pub const FINAL_NAMES: [&str; NFINAL] = ["Workshop2", "Guild3", "BorderWorkshop3", "School4"];

// ---- power actions: cost ----
pub const PA_BRIDGE: usize = 0;
pub const PA_SCHOLAR: usize = 1;
pub const PA_TOOLS: usize = 2;
pub const PA_COINS: usize = 3;
pub const PA_SPADE1: usize = 4;
pub const PA_SPADE2: usize = 5;
pub const POWER_COST: [u8; 6] = [3, 3, 4, 4, 4, 6];
pub const POWER_NAMES: [&str; 6] = ["Bridge", "1 scholar", "2 tools", "7 coins", "1 spade", "2 spades"];

// ---- book actions: cost ----
pub const BA_POWER: usize = 0; // 5 power
pub const BA_LEVELS: usize = 1; // 2 levels in one discipline
pub const BA_COINS: usize = 2; // 6 coins
pub const BA_GUILD: usize = 3; // free Workshop -> Guild
pub const BA_VP: usize = 4; // 2 VP per Guild
pub const BA_SPADES: usize = 5; // 3 spades
pub const NBOOKACT: usize = 6;
pub const BA_SCHOLAR: usize = 6; // 1 scholar
pub const BA_WORKSHOPS: usize = 7; // 1 VP per Workshop
pub const BA_HOME: usize = 8; // free Workshop on any native hex without a building
pub const XBOOKACT: usize = 9;
pub const BOOK_COST: [u8; XBOOKACT] = [1, 1, 2, 2, 2, 3, 1, 2, 2];
pub const BOOK_NAMES: [&str; XBOOKACT] = [
    "5 power", "2 levels", "6 coins", "free guild upgrade", "2VP per guild", "3 spades", "1 scholar", "1VP per workshop",
    "free workshop on a native hex",
];

// ---- city tiles ----
pub const CT_TOOLS: usize = 0; // 4 VP, 3 tools
pub const CT_SPADES: usize = 1; // 5 VP, terraform and build with 2 spades
pub const CT_BOOKS: usize = 2; // 5 VP, 2 books
pub const CT_COINS: usize = 3; // 6 VP, 6 coins
pub const CT_LEVELS: usize = 4; // 7 VP, 1 level in each discipline
pub const CT_POWER: usize = 5; // 8 VP, 8 power
pub const CT_SCHOLAR: usize = 6; // 8 VP, 1 scholar
pub const NCITY: usize = 7;
pub const CT_LOCK: usize = 7; // 6 VP, 1 Lock Breaker
pub const XCITY: usize = 8;
pub const CITY_VP: [i16; XCITY] = [4, 5, 5, 6, 7, 8, 8, 6];
pub const CITY_NAMES: [&str; XCITY] = [
    "4VP+3tools", "5VP+2spades", "5VP+2books", "6VP+6coins", "7VP+levels", "8VP+8power", "8VP+scholar", "6VP+Lock Breaker",
];

// ---- competency tiles ----
pub const CP_TOOL_LEVEL: usize = 0; // income 1 tool + 1 level
pub const CP_VP_COINS: usize = 1; // income 3 VP + 2 coins
pub const CP_BOOK_POWER: usize = 2; // income 1 book + 1 power
pub const CP_ONCE: usize = 3; // now 1 tool, 5 VP, 2 coins
pub const CP_SPADES: usize = 4; // now terraform and build with 2 spades
pub const CP_ANNEX: usize = 5; // now 2 annexes
pub const CP_POWER: usize = 6; // action: 4 power
pub const CP_SEND: usize = 7; // send scholar: 2 VP
pub const CP_CITY: usize = 8; // pass: 2 VP per city tile
pub const CP_BORDER: usize = 9; // Workshop on border hex: 3 VP
pub const CP_TOWER: usize = 10; // now a Tower, income 2 power + 2 coins
pub const CP_LOWEST: usize = 11; // pass: VP = lowest discipline level
/// Kinds in the base game, and always the places for them on the display.
pub const NCOMP: usize = 12;
pub const CP_LOCK: usize = 12; // now 1 book and 1 Lock Breaker
pub const CP_FOUND: usize = 13; // city: 4 VP and 1 book
pub const CP_CHRONO: usize = 14; // now 1 projection, 6 power, 1 tool
pub const CP_REACH: usize = 15; // now 1 tool, reach +1 for good
pub const CP_GUILDS: usize = 16; // action: 1 VP and 1 coin per Guild
pub const XCOMP: usize = 17;
pub const COMP_NAMES: [&str; XCOMP] = [
    "tool+level income",
    "3VP+2c income",
    "book+pw income",
    "once 1t5VP2c",
    "2 spades",
    "2 annexes",
    "4pw action",
    "send-scholar 2VP",
    "pass 2VP/city",
    "border workshop 3VP",
    "tower",
    "pass lowest level",
    "book+Lock Breaker",
    "city 4VP+book",
    "projection+6pw+tool",
    "tool, reach +1",
    "1VP+1c per guild action",
];

// ---- innovation tiles ----
pub const IN_DEUS: usize = 0;
pub const IN_TRADE: usize = 1;
pub const IN_PROF: usize = 2;
pub const IN_ARCH: usize = 3;
pub const IN_CENSUS: usize = 4;
pub const IN_COLLEGE: usize = 5;
pub const IN_COMMS: usize = 6;
pub const IN_LEAGUE: usize = 7;
pub const IN_LIBRARY: usize = 8;
pub const IN_SEWER: usize = 9;
pub const IN_STEAM: usize = 10;
pub const IN_STEEL: usize = 11;
pub const IN_WORKSHOP: usize = 12;
pub const IN_GUILD: usize = 13;
pub const IN_SCHOOL: usize = 14;
pub const IN_UNIVERSITY: usize = 15;
pub const IN_PALACE: usize = 16;
pub const IN_MONUMENT: usize = 17;
pub const NINNOV: usize = 18;
pub const IN_PONTE: usize = 18; // a bridge; bridges are worth 1 power in cities, and pay when one is founded
pub const IN_METROPOLIS: usize = 19; // largest group of 6 / 7 / 8 buildings: 12 / 18 / 24 VP
pub const IN_CONSTITUTION: usize = 20; // VP = power of all own buildings
pub const XINNOV: usize = 21;
pub const INNOV_NAMES: [&str; XINNOV] = [
    "Deus Ex Machina",
    "Trading Routes",
    "Professors",
    "Architecture",
    "Census",
    "Colleges",
    "Communications",
    "League of Cities",
    "Libraries",
    "Sewerage",
    "Steam Power",
    "Steel",
    "Workshop (n)",
    "Guild (n)",
    "School (n)",
    "University (n)",
    "Palace (n)",
    "Monument",
    "Ponte Vecchio",
    "Metropolis",
    "Constitution",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terraform_circle() {
        assert_eq!(spades_between(DESERT, SWAMP), 2);
        assert_eq!(spades_between(DESERT, WASTELAND), 1);
        assert_eq!(spades_between(DESERT, FOREST), 3);
        assert_eq!(spades_between(MOUNTAIN, DESERT), 2);
        for a in 0..7u8 {
            for b in 0..7u8 {
                let d = spades_between(a, b);
                assert!(d <= 3);
                assert_eq!(step_towards(a, b, d), b);
                for s in 0..=d {
                    assert_eq!(spades_between(step_towards(a, b, s), b), d - s);
                }
            }
        }
    }

    #[test]
    fn each_discipline_is_on_three_round_tiles() {
        for d in 0..4 {
            assert_eq!(ROUND_TILES.iter().filter(|t| t.disc == d).count(), 3);
        }
    }
}
