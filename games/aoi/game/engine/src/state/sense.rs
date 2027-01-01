//! Which actions make sense. A player may convert goods before every action,
//! and to a search "convert, then act" looks as good as the action alone: the
//! longer it thinks, the more often it ends up converting for nothing. So it
//! only gets the conversions whose goods the action to come can take, and
//! those that make room for power which would be lost otherwise.

use super::*;

/// The conversions of the current turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bill {
    open: bool,
    /// The goods at the start of the turn.
    coins: i16,
    tools: i16,
    scholars: i16,
    /// Conversions by kind for which the action has to take what they
    /// brought, or they were for nothing.
    made: [u8; NCONV],
    /// Those from power that need no purpose, as there was hardly room for
    /// more power: this much at most.
    spare: [u8; C_SCHOLAR_TOOL],
    room: u8,
    /// Those from power are fine as well if the player passes: the income
    /// would not find room.
    late: bool,
}

impl Bill {
    /// For `State::mark`.
    pub(super) fn mark(&self, m: &mut super::mark::Marker) {
        let Bill { open, coins, tools, scholars, made, spare, room, late } = self;
        m.add(*coins as u16 as u64 | (*tools as u16 as u64) << 16 | (*scholars as u16 as u64) << 32 | (*room as u64) << 48 | (*open as u64) << 56 | (*late as u64) << 57);
        m.bytes(made);
        m.bytes(spare);
    }

    fn made(&self, kinds: std::ops::Range<usize>) -> i16 {
        self.made[kinds].iter().map(|&n| n as i16).sum()
    }

    /// So many coins an action has to cost at least: those that were made
    /// have to go, and all there were before.
    fn least_coins(&self) -> i16 {
        match self.made(C_TOOL_COIN..NCONV) {
            0 => 0,
            made => self.coins + made,
        }
    }
}

/// Conversions from power, and all others.
const POWER: std::ops::Range<usize> = 0..C_SCHOLAR_TOOL;
const GOODS: std::ops::Range<usize> = C_SCHOLAR_TOOL..NCONV;
const NOTHING: [u8; C_SCHOLAR_TOOL] = [0; C_SCHOLAR_TOOL];

/// With room for no more power than this, some of it is often lost before
/// the next turn.
const ROOM: u8 = 2;
/// The same for the time between passing and the next turn, after the income.
const LATE_ROOM: u8 = 5;

#[derive(Clone, Copy, PartialEq)]
enum Room {
    Enough,
    /// Not for the income of the next round.
    Late,
    Short,
}

/// What an action takes.
#[derive(Clone, Copy, Default)]
struct Price {
    tools: i16,
    coins: i16,
    scholars: i16,
    power: i16,
    /// The coins are for a Workshop on the way, and so is one more tool.
    later: bool,
}

fn cost(tools: i16, coins: i16, scholars: i16) -> Price {
    Price { tools, coins, scholars, ..Price::default() }
}

impl Player {
    /// What it takes to terraform or build on land `d` spades from home.
    fn ground(&self, plane: usize, d: u8) -> Price {
        let (d, rate) = (d as i16, self.spade_rate());
        let gain = if self.faction == GOBLINS { 2 * d } else { 0 };
        match plane {
            H_TB => cost(d * rate + 1, (2 - gain).max(0), 0),
            H_T => cost(d * rate, 0, 0),
            _ => cost(rate, 0, 0),
        }
    }
}

impl Price {
    fn paid_by(&self, p: &Player) -> bool {
        p.can_pay(self.tools + self.later as i16, self.coins, self.power, self.scholars)
    }
}

impl State {
    fn room(&self, who: usize) -> Room {
        let room = self.p[who].room();
        if room <= ROOM {
            Room::Short
        } else if self.round < 6 && room < 24 && room <= self.income_of(who).3 + LATE_ROOM {
            Room::Late
        } else {
            Room::Enough
        }
    }

    /// Conversion `c` is about to be made: remember what it needs to be good for.
    pub(super) fn note(&mut self, who: usize, c: usize) {
        self.bill = self.noted(who, c);
    }

    fn noted(&self, who: usize, c: usize) -> Bill {
        let mut b = self.billed(who);
        let room = if c < C_SCHOLAR_TOOL { self.room(who) } else { Room::Enough };
        if room == Room::Short {
            b.spare[c] += 1;
            b.room = b.room.max(self.p[who].room());
        } else {
            b.made[c] += 1;
            if c < C_SCHOLAR_TOOL {
                b.late = room == Room::Late;
            }
        }
        b
    }

    /// The conversions so far.
    fn billed(&self, who: usize) -> Bill {
        let p = &self.p[who];
        if self.bill.open {
            self.bill
        } else {
            Bill { open: true, coins: p.coins, tools: p.tools, scholars: p.scholars as i16, ..Bill::default() }
        }
    }

    fn price(&self, who: usize, act: usize) -> Price {
        let p = &self.p[who];
        let built = |k: usize| cost(COST[k].0, COST[k].1, 0);
        let spades = Price { coins: COST[WORKSHOP].1, later: true, ..Price::default() };
        if act < G0 {
            let (plane, x) = (act / N, act % N);
            return match plane {
                H_TB | H_T => p.ground(plane, spades_between(self.terrain_at(x), p.home)),
                H_TP => p.ground(plane, 0),
                H_GUILD if self.near_opponent(who) >> x & 1 == 1 => cost(2, GUILD_COINS_NEAR, 0),
                H_GUILD => built(GUILD),
                H_SCHOOL => built(SCHOOL),
                H_PALACE => built(PALACE),
                H_UNIV => built(UNIVERSITY),
                _ => Price::default(),
            };
        }
        if let Some(i) = INNOVS.of(act) {
            return cost(0, self.innovation_cost(who, i).map_or(0, |c| c.2), 0);
        }
        if let Some(k) = BOOKS.of(act) {
            return if k == BA_SPADES { spades } else { Price::default() };
        }
        if let Some(s) = SPECIALS.of(act) {
            return match s {
                S_BONUS_SPADE | S_DEUS | S_PAL_SPADES => spades,
                S_MOLE_BRIDGE => cost(1, 0, 0),
                _ => Price::default(),
            };
        }
        match act {
            A_SAIL => cost(0, 4, 1),
            A_TERRA => cost(1, self.terra_coins(who), 1),
            A_TUNNEL => Price { tools: 1, ..spades },
            A_FLIGHT => Price { scholars: 1, ..spades },
            A_SCHOLAR..A_POWER => cost(0, 0, 1),
            A_POWER..A_BOOK => {
                let k = act - A_POWER;
                let power = POWER_COST[k] as i16 - (p.faction == ILLUSIONISTS) as i16;
                Price { power, ..if k >= PA_SPADE1 { spades } else { Price::default() } }
            }
            _ => Price::default(),
        }
    }

    /// Does the action use up books that were bought with power?
    fn reads(&self, who: usize, bought: &[bool; 4], act: usize) -> bool {
        let p = &self.p[who];
        let total = p.books_total();
        if let Some(k) = BOOKS.of(act) {
            return BOOK_COST[k] >= total;
        }
        INNOVS.of(act).and_then(|i| self.innovation_cost(who, i)).is_some_and(|(fixed, any, _)| {
            let all = fixed.iter().sum::<u8>() + any;
            (0..4).all(|d| !bought[d] || p.books[d] <= fixed[d] || total <= all)
        })
    }

    /// Does the action put a scholar on the map while the supply was empty? Then
    /// the one who became a tool only had to go back there for it.
    fn sends(&self, who: usize, b: &Bill, act: usize) -> bool {
        let p = &self.p[who];
        self.cfg.exp > 0
            && b.made[C_SCHOLAR_TOOL] == 1
            && b.scholars + p.deployed as i16 + p.chrono.count_ones() as i16 == 7
            && (act == SPECIALS.act(S_BONUS_CHRONO)
                || act < G0
                    && matches!(act / N, H_SCHOOL | H_UNIV)
                    && self.comp_left[CP_CHRONO] > 0
                    && !p.has_comp(CP_CHRONO))
    }

    /// Is no conversion on the bill for nothing if the action comes next?
    fn suits(&self, who: usize, b: &Bill, act: usize) -> bool {
        // these leave the turn open
        if !b.open || is_conversion(act) || act < G0 && act / N == H_PLACE {
            return true;
        }
        if is_pass(act) {
            // the final scoring takes the goods as they are
            return self.round < 6 && b.made(GOODS) == 0 && (b.made(POWER) == 0 || b.late);
        }
        self.takes(who, b, act, self.price(who, act))
    }

    /// The same for an action with price `x` that ends the turn. Apart from the price it only matters
    /// what books and which competency it is about.
    fn takes(&self, who: usize, b: &Bill, act: usize, x: Price) -> bool {
        let p = &self.p[who];
        let fits = |made: i16, before: i16, spare: i16, price: i16| made == 0 || price >= before + spare + made;
        // tools also pay for coins that power cannot
        let coins = (x.coins - p.coins - p.power_cap()).max(0);
        // `coin`, `tool`: those from power that need no purpose
        let goods = |coin: i16, tool: i16| {
            fits(b.made(C_TOOL_COIN..NCONV), b.coins, coin, x.coins)
                && (fits(b.made[C_SCHOLAR_TOOL] as i16, b.tools, tool, x.tools + coins) || self.sends(who, b, act))
        };
        if b.made[POWER] == NOTHING && b.spare == NOTHING {
            return goods(0, 0);
        }
        // an action that takes power makes room by itself: then nothing was needed for that
        let own = x.power + (x.coins - b.coins).max(0) + 3 * (x.tools - b.tools).max(0);
        let room = b.room as i16 + 2 * own <= ROOM as i16;
        let spare = |c: usize| if room { b.spare[c] as i16 } else { 0 };
        let made = |c: usize| (b.made[c] + b.spare[c]) as i16 - spare(c);
        let bought = [0, 1, 2, 3].map(|d| made(C_PW_BOOK + d) > 0);
        // a cost is covered from power without being asked
        made(C_PW_TOOL) + made(C_PW_COIN) == 0
            && fits(made(C_PW_SCHOLAR), b.scholars, spare(C_PW_SCHOLAR), x.scholars)
            && goods(spare(C_PW_COIN), spare(C_PW_TOOL))
            && (bought == [false; 4] || self.reads(who, &bought, act))
    }

    /// Hexes where an action of this plane suits.
    fn suiting(&self, who: usize, b: &Bill, plane: usize) -> Mask {
        let p = &self.p[who];
        let all = |x: Price| if self.takes(who, b, plane * N, x) { FULL } else { 0 };
        match plane {
            H_TB | H_T => {
                let by_distance = [0, 1, 2, 3].map(|d| all(p.ground(plane, d)));
                (0..7u8).fold(0, |m, t| m | self.terr[t as usize] & by_distance[spades_between(t, p.home) as usize])
            }
            H_GUILD => {
                let near = self.near_opponent(who);
                all(cost(COST[GUILD].0, GUILD_COINS_NEAR, 0)) & near | all(cost(COST[GUILD].0, COST[GUILD].1, 0)) & !near
            }
            H_PLACE => FULL,
            _ => all(self.price(who, plane * N)),
        }
    }

    /// Could a book of discipline `d`, bought with power, be of use?
    fn wants_book(&self, who: usize, d: usize) -> bool {
        let p = &self.p[who];
        let (total, more) = (p.books_total(), (p.power_cap() / 5) as u8);
        // any will do for a book action, so the first one is offered
        let first = d + C_PW_BOOK == (self.conv_min as usize).max(C_PW_BOOK);
        let ready = |k: usize| match k {
            BA_LEVELS => self.can_advance_any(who),
            BA_GUILD => p.occ & !self.neutral & self.kinds[WORKSHOP] != 0 && p.cnt[GUILD] < SUPPLY[GUILD],
            BA_VP => self.count_kind(who, GUILD) > 0,
            BA_SPADES => self.spade_target(who, p, 3, SP_BUILD),
            BA_SCHOLAR => p.scholars_left() > 0,
            BA_WORKSHOPS => self.count_kind(who, WORKSHOP) > 0,
            BA_HOME => p.cnt[WORKSHOP] < SUPPLY[WORKSHOP] && self.home_spots(who) != 0,
            _ => true,
        };
        let open = |k: usize| self.used_book >> k & 1 == 0 || self.can_unlock(who);
        let short = |k: usize| open(k) && BOOK_COST[k] > total && BOOK_COST[k] <= total + more;
        if first && self.book_actions.iter().any(|&k| short(k as usize) && ready(k as usize)) {
            return true;
        }
        if p.n_innov >= 3 || total + more < 5 {
            return false;
        }
        (0..XINNOV).any(|i| {
            if self.innov_at[i] == NONE || self.can_innovate(who, i) {
                return false;
            }
            let Some((fixed, any, coins)) = self.innovation_cost(who, i) else { return false };
            let lack = |d: usize| fixed[d].saturating_sub(p.books[d]);
            let fixed_lack: u8 = (0..4).map(lack).sum();
            let lacking = fixed_lack.max((fixed.iter().sum::<u8>() + any).saturating_sub(total));
            (0..d).all(|e| lack(e) == 0)
                && (lack(d) > 0 || first && lacking > fixed_lack)
                && (1..=more).contains(&lacking)
                && p.can_pay(0, coins, 5 * lacking as i16, 0)
        })
    }

    /// Is there any of this land by its distance from home, in spades?
    fn distances(&self, who: usize, land: Mask) -> [bool; 4] {
        let mut near = [false; 4];
        for t in 0..7u8 {
            near[spades_between(t, self.p[who].home) as usize] |= land & self.terr[t as usize] != 0;
        }
        near
    }

    /// Is there a main action, for a player with `goods`, that would take what has been converted
    /// and that `left` can pay for? `near`: the `distances` of the land in reach.
    ///
    /// One question for every price there is will do. Tools or coins are among what has been made,
    /// so nothing is asked about actions that cost neither, but for the projection (see `sends`).
    fn taken(&self, who: usize, b: &Bill, goods: &Player, left: &Player, near: [bool; 4]) -> bool {
        self.taken_without(who, b, goods, left, near) || self.taken_with_books(who, b, goods, left)
    }

    /// `taken` for the actions that are paid with books.
    fn taken_with_books(&self, who: usize, b: &Bill, goods: &Player, left: &Player) -> bool {
        let least = b.least_coins();
        let ok = |act: usize, x: Price| {
            x.coins >= least && x.paid_by(left) && self.takes(who, b, act, x) && self.may(who, goods, act)
        };
        let spades = BOOKS.act(BA_SPADES);
        self.book_actions.contains(&(BA_SPADES as u8)) && ok(spades, self.price(who, spades))
            || self.p[who].n_innov < 3 && goods.books_total() >= 5 && {
                let x = cost(0, self.innovation_coins(who), 0);
                (0..XINNOV).any(|i| self.innov_at[i] != NONE && ok(INNOVS.act(i), x))
            }
    }

    /// `taken` for the others.
    fn taken_without(&self, who: usize, b: &Bill, goods: &Player, left: &Player, near: [bool; 4]) -> bool {
        let (p, least) = (&self.p[who], b.least_coins());
        let fits = |act: usize, x: Price| x.coins >= least && x.paid_by(left) && self.takes(who, b, act, x);
        let other = |act: usize| fits(act, self.price(who, act)) && self.may(who, goods, act);
        let built = |plane: usize, x: Price| fits(plane * N, x) && x.paid_by(goods);
        let of = |k: usize| cost(COST[k].0, COST[k].1, 0);
        let guild = |own: Mask| {
            let (close, far) = (built(H_GUILD, cost(COST[GUILD].0, GUILD_COINS_NEAR, 0)), built(H_GUILD, of(GUILD)));
            (close || far) && {
                let near = own & self.near_opponent(who);
                close && near != 0 || far && near != own
            }
        };
        let ground = |d: u8| {
            let can = || self.spade_options_at(goods, 0, SP_BUILD, MODE_NORMAL, d..=d)[d as usize];
            near[d as usize]
                && (fits(H_TB * N, p.ground(H_TB, d)) && can().1
                    || d > 0 && fits(H_T * N, p.ground(H_T, d)) && can().0
                    || d > 1 && fits(H_TP * N, p.ground(H_TP, d)) && can().2)
        };
        let own = |to: usize| self.upgradable(p, to);
        if own(GUILD) != 0 && guild(own(GUILD))
            || own(SCHOOL) != 0 && built(H_SCHOOL, of(SCHOOL))
            || own(PALACE) != 0 && built(H_PALACE, of(PALACE))
            || own(UNIVERSITY) != 0 && built(H_UNIV, of(UNIVERSITY))
            || other(A_SAIL)
            || other(A_TERRA)
        {
            return true;
        }
        // the others cost no more coins than a Workshop
        if least > COST[WORKSHOP].1 {
            return false;
        }
        let has = p.specials();
        (0..4).any(ground)
            || other(A_POWER + PA_SPADE1)
            || other(A_POWER + PA_SPADE2)
            || p.faction == MOLES && other(A_TUNNEL)
            || p.palace_is(9) && other(A_FLIGHT)
            || [S_BONUS_SPADE, S_DEUS, S_PAL_SPADES, S_MOLE_BRIDGE, S_BONUS_CHRONO]
                .into_iter()
                .any(|s| has >> s & 1 == 1 && other(SPECIALS.act(s)))
    }

    /// Scholars that become tools: to pay with them instead of power, or
    /// because the tools become coins.
    fn wants_tool(&self, who: usize, near: [bool; 4]) -> bool {
        let p = &self.p[who];
        let mut b = self.noted(who, C_SCHOLAR_TOOL);
        let left = |k: u8| Player { scholars: p.scholars - k, tools: p.tools + k as i16, ..*p };
        let one = left(1);
        let sends = |act: usize| self.sends(who, &b, act) && self.price(who, act).paid_by(&one);
        self.taken(who, &b, p, &one, near)
            || self.cfg.exp > 0
                && p.scholars_left() == 0
                && ([H_SCHOOL, H_UNIV].into_iter().any(|plane| sends(plane * N) && self.upgrades(who, &one, plane) != 0)
                    || sends(SPECIALS.act(S_BONUS_CHRONO)) && self.may(who, &one, SPECIALS.act(S_BONUS_CHRONO)))
            || p.coins + p.power_cap() + p.tools < DEAREST
                && (1..=p.scholars).any(|k| {
                    b.made[C_SCHOLAR_TOOL] += (k > 1) as u8;
                    self.taken(who, &b, &left(k), &left(k), near)
                })
    }

    /// Is a book of discipline `d` better used as a coin? `alone`: may an action that takes no books
    /// be the reason? If not for one discipline then not for the next, which leaves fewer coins.
    fn wants_coin(&self, who: usize, d: usize, near: [bool; 4], alone: &mut bool) -> bool {
        let p = &self.p[who];
        let b = self.noted(who, C_BOOK_COIN + d);
        let mut left = *p;
        for n in &mut left.books[d..] {
            left.coins += std::mem::take(n) as i16;
        }
        *alone = *alone && self.taken_without(who, &b, &left, &left, near);
        // by itself, or by an action that takes other books
        *alone || self.taken_with_books(who, &b, &left, &left) || {
            let total = p.books_total();
            let shared = |act: usize, fixed: [u8; 4], any: u8, x: Price| {
                let need = fixed.iter().sum::<u8>() + any;
                let spare: u8 = (d..4).map(|e| p.books[e].saturating_sub(fixed[e])).sum();
                // the more coins the better
                let most = spare.min(total.saturating_sub(need)) as i16;
                most > 0
                    && (0..4).all(|e| p.books[e] >= fixed[e] + (e == d) as u8)
                    && self.suits(who, &b, act)
                    && Price { coins: x.coins - most, ..x }.paid_by(p)
            };
            let spades = A_BOOK + BA_SPADES;
            self.book_actions.contains(&(BA_SPADES as u8))
                && (self.used_book >> BA_SPADES & 1 == 0 || self.can_unlock(who))
                && shared(spades, [0; 4], BOOK_COST[BA_SPADES], self.price(who, spades))
                // these take 5 books at least
                || p.n_innov < 3
                    && total > 5
                    && (0..XINNOV).filter(|&i| self.innov_at[i] != NONE).any(|i| {
                        self.innovation_cost(who, i)
                            .is_some_and(|(fixed, any, coins)| shared(INNOVS.act(i), fixed, any, cost(0, coins, 0)))
                    })
        }
    }

    /// The legal actions without conversions that lead nowhere, and after a
    /// conversion only what it can be good for; a free bridge of the start is
    /// never left out. Returns how many are legal.
    pub fn sensible(&self, out: &mut Vec<u16>) -> usize {
        let t = self.top();
        let who = t.who as usize;
        let mut land = 0;
        if t.kind == T_MAIN {
            out.clear();
            land = self.targets(who, MODE_NORMAL);
            self.main_acts(who, land, out);
        } else {
            self.legal(out);
        }
        if t.kind == T_BRIDGE && self.round == 0 && out.len() > 1 {
            // The River Guards begin with a bridge, and every bridge is a tool each
            // round. They may do without. Nobody ever does, so the network never saw
            // what becomes of it, and long searches took it for a good idea: it
            // costs 23 points.
            let all = out.len();
            out.retain(|&a| a as usize != A_SKIP);
            return all;
        }
        if t.kind != T_MAIN || out.len() == 1 {
            return out.len();
        }
        let p = &self.p[who];
        let all = out.len();
        // the conversions are in one piece, and only passing comes after them
        let to = out.iter().rposition(|&a| is_conversion(a as usize)).map_or(all, |i| i + 1);
        let from = out[..to].iter().rposition(|&a| !is_conversion(a as usize)).map_or(0, |i| i + 1);
        let mut keep = [false; NCONV];
        if from < to {
            let room = self.room(who);
            // a city over a river hex, the last on the list, takes nothing and leaves the turn open:
            // whatever is converted, it can come next
            let river = from > 0 && out[from - 1] as usize / N == H_PLACE;
            let near = self.distances(who, land);
            // in the last round nothing comes after passing
            let crowded = room == Room::Late || room == Room::Short && (self.round < 6 || from > 0);
            let mut alone = true;
            for &a in &out[from..to] {
                let c = a as usize - A_CONV;
                keep[c] = match c {
                    C_PW_SCHOLAR => crowded || p.scholars == 0,
                    C_PW_BOOK..C_PW_TOOL => crowded || self.wants_book(who, c - C_PW_BOOK),
                    C_PW_TOOL | C_PW_COIN => crowded,
                    C_SCHOLAR_TOOL => river || self.wants_tool(who, near),
                    C_TOOL_COIN => {
                        let left = Player { tools: p.tools - 1, coins: p.coins + 1, ..*p };
                        p.coins < DEAREST && (river || self.taken(who, &self.noted(who, c), p, &left, near))
                    }
                    _ => p.coins < DEAREST && (river || self.wants_coin(who, c - C_BOOK_COIN, near, &mut alone)),
                };
            }
        }
        if !self.bill.open {
            let mut n = from;
            for i in from..to {
                if keep[out[i] as usize - A_CONV] {
                    out[n] = out[i];
                    n += 1;
                }
            }
            out.drain(n..to);
            return all;
        }
        // on the map once for each plane
        let mut hexes = [None; PLANES];
        let mut good = |a: usize| match a {
            _ if is_conversion(a) => keep[a - A_CONV],
            _ if a < G0 => *hexes[a / N].get_or_insert_with(|| self.suiting(who, &self.bill, a / N)) >> (a % N) & 1 == 1,
            _ => self.suits(who, &self.bill, a),
        };
        // a player may have got themselves into something without a way out
        if out.iter().any(|&a| good(a as usize)) {
            out.retain(|&a| good(a as usize));
        }
        all
    }
}

/// Coins of the dearest action.
const DEAREST: i16 = COST[UNIVERSITY].1;

#[cfg(test)]
mod tests {
    use super::*;

    /// One question for every price, and one for every plane of the map, say the same as to go
    /// through all actions.
    #[test]
    fn prices_stand_for_all_actions() {
        let (mut legal, mut all) = (Vec::new(), Vec::new());
        let mut found = [0; 2];
        for i in 0..150 {
            let mut rng = Rng::new(9000 + i);
            let players = 2 + (i % 4) as u8;
            let cfg = Config { players, draft: (i / 4 % 5) as u8, map: (i % 4 == 0) as u8, exp: (i % 3) as u8 };
            let mut st = State::new(cfg, &mut rng);
            while !st.over() {
                let who = st.to_move();
                let main = st.top().kind == T_MAIN;
                if main && rng.below(4) == 0 {
                    // goods from nowhere, or random players never get far
                    let p = &mut st.p[who];
                    (p.coins, p.tools) = (p.coins + rng.below(4) as i16, p.tools + rng.below(3) as i16);
                    p.books[rng.below(4)] += 1;
                    p.gain_scholars(1);
                }
                st.legal(&mut legal);
                for c in legal.iter().map(|&a| a as usize).filter(|&a| main && is_conversion(a)).map(|a| a - A_CONV) {
                    let b = st.noted(who, c);
                    for plane in 0..H_ANNEX {
                        let hexes = st.suiting(who, &b, plane);
                        assert!(Bits(st.m().land).all(|x| hexes >> x & 1 == st.suits(who, &b, plane * N + x) as Mask));
                    }
                    if c < C_SCHOLAR_TOOL {
                        continue;
                    }
                    let near = st.distances(who, st.targets(who, MODE_NORMAL));
                    let mut left = st.p[who];
                    left.exchange(c).unwrap();
                    for goods in [st.p[who], left] {
                        let mut other = st.clone();
                        (other.p[who], other.conv_min) = (goods, NCONV as u8);
                        all.clear();
                        other.legal_main(who, &mut all);
                        let good = |a: usize| !is_pass(a) && st.suits(who, &b, a) && st.price(who, a).paid_by(&left);
                        let slow = all.iter().any(|&a| good(a as usize));
                        let river = st.river_city_spots(who) != 0;
                        assert_eq!(river || st.taken(who, &b, &goods, &left, near), slow, "game {i}, conversion {c}");
                        found[slow as usize] += 1;
                    }
                }
                let more = legal.iter().copied().filter(|&a| !is_pass(a as usize)).collect::<Vec<_>>();
                let from = if more.is_empty() || rng.below(20) == 0 { &legal } else { &more };
                st.apply(from[rng.below(from.len())] as usize);
            }
        }
        assert!(found.iter().all(|&n| n > 1000), "{found:?}");
    }
}
