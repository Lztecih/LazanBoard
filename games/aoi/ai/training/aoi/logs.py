"""Games of people from Board Game Arena for the engine: python -m aoi.logs

The logs in replay_exports/game_logs (what BGA writes beside a replay, one file
for a table) say in sentences what everybody did. This program makes numbers of
the sentences and keeps the goods of all players; engine/src/bin/aoi-logs.rs
plays them again on the engine, works out what the log does not say (which tile,
where the bridge) and accepts a game only if everything fits, to the last point.
The games go to <dir>/people.aog, where self-play begins some of its own games
(see engine/src/people.rs) and the trainer finds how games of people ended.

  --watch 600   look for new logs every ten minutes
  --again       also those that did not work before, after a better converter

What became of every log stands in <dir>/people/list.jsonl. Nothing here speaks
to Board Game Arena, and nothing of a log is ever run: it is text to be read.
"""
import argparse, collections, json, os, re, subprocess, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DISC = {'Banking': 0, 'Law': 1, 'Engineering': 2, 'Medicine': 3}
BOOK = {'Energy/Fire Books': 0, 'Chemistry/Water Books': 1, 'Mechanics/Earth Books': 2, 'Medicine/Air Books': 3}
CULT = {'Fire Cult': 0, 'Water Cult': 1, 'Earth Cult': 2, 'Air Cult': 3}
GOODS = {'VP': 'vp', 'Coins': 'coins', 'Workers': 'tools', 'Priests': 'scholars', 'Power': 'power', 'anybook': 'any',
         'Spades': 'spades', 'bridges': 'bridges', 'LockBreaker': 'lock'}
TERR = {'desert': 0, 'plains': 1, 'swamp': 2, 'lakes': 3, 'forest': 4, 'mountains': 5, 'wasteland': 6}
LAND = {k.rstrip('s'): v for k, v in TERR.items()}
ICON = re.compile(r'\{(?:(\d+) )?([^{}]+)\}')

def goods(s):
    """{3 Workers} {1 Fire Cult} .. as a dict; books and levels by discipline."""
    out = collections.Counter()
    for n, name in ICON.findall(s):
        n = int(n) if n else 1
        if name in GOODS: out[GOODS[name]] += n
        elif name in BOOK: out[f'b{BOOK[name]}'] += n
        elif name in CULT: out[f'l{CULT[name]}'] += n
        elif name in TERR: out[f't{TERR[name]}'] += 1
        else: raise ValueError('unknown icon ' + name)
    return out

class Unknown(Exception): pass

FOUR = '{Fire Cult} {Water Cult} {Earth Cult} {Air Cult}'

RULES = [  # (name, regex of the text after "P1 ")
    ('first', r'has been randomly choosen to be the first player\.'),
    ('pick_faction', r'picks Faction (?P<name>[A-Za-z ]+)\.'),
    ('pick_palace', r'picks Palace (?P<n>\d+)\.'),
    ('pick_bonus', r'picks Round Bonus (?P<n>\d+)\.'),
    ('pick_terrain', r'picks Terrain (?P<name>[A-Za-z]+)\.'),
    ('plays', r'is playing the (?P<terrain>[A-Za-z]+)-(?P<name>[A-Za-z ]+) faction with (?P<gain>.*) starting VPs'),
    ('bowls', r'starts with \{(?P<a>\d+) Power\} in Bowl I and \{(?P<b>\d+) Power\} in Bowl II'),
    ('place', r'places an? (?P<what>Workshop|Tower|University) \[(?P<hex>\w+)\]'),
    ('note', r'starts with more influence in some Disciplines .*'),
    ('note', r'starts with \{\d+ anybook\} \(Starting benefits\)'),
    ('note', r'starts with \{\d+ Spades\} \(Starting benefits\)'),
    ('note', r'starts with (?:\{\d+ \w+\} )?\d+ Discipline of his choice\. \(Starting benefits\)'),
    ('select', r'selected (?P<terrain>[A-Za-z]+)-(?P<name>[A-Za-z ]+)'),
    ('decline_neutral', r'declines building a Neutral building'),
    ('largest', r'largest settlement has (?P<n>\d+) buildings'),
    ('gain', r'starts with (?P<gain>.*) \((?P<label>Starting Benefits)\)'),
    ('future_plan', r'chose Futurists special Income and Profit tiles'),
    ('decline', r'declines performing conversions'),
    ('decline_build', r'declines building a Workshop for now'),
    ('decline_benefit', r'declines receiving the benefits\.'),
    ('decline_river', r'declines building a City for now \(Palace power\)'),
    ('cancel', r'cancels their move'),
    ('note', r'uses a Time Joker .*'),
    ('note', r'declines using some Spades and loses them'),
    ('concede', r'concedes the game\.'),
    ('build', r'builds a Workshop for (?P<cost>[^()]*?)(?: \+ (?P<cost2>[^()]*?) \((?P<jump>Flight|Tunneling)\))? \[(?P<hex>\w+)\]'),
    ('upgrade', r'upgrades a (?P<what>\w+) to a (?P<to>\w+) for (?P<cost>\{.*\}) \[(?P<hex>\w+)\]'),
    ('upgrade_free', r'upgrades a (?P<what>\w+) to a (?P<to>\w+) for free \((?P<label>[^)]*)\) \[(?P<hex>\w+)\]'),
    ('down', r'downgrades a School to a Guild\.'),
    ('terraform', r'transforms a Terrain space \{(?P<a>\w+)\} → \{(?P<b>\w+)\} for (?P<cost>.*?)(?: \((?P<label>Bonus card action)\))? \[(?P<hex>\w+)\]'),
    ('leech', r'pays (?P<cost>\{\d+ VP\}) and gets (?P<gain>\{\d+ Power\}) via Structures \[(?P<hex>\w+)\]'),
    ('leech', r'gets (?P<gain>\{\d+ Power\}) via Structures \[(?P<hex>\w+)\]'),
    ('leech_no', r'declines getting Power via Structures \[(?P<hex>\w+)\]'),
    ('leech_cap', r'Power gain via Structures is capped from \{(?P<a>\d+) Power\} to \{(?P<b>\d+) Power\}'),
    ('burn', r'sacrificed \{(?P<n>\d+) Power\} in Bowl II to get \{\d+ Power\} from Bowl II to Bowl III'),
    ('tokens', r'got \{(?P<n>\d+) Power\} new power tokens in bowl III'),
    ('convert', r'makes some conversions\. Spent: (?P<cost>.*) Gained: (?P<gain>.*)'),
    ('power_action', r'spends (?P<cost>\{\d+ Power\}) to gain (?P<gain>.*) \(Power action\)'),
    ('power_bridge', r'spends (?P<cost>\{\d+ Power\}) to build a Bridge \(Power action\)'),
    ('mole_bridge', r'spends (?P<cost>\{\d+ Workers\}) to build a Bridge \(Moles Special Action\)'),
    ('book_levels', r'spends (?P<cost>.*) to gain (?P<n>\d+) ' + re.escape(FOUR) + r' \(Book action\)'),
    ('book_action', r'spends (?P<cost>.*) to gain (?P<gain>.*) \(Book action\)'),
    ('book_guild', r'spends (?P<cost>.*) upgrade a Workshop to a Guild \(Book action\)'),
    ('book_vp', r'spends (?P<cost>.*) to use the "(?P<n>\d+)VP per (?P<what>\w+)" Book action'),
    ('book_home', r'spends (?P<cost>.*) to build a Workshop \(Book action\) \[(?P<hex>\w+)\]'),
    ('unlock', r'uses a Lock Breaker on a (?P<what>Book|Power) Action'),
    ('unlock', r'uses a Lock Breaker on (?:an?|his|her|their) (?P<what>.*)'),
    ('scholar', r'sends a Scholar to the Discipline of (?P<disc>\w+)\. Forever!'),
    ('scholar_back', r'sends a Scholar to the Order of the (?P<disc>\w+) then reclaims it into his supply'),
    ('levels', r'advances \{(?P<n>\d+) \w+ Cult\} levels on the (?P<disc>\w+) Discipline(?: \((?P<label>[^)]*)\))?(?: and gains (?P<gain>\{\d+ Power\}))?'),
    ('top_taken', r"can't go beyond Discipline level (?P<n>\d+) since level \d+ is already occupied.*"),
    ('sail', r'advances on the Sailing Track for (?P<cost>.*) and gains (?P<gain>.*)'),
    ('terra', r'advances on the Terraforming Track for for (?P<cost>.*) and gains (?P<gain>.*)'),
    ('sail_free', r'advances on the Sailing Track and gains (?P<gain>.*) \((?P<label>[^)]*)\)'),
    ('terra_free', r'advances on the Terraforming Track and gains (?P<gain>.*) \((?P<label>[^)]*)\)'),
    ('note', r'gains \{\d+ anybook\} \((?:Sailing|Terraforming) Track Advancement\)'),
    ('innovation', r'spent (?P<cost>.*) to buy an Innovation'),
    ('comp', r'claims a Competency tile'),
    ('comp', r'gains a Competency tile \(Palace Tile\)'),
    ('comp_own', r'claims a special Competency tile'),
    ('city', r'founds a City'),
    ('city_river', r'founds a City on a River space \(Palace ability\)'),
    ('city_aside', r'puts a City tile aside'),
    ('city_aside', r'gains a City tile to put aside \(Palace Tile\)'),
    ('power_block', r'spends (?P<cost>\{\d+ Power\}) to block the "Build a Bridge" Power action'),
    ('annexes', r'gained (?P<n>\d+) Annexes'),
    ('annex', r'places an Annex \[(?P<hex>\w+)\]'),
    ('neutral', r'builds a Neutral Building(?: for (?P<cost>.*?)(?: \((?P<jump>Flight|Tunneling)\))?)?'),
    ('bridge', r'builds a Bridge \(Gains\)'),
    ('white_bridge', r'builds the White Bridge.*'),
    ('project', r'places a Chrono Projection(?: \((?P<label>[^)]*)\))? \[(?P<hex>\w+)\]'),
    ('unproject', r'removes a Chrono Projection and gains (?P<gain>\{1 Priests\}) \[(?P<hex>\w+)\]'),
    ('free_guild', r'can place a Guild anywhere \(Palace Tile\)'),
    ('place_guild', r'places a Guild for free \(Palace tile\) \[(?P<hex>\w+)\]'),
    ('choose_palace', r'chooses a Palace tile'),
    ('pass', r'passes(?P<first> and becomes the first player for the next round)?'),
    ('take_bonus', r'chooses a Bonus card(?: and gets (?P<gain>\{\d+ Coins\}))?'),
    ('psychics', r'gains (?P<gain>\{\d+ Power\}) and immediatly take another action \(Psychics ability\)'),
    ('goblins', r'gains (?P<gain>\{\d+ Coins\}) by using spades \(Goblins ability\)'),
    ('felines', r'gains (?P<gain>\{1 anybook\} \d+ .*) when building a City \(Felines ability\)'),
    ('lizards', r'gains (?P<gain>\{1 Spades\}) and 1 free Workshop when building a City \(Lizards ability\)'),
    ('urbaneers', r'gains (?P<gain>\{\d+ Power\}) when building a City \(Urbaneers ability\)'),
    ('settlements', r'has (?P<n>\d+) settlements'),
    ('power_value', r'buildings total power value is (?P<n>\d+)'),
    ('final_convert', r'converts (?P<cost>.*) into (?P<gain>\{\d+ Coins\})'),
    ('gain_levels', r'gains (?P<gain>(?:\{.*?\} )*)(?P<n>\d+) ' + re.escape(FOUR) + r'(?P<more>(?: \{.*?\})*) \((?P<label>[^)]*)\)'),
    ('gain', r'gains (?P<gain>\{.*\}) \((?P<label>[^)]*)\)'),
    ('gain', r'gains (?P<gain>\{.*\})'),
    ('note', r'gains \((?P<label>[^)]*)\)'),
]
RULES = [(n, re.compile(r)) for n, r in RULES]
PHASES = {'Income phase': 'income', 'Action phase': 'action', 'Science Bonuses phase': 'science', 'Clean-up phase': 'cleanup',
          'Buildings placement': 'placement', 'Starting benefits distribution': 'benefits', 'Final scoring': 'final',
          'Science scoring': 'final_science', 'Area scoring': 'final_area', 'Every player has chosen a faction and receives its matching board': 'boards',
          'This is the last round. No new bonus cards are taken.': 'last'}

# terrain of the land hexes, row by row, on the side for 3-5 players and on the other
MAPS = ['4321653210 543404532 63251266 056062154 1410453601 23501236 31241 0362062342 456051345601'.split(),
        '45013456 23262134 15400 604512 213065 3165430 25 04604324 615321065'.split()]

def ground(out, homes, n):
    """The terrain of every hex now, by the side of the board on which the first buildings stand at home."""
    first = [e for e in out if e['op'] == 'place' and e['round'] == 0]
    at = lambda m, x: int(m[ord(x[0]) - 65][int(x[1:]) - 1]) if int(x[1:]) <= len(m[ord(x[0]) - 65]) else -1
    for side in ([1, 0] if n == 2 else [0, 1] if n == 3 else [0]):
        if all(at(MAPS[side], e['hex']) == homes[e['seat']] for e in first): break
    else: return None
    now = {chr(65 + r) + str(c + 1): int(t) for r, row in enumerate(MAPS[side]) for c, t in enumerate(row)}
    for e in out:
        if e['op'] == 'terraform': now[e['hex']] = e['b']
    return now

class Goods:
    def __init__(s):
        s.vp = 0; s.coins = s.tools = s.scholars = 0; s.books = [0] * 4; s.bowl = [0, 0, 0]; s.lev = [0] * 4
    def power(s, n):
        a = min(n, s.bowl[0]); s.bowl[0] -= a; s.bowl[1] += a
        b = min(n - a, s.bowl[1]); s.bowl[1] -= b; s.bowl[2] += b
    def spend(s, n):
        s.bowl[2] -= n; s.bowl[0] += n
    def add(s, g, sign=1):
        s.vp += sign * g['vp']; s.coins += sign * g['coins']; s.tools += sign * g['tools']; s.scholars += sign * g['scholars']
        for d in range(4): s.books[d] += sign * g[f'b{d}']
        if g['power']: s.power(g['power']) if sign > 0 else s.spend(g['power'])
    def row(s):
        return [s.vp, s.coins, s.tools, s.scholars, *s.books, *s.bowl, *s.lev]
    def bad(s):
        return min([s.vp + 1, s.coins, s.tools, s.scholars, *s.books, *s.bowl]) < 0

def read(path):
    """The free Workshop of a book action stays in the log even if it was taken back: such lines are left out
    where the books for them, or later ones, would be missing."""
    x = json.loads(open(path).readline())
    ghost, moved = set(), {}
    while True:
        r = walk(x, ghost, moved)
        x['ghosts'], x['moved'] = sorted(ghost), dict(moved)
        bad = r[3]
        if not bad: return r
        homes = [e for e in r[1] if e['op'] == 'book_home' and e['seat'] == bad[0][3] and e['at'] <= bad[0][4]]
        if not homes or len(ghost) > 6: return r
        ghost.add(homes[-1]['at'])

def walk(x, ghost, moved):
    n = len(x['players'])
    seat = {p['player']: p['seat'] for p in x['players']}
    if sorted(seat.values(), key=str) != list(range(n)):
        # the boards are dealt in the order of the seats
        order = [m[1] for e in x['review_events'] if (m := re.match(r'(P\d) is playing the ', e['text']))]
        if len(order) != n: raise Unknown(f'seats {seat}')
        seat = {p: i for i, p in enumerate(order)}
        x['scores'] = [next(p['score'] for p in x['players'] if seat[p['player']] == i) for i in range(n)]
        x['elo_before_by_seat'] = [next(p['elo_before'] for p in x['players'] if seat[p['player']] == i) for i in range(n)]
    P = [Goods() for _ in range(n)]
    out, phase, final, capped, rnd = [], 'setup', False, {}, 0
    problems = []
    for at, e in enumerate(x['review_events']):
        if at in ghost: continue
        t = e['text']
        if e['kind'] == 'phase' or t.startswith('~ '):
            name = t.strip('~ ')
            if name not in PHASES: raise Unknown(t)
            phase = PHASES[name]
            if phase == 'income': rnd += 1
            if phase == 'final': final = True
            out.append(dict(op='phase', seat=-1, name=phase, move=e['move'], round=rnd)); continue
        if t.startswith(('Bonuses are awarded', 'End of game', 'This real-time table', 'This turn-based table', 'Rematch with the exact', 'In reverse turn order', 'In turn order')):
            if t.startswith('In '): out.append(dict(op='order', seat=-1, text=t, move=e['move'], round=rnd))
            continue
        m = re.fullmatch(r'Neutral player Area Score tile is (\d+)', t)
        if m: out.append(dict(op='area_tile', seat=-1, n=int(m[1]), move=e['move'], round=rnd)); continue
        m = re.fullmatch(r'No Scholars in the supply: (P\d) cannot gain a Chrono Projection', t)
        if m: out.append(dict(op='no_project', seat=seat[m[1]], move=e['move'], round=rnd, phase=phase)); continue
        m = re.fullmatch(r'Not enough Scholars in the supply: (P\d) will get only (.*)', t)
        if m: capped[seat[m[1]]] = goods(m[2])['scholars']; continue
        m = re.match(r'(P\d) (.*)$', t, re.S)
        if not m: raise Unknown(t)
        q, rest = moved.get(at, seat[m[1]]), m[2].strip()
        if at not in moved and (m := re.search(r'to build a Workshop \(Book action\) \[(\w+)\]', rest)):
            # the line can stand under the name of the next player; the land tells whose it is
            homes = {e['seat']: e['a'] for e in out if e['op'] == 'plays'}
            land = ground(out, homes, n)
            if land and homes[q] != land[m[1]]:
                real = [k for k in homes if homes[k] == land[m[1]]]
                if real: moved[at] = q = real[0]
        g = P[q]
        if final and re.match(r'gains \{\d+ VP\}', rest):
            v = int(re.match(r'gains \{(\d+) VP\}', rest)[1]); g.vp += v
            f = dict(op='final', seat=q, vp=v, text=rest, move=e['move'], round=rnd, gain=dict(vp=v), now=g.row())
            left = re.sub(r'^gains \{\d+ VP\}', '', rest)
            if m := re.search(r'\((Law|Medicine|Banking|Engineering)\)$', left): f['label'], f['disc'] = 'science', DISC[m[1]]
            elif m := re.search(r'\{(\d+) Coins\}', left): f['label'], f['n'] = 'goods', int(m[1])
            elif m := re.search(r'\d+', left): f['label'], f['n'] = 'area', int(m[0])
            else: raise Unknown(t)
            out.append(f); continue
        for name, r in RULES:
            m = r.fullmatch(rest)
            if m: break
        else: raise Unknown(t)
        d = {k: v for k, v in m.groupdict().items() if v is not None}
        ev = dict(op=name, seat=q, move=e['move'], round=rnd, phase=phase, at=at)
        for k in ('a', 'b', 'n'):
            if k in d and d[k].isdigit(): d[k] = int(d[k])
        paid = d.pop('cost', '')
        cost = goods(paid) + goods(d.pop('cost2', ''))
        gain = goods(d.pop('gain', '')) + goods(d.pop('more', ''))
        ev.update(d)
        if 'disc' in ev: ev['disc'] = DISC[ev['disc']]
        if name == 'terraform':
            ev['a'], ev['b'] = TERR[ev['a']], TERR[ev['b']]
            if m2 := re.search(r'\((Flight|Tunneling)\)', rest): ev['jump'] = m2[1]
            elif cost['scholars']: ev['jump'] = 'Flight'
            # spades that were there already; those bought stand behind the arrow
            ev['n'] = goods(paid.split('→')[0])['spades']
        if name == 'gain' and ev.get('label') == 'Tunneling':
            # with free spades only the points tell of the tunnel
            for b in reversed(out):
                if b['move'] != ev['move']: break
                if b['seat'] == q and b['op'] in ('terraform', 'build', 'neutral'):
                    b.setdefault('jump', 'Tunneling'); break
        if name in ('plays', 'select', 'pick_terrain'):
            word = ev['name'] if name == 'pick_terrain' else ev['terrain']
            ev['a'] = LAND[word.lower().rstrip('s')]
        if name == 'plays': g.vp = gain['vp']
        elif name == 'bowls': g.bowl = [ev['a'], ev['b'], 0]
        elif name == 'burn': g.bowl[1] -= 2 * ev['n']; g.bowl[2] += ev['n']
        elif name == 'tokens': g.bowl[2] += ev['n']
        elif name in ('scholar', 'scholar_back'): g.scholars -= 1
        elif name == 'levels': g.lev[ev['disc']] += ev['n']; g.add(gain)
        else:
            if q in capped and gain['scholars']:
                gain['scholars'] = capped.pop(q)
            g.add(cost, -1); g.add(gain)
        if cost: ev['cost'] = dict(cost)
        if gain: ev['gain'] = dict(gain)
        if name != 'note':
            ev['now'] = g.row(); out.append(ev)
        if g.bad(): problems.append((e['move'], t, g.row(), q, at))
    return x, out, P, problems

def line(e):
    """One event for the engine: op, seat, move, round, hex, a, b, n, discipline, what, label, jump, cost, gain, goods afterwards."""
    g = lambda d: ','.join(f'{k}:{v}' for k, v in d.items()) if d else '-'
    get = lambda k: str(e.get(k, '-')).strip().replace(' ', '_') or '-'
    what = e.get('to') or e.get('what') or e.get('name') or ('first' if e.get('first') else '-')
    return '\t'.join([e['op'], str(e['seat']), str(e['move']), str(e['round']), get('hex'), get('a'), get('b'), get('n'), get('disc'),
                      str(what).replace(' ', '_'), get('label'), get('jump'), g(e.get('cost')), g(e.get('gain')), ','.join(map(str, e['now'])) if 'now' in e else '-'])

def text_of(path):
    """A log as lines for the converter: the players' ratings and points, then every event."""
    x, events, players, problems = read(path)
    conceded = any(e['op'] == 'concede' for e in events)
    if not conceded and [g.vp for g in players] != x['scores']: raise Unknown(f"the text says {[g.vp for g in players]} points, the table {x['scores']}")
    if problems: raise Unknown(f'less than nothing after {problems[0][1]}')
    first = ['game', x['table_id'], len(players), int(conceded), ','.join(map(str, x['scores'])), ','.join(map(str, x['elo_before_by_seat']))]
    about = dict(points=x['scores'], rating=x['elo_before_by_seat'], date=(x.get('move_headers') or [{}])[0].get('time', '').split(' ')[0])
    return '\t'.join(map(str, first)) + '\n' + ''.join(line(e) + '\n' for e in events), conceded, about

MAGIC = [b'AOG1', b'AOG2', b'AOG3']  # a file with more in it has the later one, see engine/src/record.rs

def join(files, out):
    """All games of these files in one, there at once or not at all."""
    parts = [p.read_bytes() for p in files]
    tmp = Path(f'{out}.new')
    tmp.write_bytes(max((p[:4] for p in parts), key=MAGIC.index) + b''.join(p[4:] for p in parts))
    os.replace(tmp, out)

def exam_table(table):
    """Every fifth table is kept out of the lessons, always the same ones, for aoi/exam.py."""
    return int(table) % 5 == 0

class Logs:
    def __init__(self, a):
        self.a = a
        self.games = a.dir / 'people'
        self.games.mkdir(parents=True, exist_ok=True)
        self.list = self.games / 'list.jsonl'
        self.known = {}
        if self.list.exists():
            for l in self.list.read_text().splitlines():
                x = json.loads(l); self.known[x['table']] = x

    def new(self):
        """Logs that nobody has looked at yet, or that have changed since."""
        for p in sorted(self.a.logs.glob('AOI-*-Elo.jsonl')):
            t, size = p.name.split('-')[1], p.stat().st_size
            k = self.known.get(t)
            if t.isdigit() and (k is None or k['size'] != size or self.a.again and k['result'] not in ('right', 'conceded')): yield t, p, size

    def go(self):
        todo, texts, said, about = list(self.new()), [], {}, {}
        self.a.again = False
        for t, p, size in todo:
            try:
                text, conceded, about[t] = text_of(p)
                if conceded: said[t] = 'conceded'
                else: texts.append(text)
            except (Unknown, ValueError, KeyError, StopIteration) as e:
                said[t] = f'cannot read it: {e}'
        if texts:
            with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f: f.write(''.join(texts))
            r = subprocess.run([self.a.tool, f.name, f'each={self.games}', f'fills={self.a.fills}', f'from={self.a.strong}', 'to=99999', f'cap={self.a.cap}', f'threads={self.a.threads}'], capture_output=True, text=True)
            os.unlink(f.name)
            if r.returncode: raise SystemExit(f'{self.a.tool} failed: {r.stderr[-600:]}')
            for l in r.stdout.splitlines():
                w = l.split()
                if w and w[0].isdigit() and len(w) > 3 and w[0] not in said: said[w[0]] = 'right' if ' RIGHT' in l else l[l.find('STOPS'):][:300] if 'STOPS' in l else l[:300]
        for t, p, size in todo:
            self.known[t] = dict(table=t, size=size, result=said.get(t, 'no word from the converter'), **about.get(t, {}))
        if todo:
            tmp = Path(f'{self.list}.new'); tmp.write_text(''.join(json.dumps(x) + '\n' for x in self.known.values())); os.replace(tmp, self.list)
        good = [self.games / f'{t}.aog' for t, x in sorted(self.known.items()) if x['result'] == 'right']
        good = [p for p in good if p.exists() and not exam_table(p.stem)]
        out = self.a.dir / 'people.aog'
        if good and (todo or not out.exists()): join(good, out)
        if todo:
            n = collections.Counter('converted' if x['result'] == 'right' else 'conceded' if x['result'] == 'conceded' else 'not converted' for x in self.known.values())
            print(time.strftime('%d.%m. %H:%M'), len(todo), 'new logs;', ', '.join(f'{v} {k}' for k, v in n.items()), flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--logs', type=Path, default=ROOT / 'replay_exports/game_logs')
    p.add_argument('--dir', type=Path, default=ROOT / 'runs/next')
    p.add_argument('--tool', default=str(ROOT.parents[1] / 'game/engine/target/release/aoi-logs'))
    p.add_argument('--watch', type=float, default=0.0, help='look again after so many seconds')
    p.add_argument('--again', action='store_true', help='try those again that did not work')
    p.add_argument('--cap', type=int, default=30000, help='possible courses of a game that are followed at once')
    p.add_argument('--fills', type=int, default=4, help='how many times each game is kept, with other tiles on offer that nobody took')
    p.add_argument('--strong', type=int, default=450, help='what players of this rating or more chose is learnt as well')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    logs = Logs(a)
    while True:
        logs.go()
        if not a.watch: break
        time.sleep(a.watch)

if __name__ == '__main__': main()
