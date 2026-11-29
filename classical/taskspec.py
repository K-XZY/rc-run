from __future__ import annotations
import math
import re
from dataclasses import dataclass, field
try:
    from .spec import GoalSpec, PartRef, SceneEstimate, TaskSpec
    from .kit_tables import FIXTURE_NOMINAL, PARTS, SEATS
except ImportError:
    from spec import GoalSpec, PartRef, SceneEstimate, TaskSpec
    from kit_tables import FIXTURE_NOMINAL, PARTS, SEATS
KINDS = ('bolt', 'nut', 'washer')
HOLES = ('bore_m16', 'bore_m24', 'bore_m30')
POCKETS = ('hex_m24', 'hex_m30', 'hex_m36')

def kind_of(pid: str) -> str:
    return PARTS[pid]['kind']

def size_of(pid: str) -> float:
    p = PARTS[pid]
    return {'bolt': p.get('d', 0.0), 'nut': p.get('af', 0.0), 'washer': p.get('od', 0.0)}[p['kind']]

def length_of(pid: str) -> float:
    p = PARTS[pid]
    return p.get('L', size_of(pid))

def canonical_seat(pid: str) -> str:
    for sid, s in SEATS.items():
        if s.get('part') == pid:
            return sid
    return ''

def washer_covers(washer: str, hole: str) -> bool:
    s = SEATS[hole]
    return PARTS[washer]['od'] > s['size'] + 2 * s['chamfer']

def washer_fits_bolt(washer: str, bolt: str) -> bool:
    w, b = (PARTS[washer], PARTS[bolt])
    return b['d'] < w['hole'] < b['af']

def fits_seat(pid: str, seat: str) -> bool:
    if seat == 'tray':
        return True
    k = kind_of(pid)
    if SEATS[seat]['kind'] == 'hole' and k == 'washer':
        return washer_covers(pid, seat)
    return SEATS[seat].get('part') == pid
NUMBER_WORDS = {'two': '2', 'three': '3', 'four': '4', 'five': '5'}
SIZE_SMALL = ('smaller', 'smallest', 'small', 'little', 'littlest', 'tiny', 'tinier', 'tiniest', 'thinner', 'thinnest', 'narrower', 'narrowest', 'lighter', 'lightest', 'slimmer', 'slimmest', 'skinnier', 'skinniest', 'lesser', 'minor', 'short', 'shorter', 'shortest', 'stubbier', 'stubbiest', 'mini')
SIZE_LARGE = ('larger', 'largest', 'large', 'bigger', 'biggest', 'big', 'huge', 'thicker', 'thickest', 'wider', 'widest', 'heavier', 'heaviest', 'fatter', 'fattest', 'chunkier', 'chunkiest', 'greater', 'long', 'longer', 'longest', 'major', 'giant', 'hefty', 'heftier', 'heftiest')
SIZE_MIDDLE = ('middle-sized', 'medium-sized', 'mid-sized', 'medium', 'intermediate', 'middle', 'mid', 'second-largest', 'second-smallest', 'second-biggest')
LENGTH_WORDS = ('short', 'shorter', 'shortest', 'long', 'longer', 'longest', 'stubbier', 'stubbiest')
SIZE_ALL = SIZE_SMALL + SIZE_LARGE + SIZE_MIDDLE
_SIZE_RE = '|'.join(sorted((re.escape(w) for w in SIZE_ALL), key=len, reverse=True))
KIND_NOUN = {'bolt': 'bolt', 'bolts': 'bolt', 'screw': 'bolt', 'screws': 'bolt', 'nut': 'nut', 'nuts': 'nut', 'washer': 'washer', 'washers': 'washer', 'ring': 'washer', 'rings': 'washer', 'part': None, 'parts': None, 'piece': None, 'pieces': None, 'fastener': None, 'fasteners': None, 'item': None, 'items': None, 'component': None, 'components': None, 'object': None, 'objects': None, 'one': None, 'ones': None, 'hardware': None}
_NOUN_RE = '|'.join(sorted(KIND_NOUN, key=len, reverse=True))
PLURAL_NOUNS = {k for k in KIND_NOUN if k.endswith('s') and k not in ('bolts',) or k == 'bolts'} - {'hardware'}
SEAT_NOUN_RE = 'hex pockets?|pockets?|holes?|trays?|box(?:es)?'
_REPL = [('[’‘`]', "'"), ('[“”]', '"'), ('\\s+', ' '), ('\\bhexagonal\\b|\\bhex-shaped\\b|\\bhexagon-shaped\\b|\\bsix-sided\\b|\\bhexagon\\b', 'hex'), ('\\bmillimet(?:re|er)s?\\b|\\bmm\\b', 'mm'), ('(\\d)\\s*-?\\s*mm\\b', '\\1 mm'), ('\\bm\\s*(\\d{2})\\s*[x×]\\s*(\\d{2,3})\\b', 'm\\1x\\2'), ('\\bm\\s+(\\d{2})\\b', 'm\\1'), ('\\b(\\d{2})\\s*[x×]\\s*(\\d{2,3})\\b', 'm\\1x\\2'), ('\\bheads?[- ]up\\b', 'head-up'), ('\\bheads?[- ]down\\b', 'head-down'), ('\\bhead[- ]first\\b', 'head-first'), ('\\b(?:middle|medium|mid)[- ]?siz(?:ed|e)\\b', 'middle-sized'), ('\\bmidsize[d]?\\b', 'middle-sized'), ('\\bsecond[- ](largest|biggest)\\b', 'second-largest'), ('\\bsecond[- ](smallest)\\b', 'second-smallest'), ('\\bleft[- ]hand(?: side)?\\b', 'left'), ('\\bright[- ]hand(?: side)?\\b', 'right'), ('\\bcent(?:re|er)\\b', 'middle'), ('\\b(?:sockets?|recess(?:es)?|slots?|cavit(?:y|ies)|cut-?outs?|nests?|pits?)\\b', 'pocket'), ('\\bhex (?:holes?|openings?)\\b', 'hex pocket'), ('\\bhex-pocket\\b', 'hex pocket'), ('\\b(?:bores?|bore holes?|boreholes?|openings?|round holes?)\\b', 'hole'), ('\\b(?:bins?|baskets?|troughs?|containers?|receptacles?|dish(?:es)?|catch tray|tray area|trays)\\b', 'tray'), ('\\b(?:jig|holder)\\b', 'fixture'), ('\\bcap screws?\\b|\\bmachine screws?\\b|\\bhex bolts?\\b|\\bmachine bolts?\\b', 'bolt'), ('\\bhex nuts?\\b', 'nut'), ('\\bflat washers?\\b|\\bplain washers?\\b', 'washer'), ("\\b(?:the )?robot(?:'s)? (?:arm|base)\\b|\\bthe (?:arm|gripper)\\b|\\bthe base of the robot\\b", 'the robot'), ("\\b(?:the )?(?:fixture|box|block)'s (?:face|side|front face|wall)\\b", 'the fixture'), (f'\\b({_SIZE_RE}) (?:one )?of (?:the |these |those |all )?(?:(?:two|three|four|\\d) )?({_NOUN_RE}|hex pockets?|pockets?|holes?)\\b', '\\1 \\2'), (f'\\b({_SIZE_RE}) of (?:the |these |those )?(?:two|three|four|\\d)\\b', '\\1 one'), (f'\\b(bolt|nut|washer|part|piece|one) (?:that|which) (?:is|looks) (?:the )?({_SIZE_RE})(?: one)?\\b', '\\2 \\1')]
_REPL = [(re.compile(a), b) for a, b in _REPL]

def _singular(noun: str) -> str:
    if noun.startswith('hex pocket'):
        return 'pocket'
    if noun.startswith('box'):
        return 'box'
    return noun[:-1] if noun.endswith('s') and noun not in ('glass',) else noun
DOMAIN_WORDS = ('tray', 'hole', 'holes', 'pocket', 'pockets', 'socket', 'bolt', 'bolts', 'washer', 'washers', 'nuts', 'smaller', 'smallest', 'larger', 'largest', 'bigger', 'biggest', 'shorter', 'shortest', 'longer', 'longest', 'matching', 'standing', 'insert', 'middle-sized', 'upright', 'through', 'fixture', 'recess', 'screw', 'place', 'drop', 'seat', 'matches', 'inside', 'into', 'over', 'flat')
KNOWN_WORDS = set('hold holds holed whole home hope hose holy role pole mole sole hall hell hull howl holt\ngray grey pray play trap stray treys array trays toy try bold boot belt colt jolt molt volt boat bolted\nnets outs cuts huts ruts nubs nuns guts washed washes masher lager larder digger rigger bugger lounger longed\nwatching patching batching catching hatching rocket locket pocketed sockets screws screwed place placed places\nplane plate space drip drop drops crop prop seal sea seats sear beat heat meat neat feat sat set sets sit\nonto into unto over oven ever flat flap flag slat float fiat inset insect invert inserts inserted\nsmaller tallest taller middle-size uprights though thorough trough cover covers covered covering lover mover\nhover clover rover large small long short big tall wide narrow thick thin heavy light other\nacross after against alone anywhere around before begin belongs beside bigger biggest bolt bolts bore both\nbring carry closest correct could cover deposit down drop each edge ends face farther farthest find first fits\nfixture flat from furthest goes grab grasp hang have head head-down head-first head-up heavier heaviest\nhexagonal hole holes insert inserting inside into keep laid large larger largest laying leaning leave left\nlies lift lighter long longer longest lower lying made make matches matching middle middle-sized mount mouth\nmove nearer nearest need needs nuts once only onto opening other over part parts pick place placing please\nplug pocket pockets pointing push putting reaches recess relocate remove rest rests right robot same seat\nseating second-largest shank shorter shortest should sits size sized slide slip slot smaller smallest socket\nstand standing stands start starting stays stood sure table take takes task that their then there thread three\nthrough toss touching transfer tray turn until upright washer washers well where with without your'.split())

def _edit1(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return len(diff) == 2 and diff[1] == diff[0] + 1 and (a[diff[0]] == b[diff[1]]) and (a[diff[1]] == b[diff[0]])
    if len(a) > len(b):
        a, b = (b, a)
    for i in range(len(b)):
        if b[:i] + b[i + 1:] == a:
            return True
    return False

def fix_typos(t: str) -> tuple[str, list[str]]:
    fixed = []
    known = KNOWN_WORDS | set(SIZE_ALL) | set(KIND_NOUN)

    def sub(m: re.Match) -> str:
        w = m.group(0)
        if len(w) < 4 or w in known or w in DOMAIN_WORDS:
            return w
        hits = [d for d in DOMAIN_WORDS if _edit1(w, d)]
        if len(hits) == 1:
            fixed.append(f'{w}->{hits[0]}')
            return hits[0]
        return w
    return (re.sub('[a-z][a-z-]*', sub, t), fixed)
_LAST_TYPOS: list[str] = []

def normalise(text: str) -> str:
    t = ' ' + text.strip().lower() + ' '
    t, typos = fix_typos(t)
    _LAST_TYPOS[:] = typos
    for rx, rep in _REPL:
        t = rx.sub(rep, t)
    t = re.sub(f'\\b(the (?:{_SIZE_RE})) (bolt|nut|washer|hole|pocket|hex pocket)s\\b', '\\1 \\2', t)
    return re.sub('\\s+', ' ', t).strip()

@dataclass
class Mention:
    kind: str | None
    start: int
    end: int
    text: str
    size: str = ''
    by_length: bool = False
    msize: int = 0
    mlen: int = 0
    mm: float = 0.0
    pos: tuple = ()
    state: str = ''
    state_rel: bool = False
    other: bool = False
    plural: bool = False
    pronoun: bool = False
    negated: bool = False
    owner_of_seat: bool = False
    priority: bool = False
    state_not: str = ''

    @property
    def qualified(self) -> bool:
        return bool(self.size or self.msize or self.mm or self.mlen or self.pos or self.other or self.state_not or (self.state and self.state_rel))

    def signature(self) -> tuple:
        return (self.kind, self.size, self.msize, self.mlen, self.mm, self.pos, self.state if self.state_rel else '', self.other, self.state_not)

@dataclass
class SeatMention:
    start: int
    end: int
    text: str
    kind: str
    seat: str = ''
    canonical: bool = False
    owner: Mention | None = None
    generic: bool = False
    pronoun: bool = False
    source: bool = False
    plural: bool = False
    note: str = ''
_MOD_WORD = '(?:' + _SIZE_RE + '|other|remaining|second|last|standing|upright|lying|leaning|flat|loose|lone|single|only|same|nearer|nearest|closer|closest|farther|farthest|further|furthest|near|far|left|right|leftmost|rightmost|front|back|rear|m\\d{2}x\\d{2,3}|m\\d{2}|\\d+(?:\\.\\d+)? mm(?:[- ]long)?|\\d+(?:\\.\\d+)?-mm|hex|grey|gray|metal|plastic|printed|tilted|propped|toppled|fallen)'
_PART_RE = re.compile('\\b(?P<det>the|a|an|that|this|each|every|both|either|all(?: the)?|both the|any|another|its|one)?\\s*(?P<pre>(?:' + _MOD_WORD + '[ ,]+(?:and )?)*)(?P<noun>' + _NOUN_RE + ')\\b')
_BARE_DESIG = re.compile('\\bthe (?P<d>m\\d{2}x\\d{2,3}|m\\d{2})\\b(?! ?(?:' + _NOUN_RE + '|hole|pocket|hex))')
_PRONOUN_RE = re.compile('\\b(it|them|itself)\\b')
_POS_POST = re.compile("^\\s*(?:,\\s*)?(?:that is |which is |that's |that lies |that sits |lying |sitting |located |placed |found )?(?:(?P<nf>nearer|nearest|closer|closest|next|near|nearby|by|beside|farther|farthest|further|furthest|far|away)(?: away)?\\s*(?:to|from|of)?\\s*(?:the |you|me)\\s*(?P<ref>tray|robot|fixture|box|block|you|me|us|camera)?)")
_LR_POST = re.compile('^\\s*(?:,\\s*)?(?:that is |which is |lying |sitting )?(?:on|to|at) the (?:far |very )?(?P<lr>left|right|front|back|rear)(?: side| end)?(?: of the (?:table|row))?')
_STATE_POST = re.compile("^\\s*(?:,\\s*)?(?P<rel>that |which |that is |which is |that's )?(?:currently |still )?(?P<st>standing|stands|stood|is standing|upright|standing upright|lying|lies|is lying|lying down|leaning|leans|is leaning|leant|propped|resting|rests|sitting|sits|on edge|on its edge)(?P<tail>(?: up| upright| flat| down)?(?: on its (?:head|side|edge|flat|end)| on (?:a|one of its) (?:side )?flats?| on edge| against the (?:fixture|box|block)| on the (?:fixture|box|block)| on the table| up against the (?:fixture|box|block))*)")
_DESIG_POST = re.compile('^\\s*(?:with|of) (?:an? |the )?(?P<d>m\\d{2}x\\d{2,3}|m\\d{2}|\\d+(?:\\.\\d+)? mm)(?: thread| size| shank| diameter| across| outside diameter| long| length)*')
_FEAT_POST = re.compile('^\\s*(?:,\\s*)?(?:with|having|that has|which has) (?:the |a |an )?(?P<adj>' + _SIZE_RE + ') (?P<feat>shank|head|hole|thread|body|diameter|length|bore|inner hole|cent(?:re|er) hole|width|outside diameter)\\b|^\\s*(?:,\\s*)?whose (?P<feat2>shank|head|hole|thread|body|diameter|length) is (?:the )?(?P<adj2>' + _SIZE_RE + ')\\b')
_STATE_NEG = re.compile("^\\s*(?:,\\s*)?(?:that|which) (?:is not|isn't|is no longer|does not stand|doesn't stand|is not standing|isn't standing) ?(?P<st>standing|lying|leaning|upright|on its head|up)?")
_LEN_POST = re.compile("^\\s*(?:that is |which is |that's )?(?P<n>\\d+(?:\\.\\d+)?) mm long")
_OWNER_FROM_RE = re.compile('^\\s*(?:from|off|out of|away from|near|beside|next to|against|by)\\s*$')

def _size_word(w: str) -> tuple[str, bool]:
    if w in ('second-largest', 'second-biggest'):
        return ('rank2', False)
    if w == 'second-smallest':
        return ('rank1', False)
    if w in SIZE_MIDDLE:
        return ('middle', False)
    if w in SIZE_SMALL:
        return ('small', w in LENGTH_WORDS)
    if w in SIZE_LARGE:
        return ('large', w in LENGTH_WORDS)
    return ('', False)

def _apply_desig(m: Mention, d: str) -> None:
    d = d.strip()
    mm_ = re.match('m(\\d{2})x(\\d{2,3})', d)
    if mm_:
        m.msize, m.mlen = (int(mm_.group(1)), int(mm_.group(2)))
        return
    mm_ = re.match('m(\\d{2})$', d)
    if mm_:
        m.msize = int(mm_.group(1))
        return
    mm_ = re.match('(\\d+(?:\\.\\d+)?)[ -]mm', d)
    if mm_:
        m.mm = float(mm_.group(1))
        if 'long' in d:
            m.mlen = int(round(m.mm))
            m.mm = 0.0

def _state_word(st: str, tail: str) -> str:
    s = st + ' ' + tail
    if re.search('lean|propped|against|rest', s):
        return 'leaning'
    if re.search('edge|flat(?:s)?\\b.*on|on (?:a|one of its) (?:side )?flat', s) or ('on its side' in s and False):
        return 'on_edge'
    if re.search('stand|stood|upright|on its head|on its end', s):
        return 'standing'
    if re.search('lying|lies|flat|down|on its side|on the table|sit', s):
        return 'lying'
    return ''

def find_part_mentions(text: str, masked: list[tuple[int, int]]) -> list[Mention]:
    out: list[Mention] = []
    for mt in _PART_RE.finditer(text):
        s, e = (mt.start('noun'), mt.end('noun'))
        if any((a <= s < b for a, b in masked)):
            continue
        noun = mt.group('noun')
        det = (mt.group('det') or '').strip()
        pre = (mt.group('pre') or '').strip()
        if noun in ('one', 'ones') and (not (det or pre)):
            continue
        if noun == 'one' and det in ('one',):
            continue
        if noun in ('part', 'parts') and re.search('\\b(?:on|for|in|of) $', text[:mt.start()][-4:]) and (not det):
            continue
        start = mt.start('det') if det else mt.start('pre') if pre else s
        if det == 'its':
            continue
        m = Mention(KIND_NOUN[noun], start, e, '')
        if noun.endswith('s') and noun != 'ones' or det in ('both', 'all', 'all the', 'both the', 'each', 'every'):
            m.plural = noun.endswith('s') or det in ('both', 'all', 'all the', 'both the', 'each', 'every')
        if det == 'another':
            m.other = True
        for w in re.findall('m\\d{2}x\\d{2,3}|m\\d{2}|\\d+(?:\\.\\d+)? mm(?:[- ]long)?|\\d+(?:\\.\\d+)?-mm|[a-z-]+', pre):
            if re.match('m\\d{2}|\\d', w):
                _apply_desig(m, w)
                continue
            sz, bl = _size_word(w)
            if sz and (not m.size):
                m.size, m.by_length = (sz, bl)
                if w == 'middle' and False:
                    pass
            elif w in ('other', 'remaining', 'second', 'last'):
                m.other = True
            elif w in ('standing', 'upright'):
                m.state, m.state_rel = ('standing', True)
            elif w in ('lying', 'flat', 'fallen', 'toppled'):
                m.state, m.state_rel = ('lying', True)
            elif w in ('leaning', 'tilted', 'propped'):
                m.state, m.state_rel = ('leaning', True)
            elif w in ('nearer', 'nearest', 'closer', 'closest', 'near'):
                m.pos = ('near', '')
            elif w in ('farther', 'farthest', 'further', 'furthest', 'far'):
                m.pos = ('far', '')
            elif w in ('left', 'leftmost'):
                m.pos = ('left',)
            elif w in ('right', 'rightmost'):
                m.pos = ('right',)
            elif w in ('front',):
                m.pos = ('near', 'robot')
            elif w in ('back', 'rear'):
                m.pos = ('far', 'robot')
        end = e
        for _ in range(4):
            rest = text[end:]
            pm = _POS_POST.match(rest)
            if pm and pm.group('nf'):
                nf = pm.group('nf')
                ref = pm.group('ref') or ''
                ref = {'box': 'fixture', 'block': 'fixture', 'you': 'robot', 'me': 'robot', 'us': 'robot', 'camera': 'robot'}.get(ref, ref)
                if not ref and (not re.search('(you|me)\\s*$', pm.group(0))):
                    break
                ref = ref or 'robot'
                near = nf in ('nearer', 'nearest', 'closer', 'closest', 'next', 'near', 'nearby', 'by', 'beside')
                m.pos = ('near' if near else 'far', ref)
                end += pm.end()
                continue
            if m.pos and len(m.pos) == 2 and (not m.pos[1]):
                pm = re.match('^\\s*(?:to|from) (?:the )?(tray|robot|fixture|box|block|you)', rest)
                if pm:
                    ref = {'box': 'fixture', 'block': 'fixture', 'you': 'robot'}.get(pm.group(1), pm.group(1))
                    m.pos = (m.pos[0], ref)
                    end += pm.end()
                    continue
            pm = _LR_POST.match(rest)
            if pm:
                lr = pm.group('lr')
                m.pos = (lr,) if lr in ('left', 'right') else ('near', 'robot') if lr == 'front' else ('far', 'robot')
                end += pm.end()
                continue
            pm = _DESIG_POST.match(rest)
            if pm:
                _apply_desig(m, pm.group('d') + (' long' if 'long' in pm.group(0) else ''))
                end += pm.end()
                continue
            pm = _FEAT_POST.match(rest)
            if pm:
                adj = pm.group('adj') or pm.group('adj2')
                feat = pm.group('feat') or pm.group('feat2')
                sz, bl = _size_word(adj)
                m.size = sz
                m.by_length = bl or (feat in ('shank', 'length') and adj in LENGTH_WORDS)
                end += pm.end()
                continue
            pm = _STATE_NEG.match(rest)
            if pm and m.kind != 'washer':
                st = pm.group('st') or ('standing' if 'stand' in pm.group(0) else '')
                m.state_not = 'standing' if st in ('standing', 'upright', 'on its head', 'up') else st
                if m.state_not:
                    end += pm.end()
                    continue
            pm = _LEN_POST.match(rest)
            if pm:
                m.mlen = int(round(float(pm.group('n'))))
                end += pm.end()
                continue
            pm = _STATE_POST.match(rest)
            if pm and m.kind != 'washer':
                st = _state_word(pm.group('st'), pm.group('tail') or '')
                if st:
                    m.state = st
                    m.state_rel = bool(pm.group('rel')) or st in ('leaning',) or 'against' in pm.group(0) or (st == 'standing' and 'head' not in pm.group(0) and (re.search('\\b(?:up|upright)\\b', pm.group(0)) is not None) and (m.kind is None or re.search('\\b(?:onto|on to|over|on|around|to|down)\\s*$', text[:m.start]) is not None))
                    if m.state_rel:
                        end += pm.end()
                        continue
            break
        if m.pos and len(m.pos) == 2 and (not m.pos[1]):
            m.pos = (m.pos[0], 'robot')
        if m.size == 'middle' and 'middle' in pre.split() and ('middle-sized' not in pre):
            pass
        m.end = end
        m.text = text[m.start:end]
        out.append(m)
    for mt in _BARE_DESIG.finditer(text):
        s = mt.start()
        if any((a <= s < b for a, b in masked)) or any((o.start <= s < o.end for o in out)):
            continue
        m = Mention(None, s, mt.end(), mt.group(0))
        _apply_desig(m, mt.group('d'))
        out.append(m)
    out.sort(key=lambda x: x.start)
    return out
_SEAT_RE = re.compile('\\b(?P<det>the|a|an|its|their|his|her|each|one|any)?\\s*(?P<pre>(?:(?:' + _SIZE_RE + '|matching|own|correct|right|proper|appropriate|corresponding|respective|same-sized|empty|vertical|round|hex|\\d+(?:\\.\\d+)? mm|m\\d{2}x\\d{2,3}|m\\d{2}|left|leftmost|rightmost|first|last|end|nearest|closest|farthest|furthest|nearer|farther|outer|inner|fixture|box) )*)(?P<noun>' + SEAT_NOUN_RE + ')\\b')
_SEAT_POST_CANON = re.compile('^\\s*(?:that |which )?(?:(?:best |exactly )?(?:matches|matching|fits|fitting|suits|suiting|takes|corresponds to|corresponding to|is made for|was made for|made for|meant for|designed for|intended for|sized for|is sized for|cut for|that is for|for|of|in|with)\\s+(?:its|it|their|them)(?:\\s+(?:own\\s+)?(?:size|diameter|thread|width|shape))?|(?:of|with) (?:the )?(?:right|correct|matching|same) size|of its own size|(?:that is |which is )?its own|that (?:it|they) (?:fits?|belongs?) (?:in|into|to)|where it belongs|it belongs in|it fits|it goes in)\\b')
_SEAT_POST_OWNER = re.compile('^\\s*(?:that |which )?(?:matches|fits|suits|takes|is made for|was made for|made for|meant for|designed for|intended for|sized for|for|of)\\s+(?=(?:the|a|an)\\b)')
_SEAT_POST_SIZE = re.compile('^\\s*(?:that is |which is |,\\s*)?(?:(?:of|with) (?:the |a )?(?P<a>medium|middle|intermediate|middling|average|smallest|largest|biggest|small|large|big) size|(?:of|with) (?:the |a )?middle-sized\\b|(?P<n>neither the (?:biggest|largest) nor the smallest|neither the smallest nor the (?:biggest|largest)|in the middle of the size range|between the other two(?: in size)?)|the (?P<b>smallest|largest|biggest|middle-sized|middle one|medium one|tiniest|widest|narrowest))\\b')
_SEAT_POST_SKIP = re.compile('^\\s*(?:of the (?:3|three|2|two) |(?:in|on|of) the (?:fixture|box|block|row|line)\\b|in the row|of the row|on the fixture|in the fixture|of the fixture|in the box|on the box|of the box|on top of the fixture)')
_SEAT_POST_POS = re.compile('^\\s*(?:that is |which is |,\\s*)?(?:(?P<nf>nearest|closest|nearer|closer|next|farthest|furthest|farther|further)\\s*(?:to|from)?\\s*the (?P<ref>tray|robot|parts|table)|(?:in|at) the (?P<mid>middle)(?: of the row)?|(?:on|at|to) the (?:far )?(?P<lr>left|right)(?: end| side)?|at (?:the|either) (?P<end>end))')

def find_seat_mentions(text: str, masked: list[tuple[int, int]]) -> list[SeatMention]:
    out: list[SeatMention] = []
    for mt in _SEAT_RE.finditer(text):
        s = mt.start('noun')
        if any((a <= s < b for a, b in masked)):
            continue
        noun = _singular(mt.group('noun'))
        det = (mt.group('det') or '').strip()
        pre = (mt.group('pre') or '').strip()
        start = mt.start('det') if det else mt.start('pre') if pre else s
        sm = SeatMention(start, mt.end('noun'), '', kind=noun)
        if mt.group('noun').endswith('s') and noun != 'box':
            sm.plural = True
        words = pre.split()
        if 'hex' in words and noun == 'hole':
            sm.kind = 'pocket'
        if det in ('its', 'their'):
            sm.canonical = True
        if det == 'their':
            sm.plural = True
        joined = pre
        for w in re.findall('\\d+(?:\\.\\d+)? mm|m\\d{2}x\\d{2,3}|m\\d{2}|[a-z-]+', joined):
            if w in ('matching', 'own', 'correct', 'right', 'proper', 'appropriate', 'corresponding', 'respective', 'same-sized'):
                sm.canonical = True
            elif re.match('\\d', w) or re.match('m\\d{2}', w):
                sm.note = w
            elif w in ('leftmost', 'left'):
                sm.note = 'pos:left'
            elif w in ('rightmost',):
                sm.note = 'pos:right'
            elif w in ('nearest', 'closest', 'nearer'):
                sm.note = 'pos:near'
            elif w in ('farthest', 'furthest', 'farther'):
                sm.note = 'pos:far'
            else:
                sz, _ = _size_word(w)
                if sz:
                    sm.note = 'size:' + sz + (':mid-word' if w == 'middle' else '')
        end = mt.end('noun')
        for _ in range(3):
            rest = text[end:]
            pm = _SEAT_POST_CANON.match(rest)
            if pm:
                sm.canonical = True
                end += pm.end()
                continue
            pm = _SEAT_POST_SIZE.match(rest)
            if pm and sm.kind in ('hole', 'pocket'):
                w = pm.group('a') or pm.group('b') or ''
                if pm.group('n') or 'middle-sized' in pm.group(0) or w in ('medium', 'middle', 'intermediate', 'middling', 'average', 'middle-sized', 'middle one', 'medium one'):
                    sm.note = 'size:middle'
                else:
                    sz, _ = _size_word({'tiniest': 'smallest', 'widest': 'largest', 'narrowest': 'smallest'}.get(w, w))
                    sm.note = 'size:' + sz if sz else sm.note
                sm.generic = False
                end += pm.end()
                continue
            pm = _SEAT_POST_SKIP.match(rest)
            if pm:
                end += pm.end()
                continue
            pm = _SEAT_POST_POS.match(rest)
            if pm and sm.kind in ('hole', 'pocket'):
                if pm.group('nf'):
                    near = pm.group('nf') in ('nearest', 'closest', 'nearer', 'closer', 'next')
                    sm.note = f"pos:{('near' if near else 'far')}:{pm.group('ref')}"
                elif pm.group('mid'):
                    sm.note = 'pos:middle'
                elif pm.group('lr'):
                    sm.note = 'pos:' + pm.group('lr')
                end += pm.end()
                continue
            pm = _SEAT_POST_OWNER.match(rest)
            if pm and sm.kind in ('hole', 'pocket'):
                ms = find_part_mentions(text[end + pm.end():], [])
                if ms and ms[0].start == 0:
                    o = ms[0]
                    o.start += end + pm.end()
                    o.end += end + pm.end()
                    o.owner_of_seat = True
                    sm.owner = o
                    sm.canonical = True
                    end = o.end
                    continue
            break
        sm.end = end
        sm.text = text[sm.start:end]
        if sm.kind in ('hole', 'pocket') and (not (sm.canonical or sm.note or sm.owner)):
            sm.generic = True
        before = text[max(0, sm.start - 16):sm.start]
        if re.search('\\b(?:from|off|out of|away from|beside|next to|near|nearer|nearest|closest to|closer to|farther from|further from|against|leaning on|by)\\s*$', before):
            sm.source = True
        out.append(sm)
    return out
_CONN = re.compile("\\s*,?\\s*\\b(?P<c>(?:and |but )?(?:only )?(?:once|when|as soon as|after|now that) (?:it|that|this|they) (?:is|are|has been|have been|'s|lies|sits|stands) (?:there|in|in place|done|placed|seated|down|flat|finished|set|in position)(?![a-z ]*\\b(?:hole|pocket|tray)\\b[^,;]*,)|(?:and )?with (?:that|this|it) (?:in place|done|there|finished|seated|set)|(?:and )?that done|and then|and only then|and only after that|and after that|and afterwards|and finally|and next|after that|after this|after it is (?:in|done|placed|there|seated)|after doing (?:that|so|this)|only after that|only then|afterwards|then|finally|next(?! to)|followed by|later|before you|before|after you have|after you've|after you|after having|but only after|only after|but after|after|once you have|once you've|once that is done|once|as soon as|when you have|starting with|beginning with|and also|and|but|as well as|plus)\\b\\s*,?\\s*")
_THEN_RE = re.compile('(?:and |but )?(?:only )?(?:once|when|as soon as|after|now that) (?:it|that|this|they) |(?:and )?with (?:that|this|it) |(?:and )?that done')
_THEN = {'and then', 'and only then', 'and only after that', 'and after that', 'and afterwards', 'and finally', 'and next', 'after that', 'after this', 'only after that', 'only then', 'afterwards', 'then', 'finally', 'next', 'followed by', 'later', 'once that is done'}
_AFTER = {'after you have', "after you've", 'after you', 'after having', 'after', 'once you have', "once you've", 'once', 'as soon as', 'when you have', 'but only after', 'only after', 'but after'}
_SEQ_WORDS = re.compile('\\b(first|firstly|then|before|after|afterwards|once|begin|start|next|finally|followed by|only then|last|lastly|second|until)\\b')

@dataclass
class Clause:
    text: str
    conn: str
    sent: int
    idx: int = 0
    exec_key: float = 0.0

def split_clauses(norm: str) -> list[Clause]:
    sents = [s.strip() for s in re.split('[.;!?:]+(?:\\s|$)', norm) if s.strip()]
    clauses: list[Clause] = []
    key = 0.0
    for si, sent in enumerate(sents):
        lead = re.match('^(first(?:ly)?|to (?:start|begin) with|lastly|finally|last)\\b', sent)
        lead_bucket = (0 if lead.group(1).startswith(('first', 'to')) else 2) if lead else 1
        sent = re.sub('^(?:now|please|also|next|first(?:ly)?|finally|lastly|to (?:start|begin|finish)|start by|begin by|then)\\s*,?\\s*', lambda m: m.group(0) if m.group(0).startswith(('then',)) else '', sent)
        head_conn = ''
        hm = re.match("^(after you have|after you've|after you|after having|after|before you|before|once you have|once|as soon as|when you have|when)\\b\\s*", sent)
        parts: list[tuple[str, str]] = []
        sm_ = re.match('^(?:start(?:ing)?|begin(?:ning)?) (?:with|from) ', sent)
        wm_ = re.match('^with (?=(?:the|a|an) [^,]*\\b(?:lying|sitting|standing|placed|laid|set|seated|resting|in|over|on)\\b[^,]*\\b(?:hole|pocket|tray|bolt)\\b[^,]*,)', sent)
        if hm and ',' in sent:
            head_conn = 'after' if not hm.group(1).startswith('before') else 'before'
            head, rest = sent[hm.end():].split(',', 1)
            parts.append((head_conn + '-head', head.strip()))
            sent = rest.strip()
        elif wm_:
            head, rest = sent[wm_.end():].split(',', 1)
            parts.append(('after-head', head.strip()))
            sent = rest.strip()
        elif sm_ and re.search(',| and ', sent[sm_.end():]):
            head, rest = re.split(',| and ', sent[sm_.end():], maxsplit=1)
            parts.append(('start', head.strip()))
            sent = rest.strip()
        pos = 0
        conn = ''
        segs: list[tuple[str, str]] = []
        for cm in _CONN.finditer(sent):
            c = cm.group('c')
            seg = sent[pos:cm.start()].strip(' ,')
            segs.append((conn, seg))
            conn = c
            pos = cm.end()
        segs.append((conn, sent[pos:].strip(' ,')))
        segs2: list[tuple[str, str]] = []
        for c, seg in segs:
            bits = re.split(',\\s+(?=(?:the|a|an) (?:[a-z0-9-]+ ){0,3}(?:bolt|nut|washer|screw|ring)s?\\b[^,]*\\b(?:tray|hole|pocket|box)\\b)', seg)
            if len(bits) > 1 and re.search('\\b(?:tray|hole|pocket|box)\\b', bits[0]):
                segs2.append((c, bits[0]))
                segs2.extend((('and', b) for b in bits[1:]))
            else:
                segs2.append((c, seg))
        segs = [(c, g) for c, g in segs2 if re.search('[a-z]{3,}', g) and re.sub('\\b(?:only|also|too|as well|please|then|now|just)\\b', '', g).strip(' ,')]
        parts.extend(segs)
        sent_clauses: list[Clause] = []
        for c, seg in parts:
            if not seg:
                continue
            if c.endswith('-head') or c == 'start':
                pass
            elif c in ('starting with', 'beginning with'):
                c = 'start'
            elif c in _THEN or _THEN_RE.match(c):
                c = 'then'
            elif c in _AFTER:
                c = 'after'
            elif c.startswith('before'):
                c = 'before'
            elif c in ('and also', 'but', 'as well as', 'plus'):
                c = 'and' if c != 'but' else 'but'
            sent_clauses.append(Clause(seg, c, si))
        order = list(range(len(sent_clauses)))
        for i, cl in enumerate(sent_clauses):
            if cl.conn == 'after' and i > 0 and _has_content(cl.text):
                j = order.index(i)
                order.pop(j)
                k = order.index(i - 1)
                while k > 0 and sent_clauses[order[k]].conn in ('and', '') and (not _has_part(sent_clauses[order[k]].text)) and (order[k] > 0):
                    k -= 1
                order.insert(k, i)
        for cl in sent_clauses:
            if cl.conn == 'after-head':
                cl.conn = 'after'
        if sent_clauses and sent_clauses[0].conn == 'before-head' and (len(sent_clauses) > 1):
            order = order[1:] + [0]
        buckets = [1] * len(sent_clauses)
        group: list[int] = []
        groups: list[list[int]] = []
        for i, cl in enumerate(sent_clauses):
            if i > 0 and cl.conn not in ('and', '', 'but'):
                groups.append(group)
                group = []
            group.append(i)
        groups.append(group)
        for gi, grp in enumerate(groups):
            own = {}
            for i in grp:
                tx = re.sub('head-first|next to', '', sent_clauses[i].text)
                if re.search('\\b(?:first|firstly|to begin with|before anything else)\\b', tx):
                    own[i] = 0
                elif re.search('\\b(?:second|secondly)\\b', tx):
                    own[i] = 1
                elif re.search('\\b(?:last|lastly|finally|at the end)\\b', tx):
                    own[i] = 2
            group_b = lead_bucket if gi == 0 and lead_bucket != 1 else next(iter(set(own.values()))) if len(set(own.values())) == 1 else 1
            for i in grp:
                buckets[i] = own.get(i, group_b)
        for rank, i in enumerate(order):
            sent_clauses[i].exec_key = key + rank + 10000.0 * buckets[i]
        key += len(sent_clauses) + 1
        clauses.extend(sent_clauses)
    for i, c in enumerate(clauses):
        c.idx = i
    return clauses

def _has_content(t: str) -> bool:
    return bool(re.search('\\b(' + _NOUN_RE + '|hole|pocket|tray)\\b', t)) and (not re.fullmatch('\\s*(it|that|this)\\b.*', t))

def _has_part(t: str) -> bool:
    return bool(re.search('\\b(' + _NOUN_RE + ')\\b', t))
PLACE_VERBS = ('put', 'place', 'set', 'drop', 'insert', 'seat', 'stand', 'lay', 'move', 'carry', 'bring', 'transfer', 'slide', 'thread', 'fit', 'lower', 'push', 'slot', 'sit', 'rest', 'position', 'deposit', 'stick', 'plug', 'mount', 'load', 'return', 'store', 'stow', 'toss', 'pop', 'leave', 'cover', 'add', 'stack', 'hang', 'nest', 'settle', 'relocate', 'shift', 'get', 'feed', 'pass', 'guide', 'seat', 'stood', 'laid', 'lie', 'dropping', 'placing', 'putting', 'inserting', 'seating', 'standing', 'laying', 'moving', 'setting', 'sliding', 'threading', 'fitting', 'lowering', 'covering', 'pushing', 'carrying', 'bringing', 'do', 'turn', 'tip', 'flip', 'rotate', 'drive', 'screw', 'sink', 'deliver', 'dump', 'throw')
ACQUIRE_VERBS = ('pick', 'take', 'grab', 'grasp', 'lift', 'find', 'locate', 'fetch', 'collect', 'start', 'begin', 'choose', 'select', 'identify', 'get', 'hold', 'seize', 'pinch', 'retrieve', 'picking', 'taking', 'grabbing', 'lifting', 'finding')
_VERB_RE = re.compile('\\b(' + '|'.join(sorted(set(PLACE_VERBS + ACQUIRE_VERBS), key=len, reverse=True)) + ')\\b')
_STAND_RE = re.compile('\\b(stand|stands|standing|stood|upright|on its head|head-down|head down|shank up|shank pointing up|shank-up|shank facing up|shank upward|vertical|vertically|on end|erect|on its end|head on the (?:tray )?floor|head at the bottom)\\b')
_NEG_RE = re.compile("\\b(do not|don't|dont|never|must not|mustn't|should not|shouldn't|avoid|without (?:moving|touching)|not|ignore|leave (?P<obj>[^,]*?)(?: alone| where (?:it|they) (?:is|are|lies|lie|stands)| on the table| untouched| in place| as (?:it|they) (?:is|are)| be)|keep (?P<obj2>[^,]*?) (?:out of|away from|off)|rather than|instead of|except|but not|leaving)\\b")

@dataclass
class Frame:
    clause: Clause
    parts: list[Mention]
    seats: list[SeatMention]
    residual: str
    moved: Mention | None = None
    moved_is_pronoun: bool = False
    verb: str = ''
    acquire_only: bool = False
    seat: SeatMention | None = None
    seat_pronoun: bool = False
    on: Mention | None = None
    on_pronoun: str = ''
    stand: bool = False
    elliptical: bool = False
    same_as_prev: bool = False
    negated: list[Mention] = field(default_factory=list)
    plural_all: bool = False

def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for a, b in spans:
        for i in range(a, min(b, len(chars))):
            chars[i] = '_'
    return ''.join(chars)

def analyse_clause(cl: Clause) -> Frame:
    t = cl.text
    parts0 = find_part_mentions(t, [])
    part_spans = [(m.start, m.end) for m in parts0]
    seats = find_seat_mentions(t, [(a, b) for a, b in part_spans])
    owner_spans = [(s.owner.start, s.owner.end) for s in seats if s.owner]
    parts = [m for m in parts0 if not any((a <= m.start < b for a, b in owner_spans))]
    residual = _mask(t, [(m.start, m.end) for m in parts] + [(s.start, s.end) for s in seats] + owner_spans)
    fr = Frame(cl, parts, seats, residual)
    vm = _VERB_RE.search(residual)
    fr.verb = vm.group(1) if vm else ''
    for nm in _NEG_RE.finditer(residual):
        w = nm.group(1)
        if w.startswith('leave') and (not re.search('alone|where|on the table|untouched|in place|as (?:it|they)', w)):
            continue
        if w == 'not' and re.search('\\bnot\\b\\s+(?:only|just)\\b', residual[nm.start():nm.start() + 12]):
            continue
        neg_at = nm.start()
        for m in parts:
            if m.start >= neg_at - 1 and (w.startswith(('leave', 'keep')) and m.start <= nm.end() or not w.startswith(('leave', 'keep'))):
                if m.start >= neg_at:
                    m.negated = True
    for m in parts:
        if m.negated:
            fr.negated.append(m)
    live = [m for m in parts if not m.negated]
    first_pron = _PRONOUN_RE.search(residual)
    if live and (not first_pron or live[0].start < first_pron.start() or _pron_is_target(residual, first_pron)):
        fr.moved = live[0]
    elif first_pron and (not _pron_is_target(residual, first_pron)):
        fr.moved_is_pronoun = True
    elif live:
        fr.moved = live[0]
    if fr.moved and fr.moved.plural and (fr.moved.kind is None) and (not (fr.moved.size or fr.moved.msize)):
        fr.plural_all = True
    dests = [s for s in seats if not s.source]
    if dests:
        strong = [s for s in dests if s.kind in ('tray', 'hole', 'pocket') and (not s.generic)]
        generic = [s for s in dests if s.generic]
        boxes = [s for s in dests if s.kind == 'box']
        fr.seat = strong[-1] if strong else generic[-1] if generic else boxes[-1] if boxes else None
    sp = re.search('\\b(?:in there|there|(?:in|into|inside|within) (?:it|them)|over (?:it|them)|across it|onto it)\\b', residual)
    if sp and (not fr.seat):
        fr.seat_pronoun = True
        fr.seat_pron_text = sp.group(0)
    kind = fr.moved.kind if fr.moved else ''
    others = [m for m in live if m is not fr.moved]
    if kind == 'washer' or fr.moved_is_pronoun:
        bolts = [m for m in others if m.kind == 'bolt' or (m.kind is None and m.state == 'standing')]
        if bolts:
            fr.on = bolts[0]
        elif re.search('\\b(?:its|the) shank\\b|\\bthe standing\\b|\\bthe head of\\b', residual):
            fr.on_pronoun = 'bolt'
    if kind == 'bolt' or fr.moved_is_pronoun:
        washers = [m for m in others if m.kind == 'washer']
        if washers and kind == 'bolt':
            fr.on = washers[0]
        elif re.search('\\b(?:through|via|on top of|onto|on to|on) (?:it|them)\\b', residual) and kind == 'bolt':
            fr.on_pronoun = 'washer'
            fr.seat_pronoun = False if fr.seat_pronoun and re.search('\\bthrough|on top of\\b', residual) else fr.seat_pronoun
    pose_text = residual
    fr.stand = bool(_STAND_RE.search(pose_text))
    if fr.moved and fr.moved.state == 'standing' and (not fr.moved.state_rel):
        fr.stand = True
    if fr.verb == 'leave' and fr.moved is not None and (not (fr.seat or fr.on or fr.seat_pronoun or fr.on_pronoun)) and (not fr.stand) and (not re.search('\\b(?:in|into|over|on|onto|inside|flat|there)\\b', residual[fr.moved.end:])):
        fr.moved.negated = True
        fr.negated.append(fr.moved)
        fr.moved = None
        fr.stand = False
    fr.same_as_prev = bool(re.search('\\b(?:do the same|same (?:way|thing)|likewise|similarly|repeat)\\b', residual))
    fr.elliptical = not fr.verb or fr.same_as_prev
    if fr.verb in ACQUIRE_VERBS and (not (fr.seat or fr.on or fr.seat_pronoun or fr.on_pronoun)):
        fr.acquire_only = True
    return fr

def _pron_is_target(residual: str, pm: re.Match) -> bool:
    before = residual[max(0, pm.start() - 12):pm.start()]
    return bool(re.search('\\b(?:through|into|in|inside|over|onto|on top of|on|around|across|beside|next to|after|under|within|with)\\s*$', before))

@dataclass
class SeatSpec:
    kind: str = ''
    seat: str = ''
    canonical: bool = False
    owner: Mention | None = None
    generic: bool = False
    note: str = ''
    plural: bool = False
    text: str = ''

@dataclass
class SymGoal:
    part: Mention
    seat: SeatSpec | None = None
    on: Mention | None = None
    on_kind: str = ''
    stand: bool = False
    exec_key: float = 0.0
    clause: int = 0
    inherited: bool = False

def _spec(sm: SeatMention) -> SeatSpec:
    return SeatSpec(sm.kind, sm.seat, sm.canonical, sm.owner, sm.generic, sm.note, sm.plural, sm.text)

def build_goals(frames: list[Frame], notes: list[str]) -> tuple[list[SymGoal], list[Mention], list[Mention]]:
    goals: list[SymGoal] = []
    negated: list[Mention] = []
    mentions: list[Mention] = []
    last_part: Mention | None = None
    last_seat: SeatSpec | None = None
    last_goal: SymGoal | None = None
    last_by_kind: dict[str, Mention] = {}
    pending: list[tuple[Frame, Mention]] = []
    plural_pending: SeatSpec | None = None

    def goal_for(m: Mention) -> SymGoal | None:
        for g in goals:
            if g.part is m:
                return g
        return None
    for i, fr in enumerate(frames):
        for m in fr.parts:
            mentions.append(m)
        for s in fr.seats:
            if s.owner:
                mentions.append(s.owner)
        negated += fr.negated
        nxt = frames[i + 1] if i + 1 < len(frames) else None
        if fr.clause.conn == 'start':
            if fr.moved is not None:
                fr.moved.priority = True
                last_part = fr.moved
                for m in fr.parts:
                    if m.kind:
                        last_by_kind[m.kind] = m
            continue
        seat = _spec(fr.seat) if fr.seat else None
        if fr.seat_pronoun and last_seat is not None:
            seat = last_seat
        owners = [s.owner for s in fr.seats if s.owner is not None]
        if fr.moved is None and owners and (last_part is None or (fr.moved_is_pronoun and last_part is None)):
            last_part = owners[-1]
        moved = fr.moved
        if fr.moved_is_pronoun:
            moved = last_part
        if moved is None and fr.plural_all is False and (fr.moved is None):
            if seat is not None:
                if pending and pending[-1][0].clause.sent == fr.clause.sent and (seat.kind != 'box'):
                    pf, pm = pending.pop()
                    g = SymGoal(pm, seat, exec_key=fr.clause.exec_key, clause=fr.clause.idx)
                    g.stand = pf.stand or fr.stand
                    goals.append(g)
                    last_goal = g
                elif last_goal is not None and last_goal.clause == i - 1 and last_goal.seat and last_goal.seat.generic:
                    last_goal.seat = seat
                last_seat = seat
            continue
        if fr.plural_all:
            plural_pending = seat
            if seat is not None:
                last_seat = seat
            continue
        if moved is None:
            continue
        if moved.plural and fr.moved is not None:
            moved.plural = True
        on = fr.on
        on_kind = fr.on_pronoun
        if on is None and on_kind:
            on = last_by_kind.get(on_kind)
            if on is moved:
                on = None
        if seat is not None and seat.canonical and (seat.owner is None) and (moved.kind == 'washer') and (seat.kind == 'hole') and (last_by_kind.get('bolt') is not None):
            seat = SeatSpec(seat.kind, seat.seat, True, last_by_kind['bolt'], False, seat.note, seat.plural, seat.text)
        has_dest = seat is not None or on is not None
        existing = goal_for(moved)
        if has_dest:
            if existing is not None:
                if seat is not None and (existing.seat is None or existing.seat.kind == 'box' or existing.seat.generic or (seat.kind != 'box')):
                    if not (seat.generic and existing.seat and (not existing.seat.generic) and (existing.seat.kind != 'box')):
                        existing.seat = seat
                if on is not None:
                    existing.on = on
                existing.stand = existing.stand or fr.stand
                existing.exec_key = max(existing.exec_key, fr.clause.exec_key) if False else existing.exec_key
                g = existing
            else:
                g = SymGoal(moved, seat, on, on_kind, fr.stand, fr.clause.exec_key, fr.clause.idx)
                for pf, pm in list(pending):
                    if pm is moved:
                        g.stand = g.stand or pf.stand
                        g.exec_key = min(g.exec_key, pf.clause.exec_key) if False else g.exec_key
                        pending.remove((pf, pm))
                goals.append(g)
            last_goal = g
            if seat is not None:
                last_seat = seat
        elif existing is not None:
            existing.stand = existing.stand or fr.stand
        elif fr.same_as_prev or (fr.elliptical and last_goal is not None and (not fr.acquire_only)):
            if last_goal is not None:
                g = SymGoal(moved, last_goal.seat, None, '', last_goal.stand or fr.stand, fr.clause.exec_key, fr.clause.idx, inherited=True)
                if last_goal.on is not None and last_goal.part.kind == moved.kind:
                    g.on = None
                goals.append(g)
                last_goal = g
        elif plural_pending is not None and (not fr.acquire_only):
            g = SymGoal(moved, plural_pending, None, '', fr.stand, fr.clause.exec_key, fr.clause.idx, inherited=True)
            goals.append(g)
            last_goal = g
        else:
            pending.append((fr, moved))
        if fr.moved is not None:
            last_part = fr.moved
        elif fr.moved_is_pronoun and moved is not None:
            last_part = moved
        for m in fr.parts:
            if m.kind and (not m.negated):
                last_by_kind[m.kind] = m
        if fr.moved_is_pronoun and moved is not None and moved.kind:
            last_by_kind[moved.kind] = moved
    for pf, pm in pending:
        if goal_for(pm) is not None:
            continue
        if pf.verb in ('seat', 'seating', 'insert', 'inserting', 'slot', 'plug', 'mount') and pm.kind in ('bolt', 'nut'):
            sk = 'hole' if pm.kind == 'bolt' else 'pocket'
            goals.append(SymGoal(pm, SeatSpec(sk, canonical=True, text=pf.verb), None, '', False, pf.clause.exec_key, pf.clause.idx, inherited=True))
            continue
        later = [g for g in goals if g.clause > pf.clause.idx and frames[g.clause].clause.sent == pf.clause.sent and frames[g.clause].elliptical]
        earlier = [g for g in goals if g.clause < pf.clause.idx]
        if later and (not pf.acquire_only):
            src = later[0]
            goals.append(SymGoal(pm, src.seat, None, '', src.stand or pf.stand, pf.clause.exec_key, pf.clause.idx, inherited=True))
        elif earlier and (not pf.acquire_only) and (pf.verb in PLACE_VERBS):
            src = earlier[-1]
            goals.append(SymGoal(pm, src.seat, None, '', src.stand or pf.stand, pf.clause.exec_key, pf.clause.idx, inherited=True))
    if plural_pending is not None:
        for g in goals:
            if g.seat is None and g.on is None:
                g.seat = plural_pending
    return (goals, negated, mentions)

@dataclass
class Entity:
    mentions: list[Mention]
    kind: str | None
    part: str = ''
    instance: int = -1
    conf: float = 1.0
    why: str = ''

    @property
    def head(self) -> Mention:
        return max(self.mentions, key=lambda m: (m.qualified, bool(m.msize or m.mm), len(m.text)))

def _compatible(a: Mention, b: Mention) -> bool:
    if a.kind != b.kind and a.kind is not None and (b.kind is not None):
        return False
    sa, sb = (a.signature()[1:], b.signature()[1:])
    return sa == sb

def corefer(mentions: list[Mention]) -> list[Entity]:
    ents: list[Entity] = []
    for m in mentions:
        if m.pronoun:
            continue
        hit = None
        if m.qualified:
            for e in ents:
                if any((_compatible(m, x) for x in e.mentions if x.qualified)) and (not m.other):
                    hit = e
                    break
        else:
            same = [e for e in ents if e.kind == m.kind or (m.kind is None and e.kind is not None)]
            if m.plural:
                same = []
            if same and (not m.other):
                hit = same[-1]
        if hit is not None:
            hit.mentions.append(m)
            if hit.kind is None:
                hit.kind = m.kind
        else:
            ents.append(Entity([m], m.kind))
    return ents

class SceneView:

    def __init__(self, scene: SceneEstimate | None):
        self.scene = scene
        if scene is not None:
            self.parts = [p.part for p in scene.parts]
            self.xy = [(float(p.pos[0]), float(p.pos[1])) for p in scene.parts]
            self.state = [getattr(p, 'start', '') or '' for p in scene.parts]
            self.in_seat = [getattr(p, 'in_seat', '') or '' for p in scene.parts]
            self.conf = [float(getattr(p, 'conf', 1.0)) for p in scene.parts]
            fx, fy = (float(scene.fixture_xy[0]), float(scene.fixture_xy[1]))
            self.fixture = (fx, fy, float(scene.fixture_yaw))
        else:
            self.parts, self.xy, self.state, self.in_seat, self.conf = ([], [], [], [], [])
            self.fixture = (FIXTURE_NOMINAL[0], FIXTURE_NOMINAL[1], math.radians(FIXTURE_NOMINAL[2]))
        self.moved = None

    def seat_world(self, sid: str) -> tuple[float, float]:
        x, y, yaw = self.fixture
        lx, ly = (v * 0.001 for v in SEATS[sid]['xy'])
        c, s = (math.cos(yaw), math.sin(yaw))
        return (x + c * lx - s * ly, y + s * lx + c * ly)

    def ref_xy(self, ref: str) -> tuple[float, float]:
        if ref == 'tray':
            return self.seat_world('tray')
        if ref == 'fixture':
            return (self.fixture[0], self.fixture[1])
        return (0.0, 0.0)

def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _desig_match(m: Mention, pid: str) -> bool | None:
    p = PARTS[pid]
    if m.msize:
        if p['m'] != m.msize:
            return False
        if m.mlen and p.get('L') and (int(p['L']) != m.mlen):
            return False
        return True
    if m.mlen and (not m.mm):
        return bool(p.get('L')) and int(p['L']) == m.mlen
    if m.mm:
        v = m.mm
        vals = {'bolt': [p.get('d'), p.get('L')], 'nut': [p['m']], 'washer': [p['m']]}[p['kind']]
        if p['m'] == v or any((x == v for x in vals if x)):
            return True
        return None if not _desig_any(m, p['kind']) else False
    return None

def _desig_any(m: Mention, kind: str) -> bool:
    v = m.mm
    for pid, p in PARTS.items():
        if p['kind'] != kind:
            continue
        if p['m'] == v or (kind == 'bolt' and v in (p.get('d'), p.get('L'))):
            return True
    return False

def _mm_secondary(pid: str, v: float) -> bool:
    p = PARTS[pid]
    return v in (p.get('af'), p.get('od'), p.get('hole'), p.get('d'), p.get('L'))

def _rank(cands: list[int], key, how: str) -> list[int]:
    s = sorted(cands, key=key)
    if how == 'small':
        return s
    if how == 'large':
        return s[::-1]
    if how == 'middle':
        if len(s) >= 3:
            mid = len(s) // 2
            return [s[mid]] + [c for c in s if c != s[mid]]
        return s
    if how == 'rank2':
        return s[::-1][1:2] + [c for c in s[::-1] if c != s[::-1][1]] if len(s) >= 2 else s
    if how == 'rank1':
        return s[1:2] + [c for c in s if c != s[1]] if len(s) >= 2 else s
    return s

class Grounder:

    def __init__(self, view: SceneView, notes: list[str]):
        self.v = view
        self.notes = notes
        self.has_scene = view.scene is not None

    def pool(self, kind: str | None) -> list:
        if self.has_scene:
            return [i for i, p in enumerate(self.v.parts) if kind is None or kind_of(p) == kind]
        return [p for p in PARTS if kind is None or kind_of(p) == kind]

    def pid(self, c) -> str:
        return self.v.parts[c] if self.has_scene else c
    MOVED_MIN = 0.5
    MOVED_STATIC = 0.15
    MOVED_GAP = 0.2

    def _mv(self, c) -> float | None:
        mv = self.v.moved
        if mv is None or not self.has_scene or (not 0 <= c < len(mv)) or (mv[c] is None) or math.isnan(mv[c]):
            return None
        return float(mv[c])

    def _moving(self, c, on: bool) -> bool:
        v = self._mv(c) if on else None
        return v is not None and v >= self.MOVED_MIN

    def _moved_first(self, cands: list) -> list:
        known = sorted(((self._mv(c), c) for c in cands if self._mv(c) is not None), key=lambda t: -t[0])
        if len(known) >= 2 and known[0][0] >= self.MOVED_MIN and (known[0][0] - known[1][0] >= self.MOVED_GAP):
            top = known[0][1]
            return [top] + [c for c in cands if c != top]
        return cands

    def resolve(self, ent: Entity, taken: set, hint: list[str], goal: bool=False) -> None:
        m = ent.head
        kind = ent.kind
        cands = self.pool(kind)
        if kind is None and hint:
            kinds = {kind_of(h) for h in hint}
            if len(kinds) == 1:
                cands = self.pool(kinds.pop())
        conf, why = (1.0, [])
        if not cands and self.has_scene:
            kit = Grounder(SceneView(None), self.notes)
            kit.resolve(ent, set(), hint)
            if not all((x.owner_of_seat for x in ent.mentions)):
                ent.conf = min(ent.conf, 0.5)
                ent.why = (ent.why + '; ' if ent.why else '') + f"no {kind or 'part'} seen for '{m.text}'"
            ent.instance = -1
            return
        if not cands:
            ent.conf, ent.why = (0.2, f"no {kind or 'part'} seen for '{m.text}'")
            if hint:
                ent.part = hint[0]
            else:
                ent.part = next((p for p in PARTS if kind is None or kind_of(p) == kind))
            return
        moved_on = goal and self.has_scene and (self.v.moved is not None)
        if moved_on and len(cands) > 1:
            mvs = [self._mv(c) for c in cands]
            if any((v is not None and v >= self.MOVED_MIN and (c not in taken) for c, v in zip(cands, mvs))):
                keep = [c for c, v in zip(cands, mvs) if v is None or v > self.MOVED_STATIC]
                if keep and len(keep) < len(cands):
                    why.append(f"'{m.text}': goal views: {len(cands) - len(keep)} {kind or 'part'}(s) stay put")
                    cands = keep
        if m.msize or m.mm or m.mlen:
            dm = [c for c in cands if _desig_match(m, self.pid(c))]
            if not dm and m.mm:
                dm = [c for c in cands if _mm_secondary(self.pid(c), m.mm)]
            if dm:
                cands = dm
            else:
                conf, why = (0.5, [f"no part matches the size in '{m.text}'"])
        if m.other or any((x.other for x in ent.mentions)):
            free = [c for c in cands if c not in taken]
            if free:
                cands = free
        states = [x.state for x in ent.mentions if x.state and x.state_rel]
        if states and self.has_scene:
            st = states[0]
            sm = [c for c in cands if self.v.state[c] == st]
            if sm:
                cands = sm
            else:
                conf = min(conf, 0.7)
                why.append(f"no {st} {kind or 'part'} seen for '{m.text}'")
        elif states and (not self.has_scene):
            conf = min(conf, 0.6)
            why.append(f"'{m.text}' needs the start poses")
        nots = [x.state_not for x in ent.mentions if x.state_not]
        if nots and self.has_scene:
            sm = [c for c in cands if self.v.state[c] != nots[0]]
            if sm:
                cands = sm
        elif nots and (not self.has_scene):
            conf = min(conf, 0.6)
            why.append(f"'{m.text}' needs the start poses")
        free = [c for c in cands if c not in taken]
        if free:
            cands = free
        if self.has_scene and len(cands) > 1:
            sure = [c for c in cands if self.v.conf[c] >= 0.5 or self._moving(c, moved_on)]
            need = 3 if any((x.size == 'middle' for x in ent.mentions)) else 2
            if len(sure) >= need or (len(sure) == 1 and (not any((x.size or x.pos for x in ent.mentions)))):
                cands = sure
        size = next((x.size for x in ent.mentions if x.size), '')
        by_len = any((x.by_length for x in ent.mentions))
        pos = next((x.pos for x in ent.mentions if x.pos), ())
        if size:
            key = (lambda c: (length_of(self.pid(c)), size_of(self.pid(c)))) if by_len else lambda c: (size_of(self.pid(c)), length_of(self.pid(c)))
            if kind is None:
                key = lambda c: (PARTS[self.pid(c)]['vol'],)
            if not self.has_scene:
                allk = self.pool(kind)
                if len(allk) > 1:
                    conf = min(conf, 0.5)
                    why.append(f"'{m.text}' is relative: needs the scene")
                ranked = _rank(cands, key, size)
                if hint:
                    hits = [c for c in ranked if c in hint]
                    if hits:
                        ranked = hits + [c for c in ranked if c not in hits]
                        conf = max(conf, 0.75)
                cands = ranked
            else:
                allk = [c for c in self.pool(kind)]
                if len(allk) < 2 and size in ('small', 'large', 'rank1', 'rank2'):
                    conf = min(conf, 0.6)
                    why.append(f"'{m.text}': only one {kind or 'part'} seen")
                if size == 'middle' and len(cands) < 3:
                    conf = min(conf, 0.6)
                    why.append(f"'{m.text}': middle of {len(cands)}")
                cands = _rank(cands, key, size)
                if len(cands) >= 2 and key(cands[0]) == key(cands[1]):
                    conf = min(conf, 0.5)
                    why.append(f"'{m.text}': tie")
        elif pos:
            if not self.has_scene:
                conf = min(conf, 0.4)
                why.append(f"'{m.text}' is positional: needs the scene")
                if hint:
                    cands = [c for c in cands if c in hint] + [c for c in cands if c not in hint]
            else:
                allk = self.pool(kind)
                if pos[0] in ('near', 'far'):
                    ref = self.v.ref_xy(pos[1])
                    ranked = sorted(allk, key=lambda c: _dist(self.v.xy[c], ref))
                    if pos[0] == 'far':
                        ranked = ranked[::-1]
                    d = [_dist(self.v.xy[c], ref) for c in ranked]
                    if len(d) >= 2 and abs(d[0] - d[1]) < 0.01:
                        conf = min(conf, 0.6)
                        why.append(f"'{m.text}': two parts within 1 cm of the same distance")
                else:
                    ranked = sorted(allk, key=lambda c: -self.v.xy[c][1])
                    if pos[0] == 'right':
                        ranked = ranked[::-1]
                    conf = min(conf, 0.8)
                    why.append(f"'{m.text}': left/right read from the robot's view")
                ranked = [c for c in ranked if c in cands] or ranked
                cands = ranked
        elif len(cands) > 1:
            if hint:
                hits = [c for c in cands if self.pid(c) in hint]
                if hits:
                    hits.sort(key=lambda c: hint.index(self.pid(c)))
                    if moved_on:
                        hits = self._moved_first(hits)
                    if len(hits) > 1 and self.has_scene:
                        conf = min(conf, 0.6)
                    else:
                        conf = min(conf, 0.8 if self.has_scene else 0.7)
                    why.append(f"'{m.text}': {len(cands)} candidates, picked by fit")
                    cands = hits + [c for c in cands if c not in hits]
                else:
                    conf = min(conf, 0.4)
                    why.append(f"'{m.text}': {len(cands)} candidates, none fits the goal")
            else:
                conf = min(conf, 0.4 if self.has_scene else 0.3)
                why.append(f"'{m.text}': {len(cands)} candidates")
                if moved_on:
                    cands = self._moved_first(cands)
        if self.has_scene and len(cands) > 1 and (not pos):
            top = cands[0]
            pool = [x for x in cands if self.pid(x) == self.pid(top)] if size else cands
            sure = [x for x in pool if self.v.conf[x] >= 0.5 or self._moving(x, moved_on)]
            if self.v.conf[top] < 0.5 and (not self._moving(top, moved_on)) and sure:
                cands = sure + [x for x in cands if x not in sure]
        c = cands[0]
        if c in taken:
            conf = min(conf, 0.4)
            why.append(f"'{m.text}' resolved to a part already used")
        if self.has_scene and self.v.conf[c] < 0.7:
            conf = min(conf, max(0.3, self.v.conf[c]))
            why.append(f"'{m.text}': perception is unsure of {self.pid(c)} ({self.v.conf[c]:.2f})")
        ent.part = self.pid(c)
        ent.instance = c if self.has_scene else -1
        ent.conf = conf
        ent.why = '; '.join(why)

def _seat_from_note(note: str, kind: str, view: SceneView) -> tuple[str, float, str]:
    rows = HOLES if kind == 'hole' else POCKETS
    if note.startswith('size:'):
        sz = note.split(':')[1]
        if sz in ('small', 'rank1') and sz == 'small':
            return (rows[0], 1.0, '')
        if sz == 'large':
            return (rows[2], 1.0, '')
        if sz in ('middle', 'rank2', 'rank1'):
            if note.endswith(':mid-word'):
                return (rows[1], 0.8, "'middle' read as middle-sized")
            return (rows[1], 1.0, '')
    if note.startswith('pos:'):
        bits = note.split(':')
        if bits[1] == 'middle':
            mid = sorted(rows, key=lambda s: SEATS[s]['xy'][1])[1]
            return (mid, 0.7, "'middle' read as the middle of the row")
        if bits[1] in ('near', 'far'):
            ref = view.ref_xy(bits[2] if len(bits) > 2 and bits[2] in ('tray', 'robot') else 'robot')
            r = sorted(rows, key=lambda s: _dist(view.seat_world(s), ref))
            return (r[0] if bits[1] == 'near' else r[-1], 0.7, f'seat by position ({note})')
        if bits[1] in ('left', 'right'):
            r = sorted(rows, key=lambda s: -view.seat_world(s)[1])
            return (r[0] if bits[1] == 'left' else r[-1], 0.6, "seat left/right read from the robot's view")
    m = re.match('(\\d+(?:\\.\\d+)?) mm', note)
    if m:
        v = float(m.group(1))
        for s in rows:
            if SEATS[s]['size'] == v:
                return (s, 1.0, '')
        for s in rows:
            if int(s.split('_m')[1]) == v:
                return (s, 0.9, '')
        best = min(rows, key=lambda s: abs(SEATS[s]['size'] - v))
        return (best, 0.5, f'no {kind} of {v:g} mm; nearest is {best}')
    m = re.match('m(\\d{2})', note)
    if m:
        v = int(m.group(1))
        for s in rows:
            if int(s.split('_m')[1]) == v:
                return (s, 1.0, '')
        return ('', 0.5, f'no {kind} for M{v}')
    return ('', 1.0, '')

def parse(instruction: str, scene: SceneEstimate | None=None, fixture_seats: dict | None=None, moved: list | None=None) -> TaskSpec:
    notes: list[str] = []
    norm = normalise(instruction)
    if _LAST_TYPOS:
        notes.append('read typos as ' + ', '.join(_LAST_TYPOS))
    clauses = split_clauses(norm)
    frames = [analyse_clause(c) for c in clauses]
    sym, negated, mentions = build_goals(frames, notes)
    view = SceneView(scene)
    if moved is not None and scene is not None and (len(moved) == len(view.parts)):
        view.moved = list(moved)
    g = Grounder(view, notes)
    conf = 0.9 if _LAST_TYPOS else 1.0
    if not sym:
        return TaskSpec(parts=[], goals=[], ordered=False, decoys=[], confidence=0.0, notes=f'no goal found in {instruction!r}')
    ents = corefer([m for m in mentions])
    ent_of: dict[int, Entity] = {}
    for e in ents:
        for m in e.mentions:
            ent_of[id(m)] = e

    def E(m: Mention | None) -> Entity | None:
        return ent_of.get(id(m)) if m is not None else None
    for sg in sym:
        if sg.on is None and sg.on_kind:
            prior = [m for m in mentions if m.kind == sg.on_kind and m is not sg.part]
            if prior:
                sg.on = prior[-1]
        if sg.on is None and sg.part.kind == 'washer' and (sg.seat is None):
            notes.append('washer goal without a hole or a bolt')
        if sg.on is not None and sg.part.kind == 'bolt' and (sg.on.kind != 'washer'):
            sg.on = None
    expanded: list[SymGoal] = []
    plural_done: set = set()
    groups: list[tuple[Mention, list[SymGoal]]] = []
    for sg in sym:
        if sg.part.plural and sg.part.kind and g.has_scene:
            insts = [i for i, p in enumerate(view.parts) if kind_of(p) == sg.part.kind]
            if view.moved is not None and len(insts) > 1:
                mvs = [g._mv(i) for i in insts]
                if any((v is not None and v >= g.MOVED_MIN for v in mvs)):
                    keep = [i for i, v in zip(insts, mvs) if v is None or v > g.MOVED_STATIC]
                    if len(keep) >= 2:
                        insts = keep
            for k, inst in enumerate(insts):
                mm = Mention(sg.part.kind, sg.part.start, sg.part.end, sg.part.text + f'#{k}')
                e = Entity([mm], sg.part.kind, view.parts[inst], inst, 1.0, '')
                ents.append(e)
                ent_of[id(mm)] = e
                expanded.append(SymGoal(mm, sg.seat, sg.on, sg.on_kind, sg.stand, sg.exec_key + 0.01 * k, sg.clause))
            if insts:
                notes.append(f"'{sg.part.text}' expanded to {len(insts)} parts")
                plural_done.add(id(sg.part))
                groups.append((sg.part, expanded[-len(insts):]))
                continue
        expanded.append(sg)
    sym = expanded

    def hint_for(sg: SymGoal) -> list[str]:
        k = sg.part.kind
        if sg.seat is not None and sg.seat.kind in ('hole', 'pocket'):
            sid, _, _ = _seat_from_note(sg.seat.note, sg.seat.kind, view) if sg.seat.note else (sg.seat.seat, 1, '')
            if sid:
                if k in ('bolt', 'nut', None) and SEATS[sid].get('part') and (k is None or kind_of(SEATS[sid]['part']) == k):
                    return [SEATS[sid]['part']]
                if k == 'washer':
                    return [p for p in PARTS if kind_of(p) == 'washer' and washer_covers(p, sid)]
            if sg.seat.kind == 'hole' and k == 'bolt':
                return [p for p in PARTS if kind_of(p) == 'bolt']
            if sg.seat.kind == 'pocket' and k == 'nut':
                return [SEATS[s]['part'] for s in POCKETS]
        return []
    goal_of_ent: dict[int, SymGoal] = {}
    for sg in sym:
        e = E(sg.part)
        if e is not None:
            goal_of_ent.setdefault(id(e), sg)

    def order_key(e: Entity):
        h = e.head
        return 0 if h.msize or h.mm or h.mlen else 1 if h.size or h.state_rel else 2 if h.pos else 4 if any((x.other for x in e.mentions)) else 3
    taken: set = set()
    for e in sorted([e for e in ents if not e.part and (not all((id(m) in plural_done for m in e.mentions)))], key=order_key):
        sg = goal_of_ent.get(id(e))
        hint = hint_for(sg) if sg else []
        if e.kind == 'washer' and sg is not None and (sg.on is not None) and E(sg.on) and E(sg.on).part:
            b = E(sg.on).part
            hint = [h for h in hint or [p for p in PARTS if kind_of(p) == 'washer'] if washer_fits_bolt(h, b)] or hint
        if e.kind == 'bolt' and sg is None:
            if g.has_scene:
                st = [view.parts[i] for i in g.pool('bolt') if view.state[i] == 'standing']
                hint = st or hint
        g.resolve(e, taken, hint, goal=sg is not None)
        taken.add(e.instance if g.has_scene else e.part)
    for pm, gl in groups:
        firsts = [e.instance for e in ents if e.part and e.instance >= 0 and any(((m.start < pm.start or m.priority) and (not m.plural) for m in e.mentions))]
        if firsts:
            base = min((x.exec_key for x in gl))
            for x in gl:
                inst = E(x.part).instance
                x.exec_key = base + (0.0 if inst in firsts else 0.05) + 0.001 * gl.index(x)
    for sg in sym:
        if sg.part.kind == 'bolt' and sg.on is not None:
            w, b = (E(sg.on), E(sg.part))
            if w and b and (not g.has_scene) and (not washer_fits_bolt(w.part, b.part)):
                fit = [p for p in PARTS if kind_of(p) == 'washer' and washer_fits_bolt(p, b.part)]
                if fit and (not (w.head.msize or w.head.mm)):
                    w.part = fit[-1]
    used: list[Entity] = []
    out_goals: list[tuple[float, GoalSpec, SymGoal]] = []

    def pid_of(e: Entity) -> str:
        if e not in used:
            used.append(e)
        return e.part
    washer_seat: dict[int, str] = {}
    pending_bolts = []
    for sg in sym:
        e = E(sg.part)
        if e is None:
            continue
        part = e.part
        if e.conf < 1:
            conf = min(conf, e.conf)
        if e.why:
            notes.append(e.why)
        k = kind_of(part)
        seat_id, on_id, pose = ('', '', '')
        if sg.on is not None and E(sg.on) is not None:
            on_e = E(sg.on)
            if on_e.conf < 1:
                conf = min(conf, on_e.conf)
                if on_e.why:
                    notes.append(on_e.why)
            if k == 'washer' and kind_of(on_e.part) == 'bolt':
                on_id = on_e.part
                if not washer_fits_bolt(part, on_id):
                    conf = min(conf, 0.6)
                    notes.append(f'{part} does not fit around {on_id}')
            elif k == 'bolt' and kind_of(on_e.part) == 'washer':
                on_id = on_e.part
        sp = sg.seat
        if sp is not None and (not (k == 'washer' and on_id)):
            if sp.kind == 'tray':
                seat_id = 'tray'
            elif sp.kind == 'box':
                seat_id = 'tray'
                conf = min(conf, 0.8)
                notes.append(f"'{sp.text}' read as the tray")
            elif sp.kind in ('hole', 'pocket'):
                sid, c, why = _seat_from_note(sp.note, sp.kind, view) if sp.note else ('', 1.0, '')
                if why:
                    notes.append(why)
                conf = min(conf, c)
                if not sid and (sp.canonical or sp.generic or sp.owner is not None):
                    owner = E(sp.owner).part if sp.owner is not None and E(sp.owner) else part
                    if kind_of(owner) == 'washer' and sp.kind == 'hole':
                        sid = ''
                    else:
                        sid = canonical_seat(owner)
                        if sid and SEATS[sid]['kind'] != sp.kind:
                            notes.append(f"{owner} has a {SEATS[sid]['kind']}, the text says {sp.kind}")
                            conf = min(conf, 0.5)
                        if not sid:
                            rows = POCKETS if sp.kind == 'pocket' else HOLES
                            sid = min(rows, key=lambda r: abs(int(r.split('_m')[1]) - PARTS[owner]['m']))
                            conf = min(conf, 0.3)
                            notes.append(f'{owner} has no own {sp.kind}; nearest is {sid}')
                    if sp.generic and sid and (not sp.canonical):
                        conf = min(conf, 0.9)
                if not sid and k == 'washer' and (sp.kind == 'hole'):
                    pending_bolts.append(sg)
                seat_id = sid
        if k == 'bolt' and on_id and (not seat_id):
            pending_bolts.append(sg)
        if seat_id == 'tray' and k == 'bolt' and sg.stand:
            pose = 'standing'
        if not seat_id and (not on_id) and (sg not in pending_bolts):
            conf = min(conf, 0.3)
            notes.append(f'no seat found for {part}')
        if seat_id and seat_id != 'tray':
            if not fits_seat(part, seat_id):
                conf = min(conf, 0.6)
                notes.append(f"{part} is not counted in {seat_id} (made for {SEATS[seat_id].get('part', '?')})")
        out_goals.append((sg.exec_key, GoalSpec(part=pid_of(e), seat=seat_id, on=on_id, pose=pose), sg))
    by_part = {gs.part: gs for _, gs, _ in out_goals}
    for _, gs, sg in out_goals:
        if kind_of(gs.part) == 'bolt' and gs.on and (not gs.seat):
            w = by_part.get(gs.on)
            gs.seat = w.seat if w is not None and w.seat else canonical_seat(gs.part)
        if kind_of(gs.part) == 'washer' and (not gs.seat) and (not gs.on):
            bolts = [b for b in by_part.values() if b.on == gs.part]
            if bolts:
                gs.seat = bolts[0].seat or canonical_seat(bolts[0].part)
            else:
                cov = [h for h in HOLES if washer_covers(gs.part, h)]
                gs.seat = cov[0] if cov else HOLES[-1]
                conf = min(conf, 0.4)
                notes.append(f'hole for {gs.part} not named; guessed {gs.seat}')
    for _, gs, sg in out_goals:
        if kind_of(gs.part) == 'bolt' and (not gs.on) and (gs.seat in HOLES):
            ws = [w for w in by_part.values() if kind_of(w.part) == 'washer' and w.seat == gs.seat and (not w.on)]
            if ws:
                gs.on = ws[0].part
                if not washer_fits_bolt(ws[0].part, gs.part):
                    conf = min(conf, 0.6)
                    notes.append(f'{gs.part} goes into {gs.seat} under {ws[0].part}, which does not fit it')
    for _, gs, sg in out_goals:
        if kind_of(gs.part) == 'washer' and gs.seat and (gs.seat != 'tray'):
            bolts = [b for b in by_part.values() if b.on == gs.part]
            for b in bolts:
                if b.seat != gs.seat:
                    notes.append(f'bolt {b.part} goes through {gs.part} over {gs.seat} but its seat is {b.seat}')
                    b.seat = gs.seat
                    conf = min(conf, 0.7)
    for key, gs, sg in list(out_goals):
        if kind_of(gs.part) == 'bolt' and gs.on and (gs.on not in by_part) and (gs.seat in HOLES):
            wg = GoalSpec(part=gs.on, seat=gs.seat)
            out_goals.append((key - 0.5, wg, sg))
            by_part[gs.on] = wg
            notes.append(f'{gs.on} laid over {gs.seat} for the bolt to go through (implied)')
    prio = {e.part for e in ents if e.part and any((m.priority for m in e.mentions))}
    out_goals = [(k - 1000.0 if gs.part in prio else k, gs, sg) for k, gs, sg in out_goals]
    seen: dict[str, GoalSpec] = {}
    final: list[tuple[float, GoalSpec, SymGoal]] = []
    for item in out_goals:
        p = item[1].part
        if p in seen:
            conf = min(conf, 0.5)
            notes.append(f'two goals for {p}; kept the first')
            continue
        seen[p] = item[1]
        final.append(item)
    final.sort(key=lambda x: x[0])
    goals = [gs for _, gs, _ in final]
    goals = _dep_sort(goals)
    decoy_parts: list[tuple[str, int]] = []
    goal_parts = {gs.part for gs in goals} | {gs.on for gs in goals if gs.on}
    for m in negated:
        e = E(m)
        if m.plural and m.kind and g.has_scene:
            for i, p in enumerate(view.parts):
                if kind_of(p) == m.kind and p not in goal_parts and all((p != d for d, _ in decoy_parts)):
                    decoy_parts.append((p, i))
            continue
        if e is None:
            continue
        if not e.part:
            g.resolve(e, taken, [])
        if e.part and e.part not in goal_parts:
            decoy_parts.append((e.part, e.instance))
    if g.has_scene:
        for sg in sym:
            e = E(sg.part)
            if e is None or not e.head.qualified:
                continue
            for i, p in enumerate(view.parts):
                if kind_of(p) == kind_of(e.part) and p not in goal_parts and all((p != d for d, _ in decoy_parts)):
                    decoy_parts.append((p, i))
        for _, gs, sg in final:
            if gs.on and sg.on is not None and (E(sg.on) is not None) and E(sg.on).head.qualified:
                k = kind_of(gs.on)
                for i, p in enumerate(view.parts):
                    if kind_of(p) == k and p not in goal_parts and all((p != d for d, _ in decoy_parts)):
                        decoy_parts.append((p, i))
    refs: list[PartRef] = []
    seen_ids: set = set()

    def add_ref(pid: str, inst: int) -> None:
        if pid in seen_ids:
            return
        seen_ids.add(pid)
        refs.append(PartRef(id=pid, part=pid, instance=inst))
    inst_of = {e.part: e.instance for e in ents if e.part}
    for gs in goals:
        add_ref(gs.part, inst_of.get(gs.part, -1))
        if gs.on:
            add_ref(gs.on, inst_of.get(gs.on, -1))
    for p, i in decoy_parts:
        add_ref(p, i)
    if g.has_scene:
        for r in refs:
            if r.instance < 0:
                hits = [i for i, p in enumerate(view.parts) if p == r.part]
                if hits:
                    r.instance = hits[0]
                else:
                    conf = min(conf, 0.5)
                    notes.append(f'{r.part} is not in the scene')
    ordered = bool(_SEQ_WORDS.search(norm)) and len(goals) > 1
    seen_notes = []
    for n in notes:
        if n and n not in seen_notes:
            seen_notes.append(n)
    return TaskSpec(parts=refs, goals=goals, ordered=ordered, decoys=[p for p, _ in decoy_parts], confidence=round(conf, 3), notes='; '.join(seen_notes))

def _dep_sort(goals: list[GoalSpec]) -> list[GoalSpec]:
    out: list[GoalSpec] = []
    rest = list(goals)
    while rest:
        for i, gs in enumerate(rest):
            needs = [o for o in rest if o is not gs and gs.on and (o.part == gs.on) and (kind_of(gs.part) == 'bolt')]
            if not needs:
                out.append(rest.pop(i))
                break
        else:
            out.extend(rest)
            break
    return out
