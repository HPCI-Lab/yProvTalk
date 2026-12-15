"""
yprovtalk/agent/loader.py
=========================
Parses any W3C PROV-JSON document into a graph of nodes and edges.

Works for every producer in the yProv ecosystem (yProv4WFs, yProv4ML,
yprov4dask, yProv4K8s, yProv4SQA, ...) because it only relies on the
PROV-JSON serialisation, not on any producer-specific naming.

Edges keep the PROV direction: the subject points to the past.
    wasGeneratedBy : entity   -> activity
    used           : activity -> entity
    wasDerivedFrom : entity   -> entity (source)
So following outgoing edges walks upstream (lineage) and following
incoming edges walks downstream (impact).
"""

import difflib
import json
import os
import re
from collections import Counter, defaultdict

NODE_KINDS = ('entity', 'activity', 'agent')

# relation -> (subject role, object role, extra roles kept as edge attributes)
RELATIONS = {
    'used':              ('prov:activity',        'prov:entity',        ['prov:time']),
    'wasGeneratedBy':    ('prov:entity',          'prov:activity',      ['prov:time']),
    'wasInvalidatedBy':  ('prov:entity',          'prov:activity',      ['prov:time']),
    'wasStartedBy':      ('prov:activity',        'prov:trigger',       ['prov:starter', 'prov:time']),
    'wasEndedBy':        ('prov:activity',        'prov:trigger',       ['prov:ender', 'prov:time']),
    'wasInformedBy':     ('prov:informed',        'prov:informant',     []),
    'wasDerivedFrom':    ('prov:generatedEntity', 'prov:usedEntity',    ['prov:activity', 'prov:generation', 'prov:usage']),
    'wasAttributedTo':   ('prov:entity',          'prov:agent',         []),
    'wasAssociatedWith': ('prov:activity',        'prov:agent',         ['prov:plan']),
    'actedOnBehalfOf':   ('prov:delegate',        'prov:responsible',   ['prov:activity']),
    'wasInfluencedBy':   ('prov:influencee',      'prov:influencer',    []),
    'specializationOf':  ('prov:specificEntity',  'prov:generalEntity', []),
    'alternateOf':       ('prov:alternate1',      'prov:alternate2',    []),
    'hadMember':         ('prov:collection',      'prov:entity',        []),
    'mentionOf':         ('prov:specificEntity',  'prov:generalEntity', ['prov:bundle']),
}

# Kind implied by a relation role, used for ids referenced but never declared
_ROLE_KIND = {
    'prov:entity': 'entity', 'prov:generatedEntity': 'entity', 'prov:usedEntity': 'entity',
    'prov:specificEntity': 'entity', 'prov:generalEntity': 'entity',
    'prov:alternate1': 'entity', 'prov:alternate2': 'entity',
    'prov:collection': 'entity', 'prov:trigger': 'entity',
    'prov:activity': 'activity', 'prov:informed': 'activity', 'prov:informant': 'activity',
    'prov:agent': 'agent', 'prov:delegate': 'agent', 'prov:responsible': 'agent',
}


_MISSING = {'None', 'none', 'null', 'NULL', 'NaN', 'nan', ''}


def plain(value):
    """
    Turn serialised values into plain Python values the tools can summarise:
      {"$": v, "type": t}               PROV-JSON typed literal  -> v
      "48^^xsd:double"                  RDF typed literal        -> 48.0
      '["a", "b"]', '{"k": 1}'          JSON text                -> list / dict
      "rec(level='1', value=0.5)"       Python record text       -> 0.5 / {...}
      "[0.1, 0.2, ..., 0.8, 0.9]"       NumPy-shortened list     -> first/last items
      "None", "null"                    missing                  -> None
    """
    if isinstance(value, dict) and '$' in value:
        value = value['$']
    if isinstance(value, list):
        return [plain(v) for v in value]
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text in _MISSING:
        return None                     # e.g. str(None) written by a producer
    if len(text) > 1 and text[0] in '[{' and text[-1] == {'[': ']', '{': '}'}[text[0]]:
        try:
            return plain(json.loads(text))
        except RecursionError:
            return value                # absurdly deep nesting: keep the text as is
        except ValueError:
            shortened = _numpy_shortened(text)
            if shortened is not None:
                return shortened
    m = _RDF_LITERAL.fullmatch(text)
    if m:
        return _cast(m.group(1), m.group(2))
    record = _repr_record(text)
    if record is not None:
        return record
    return value


_RDF_LITERAL = re.compile(r'(.*)\^\^(?:xsd:)?(\w+)')
_RECORD = re.compile(r'[A-Za-z_]\w*\((.*)\)', re.S)
_RECORD_FIELD = re.compile(r"(\w+)=(<[^>]*>|'[^']*'|\"[^\"]*\"|[^,]+)")


def _cast(text: str, xsd_type: str):
    t = xsd_type.lower()
    try:
        if t in ('double', 'float', 'decimal'):
            return float(text)
        if t in ('int', 'integer', 'long', 'short', 'byte', 'nonnegativeinteger'):
            return int(text)
    except ValueError:
        return text
    if t == 'boolean':
        return text.lower() == 'true'
    return text


def _scalar(text: str):
    """A field value from Python record text: number, quoted string or enum."""
    text = text.strip()
    if text[:1] in '\'"' and text[-1:] == text[:1]:
        return text[1:-1]
    enum = re.fullmatch(r"<([\w.]+): .*>", text)          # <Context.TRAINING: 'training'>
    if enum:
        return enum.group(1)
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {'True': True, 'False': False, 'None': None}.get(text, text)


def _repr_record(text: str):
    """"name(k=v, ...)" -> {k: v}; a record with only value (+ level) -> the value."""
    m = _RECORD.fullmatch(text)
    if not m:
        return None
    fields = dict((k, _scalar(v)) for k, v in _RECORD_FIELD.findall(m.group(1)))
    if not fields or 'value' not in fields:
        return None
    if set(fields) <= {'value', 'level'}:
        return fields['value']
    return fields


def _numpy_shortened(text: str):
    """"[0.1, 0.2, ..., 0.8, 0.9]" (NumPy print style) -> its visible items."""
    if ', ...,' not in text:
        return None
    head, _, tail = text[1:-1].partition(', ...,')
    try:
        first = [float(x) for x in head.split(',') if x.strip()]
        last = [float(x) for x in tail.split(',') if x.strip()]
    except ValueError:
        return None
    if not first or not last:
        return None
    return {'shortened_by_producer': True, 'first_value': first[0], 'last_value': last[-1],
            'first_items': first, 'last_items': last}


def _records(value):
    """A PROV-JSON record may be a dict or a list of dicts (repeated ids).
    Anything else (malformed) counts as a record without attributes."""
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)] or [{}]
    return [value] if isinstance(value, dict) else [{}]


def _section(raw: dict, name: str) -> dict:
    """A top-level PROV-JSON section; malformed (non-object) sections are ignored."""
    value = raw.get(name)
    return value if isinstance(value, dict) else {}


def _ids(value) -> list[str]:
    """Node ids referenced by a relation role (a single id or a list)."""
    value = plain(value)
    values = value if isinstance(value, list) else [value]
    return [str(v) for v in values if v not in (None, '')]


# attribute local names that act as a human-readable label
_NAME_KEYS = ('label', 'name', 'nice_name', 'resource_name', 'title')


class ProvDocument:
    """In-memory graph view of one PROV-JSON document."""

    def __init__(self, raw: dict, path: str = ''):
        self.path     = path
        self.name     = os.path.basename(path) if path else ''
        self.prefixes: dict = {}
        self.nodes:    dict = {}                 # id -> {id, kind, bundle, attrs}
        self.edges:    list = []                 # {id, relation, source, target, bundle, attrs}
        self.bundles:  list = []
        self._label_counts = None                # label -> number of nodes, built lazily
        self._vocab = None                       # words used anywhere, built lazily
        self.out_edges = defaultdict(list)       # node id -> [edge index]
        self.in_edges  = defaultdict(list)
        self._parse(raw, bundle=None)
        for idx, e in enumerate(self.edges):
            self.out_edges[e['source']].append(idx)
            self.in_edges[e['target']].append(idx)

    # ── parsing ──────────────────────────────────────────────────────────
    def _add_node(self, nid, kind, attrs, bundle):
        node = self.nodes.get(nid)
        if node is None:
            self.nodes[nid] = {'id': nid, 'kind': kind, 'bundle': bundle, 'attrs': dict(attrs)}
            return
        if node['kind'] == 'unknown':
            node['kind'] = kind
        node['attrs'].update(attrs)

    def _parse(self, raw: dict, bundle):
        self.prefixes.update(_section(raw, 'prefix'))

        for kind in NODE_KINDS:
            for nid, value in _section(raw, kind).items():
                attrs = {}
                for rec in _records(value):
                    attrs.update({k: v for k, v in ((k, plain(v)) for k, v in rec.items())
                                  if v is not None})
                self._add_node(nid, kind, attrs, bundle)

        for rel, (subj_role, obj_role, _) in RELATIONS.items():
            for rid, value in _section(raw, rel).items():
                for rec in _records(value):
                    # A role may hold a list (e.g. hadMember with several members)
                    srcs = _ids(rec.get(subj_role))
                    dsts = _ids(rec.get(obj_role))
                    attrs = {k: v for k, v in ((k, plain(v)) for k, v in rec.items()
                                                if k not in (subj_role, obj_role))
                             if v is not None}
                    for src in srcs:
                        for dst in dsts:
                            for nid, role in ((src, subj_role), (dst, obj_role)):
                                if nid not in self.nodes:
                                    self._add_node(nid, _ROLE_KIND.get(role, 'unknown'), {}, bundle)
                            self.edges.append({
                                'id':       rid,
                                'relation': rel,
                                'source':   src,
                                'target':   dst,
                                'bundle':   bundle,
                                'attrs':    attrs,
                            })

        for bid, sub in _section(raw, 'bundle').items():
            self.bundles.append(bid)
            if isinstance(sub, dict):
                self._parse(sub, bundle=bid)

    # ── helpers used by the tools ────────────────────────────────────────
    def label(self, nid: str) -> str:
        """prov:label, else a producer name attribute (e.g. prov4k8s:resource_name), else the id."""
        attrs = (self.nodes.get(nid) or {}).get('attrs') or {}
        lab = attrs.get('prov:label')
        if lab in (None, '', []):
            lab = next((v for k, v in attrs.items()
                        if k.split(':')[-1] in _NAME_KEYS and isinstance(v, (str, int))
                        and v != ''), None)
        if isinstance(lab, list):
            lab = lab[0] if lab else None
        return str(lab) if lab not in (None, '') else nid

    def resolve(self, ref: str) -> tuple[str | None, list[str]]:
        """
        Find a node from what the user or model typed.
        Tries exact id, id without prefix, exact label, substring, then all
        words of the reference (so "validation loss" finds
        "val_loss_Context.VALIDATION"). Returns (node_id, []) on a unique
        match, else (None, candidates).
        """
        ref = str(ref or '').strip().strip('"\'')
        if not ref:
            return None, []
        if ref in self.nodes:
            return ref, []
        # "label (id)" as shown by the tools
        m = re.fullmatch(r'.*\((.+)\)\s*', ref)
        if m and m.group(1).strip() in self.nodes:
            return m.group(1).strip(), []
        typo = self._close_match(ref)
        if typo:
            return typo, []
        low = ref.lower()
        words = query_words(ref)
        for test in (
            lambda n: n.split(':', 1)[-1].lower() == low.split(':', 1)[-1],
            lambda n: self.label(n).lower() == low,
            # partial matches only for references long enough to be meaningful
            lambda n: len(low) >= 4 and (low in n.lower() or low in self.label(n).lower()),
            lambda n: words and all(_word_in(w, f'{n} {self.label(n)}'.lower()) for w in words),
        ):
            hits = [n for n in self.nodes if test(n)]
            if len(hits) > 1 and words:
                # prefer nodes where every word is a whole token of the id / label
                exact = [n for n in hits if all(
                    w in re.split(r'[^0-9a-z]+', f'{n} {self.label(n)}'.lower()) for w in words)]
                if len(exact) == 1:
                    return exact[0], []
                # e.g. the metric "Indices2" rather than its artifact file path
                named = [n for n in exact if self.label(n).lower() in words]
                if len(named) == 1:
                    return named[0], []
            if len(hits) == 1:
                return hits[0], []
            if hits:
                return None, hits[:10]
        return None, []

    def _close_match(self, ref: str) -> str | None:
        """The one node whose long id or label differs from ref by a small typo."""
        if len(ref) < 12:
            return None
        # only labels that identify one node: a shared label must give candidates
        names = {**{n: n for n in self.nodes},
                 **{self.label(n): n for n in self.nodes if self.label_count(self.label(n)) == 1}}
        close = difflib.get_close_matches(ref, list(names), n=3, cutoff=0.9)
        scored = sorted(((difflib.SequenceMatcher(None, ref, c).ratio(), names[c]) for c in close),
                        reverse=True)
        best = [nid for _, nid in scored]
        if not best:
            return None
        # accept the best match only when it is clearly closer than the next node
        others = [r for r, nid in scored if nid != best[0]]
        return best[0] if not others or scored[0][0] - others[0] >= 0.02 else None

    def label_count(self, label: str) -> int:
        """How many nodes carry this label (cached: computed once per document)."""
        if self._label_counts is None:
            self._label_counts = Counter(self.label(n) for n in self.nodes)
        return self._label_counts.get(label, 0)

    def vocabulary(self) -> set:
        """Every word used in ids, labels, attribute names and short values (cached)."""
        if self._vocab is None:
            text = []
            for nid, n in self.nodes.items():
                text.append(nid)
                for k, v in n['attrs'].items():
                    text.append(k)
                    if isinstance(v, (str, int, float)) and len(str(v)) <= 80:
                        text.append(str(v))
            joined = ' '.join(text)
            joined = re.sub(r'([a-z])([A-Z])', r'\1 \2', joined)        # camelCase -> camel Case
            self._vocab = {w for w in re.split(r'[^0-9a-z]+', joined.lower()) if w}
        return self._vocab

    def mentions(self, word: str) -> bool:
        """Is the word (or an abbreviation of it, e.g. "acc" for "accuracy") in the document?"""
        word = word.lower()
        vocab = self.vocabulary()
        if word in vocab:
            return True
        if any(w.startswith(word) for w in vocab if len(word) >= 4):
            return True                                         # "valid" -> "validation"
        return len(word) >= 5 and any(3 <= len(w) <= len(word) - 2 and word.startswith(w)
                                      for w in vocab)           # "accuracy" -> "acc"

    def suggest(self, ref: str, limit: int = 8) -> list[str]:
        """Nodes sharing at least one word with ref, best matches first."""
        # "prov:node1" -> "node1": the prefix says nothing about which node
        words = [w for w in query_words(str(ref).split(':', 1)[-1]) if w not in _GENERIC]
        if not words:
            return []
        scored = []
        for n in self.nodes:
            text = f'{n} {self.label(n)}'.lower()
            score = sum(_word_in(w, text) for w in words)
            if score:
                scored.append((-score, n))
        return [n for _, n in sorted(scored)[:limit]]


_STOP = {'the', 'a', 'an', 'of', 'in', 'on', 'for', 'to', 'and', 'or', 'is', 'was',
         'what', 'which', 'node', 'entity', 'activity', 'agent', 'called', 'named',
         # modifiers describe what to read from a node, not which node it is
         'minimum', 'min', 'maximum', 'max', 'last', 'first', 'final', 'average', 'mean',
         'total', 'value', 'values', 'number', 'latest', 'best', 'worst', 'used',
         'during', 'phase', 'stage', 'recorded', 'logged', 'measured', 'run'}


# words too common in ids / paths to make two nodes "similar"
_GENERIC = {'prov', 'node', 'id', 'entity', 'activity', 'agent', 'ex', 'default',
            'item', 'thing', 'object', 'data', 'file', 'json'}


def query_words(text: str) -> list[str]:
    """Meaningful lower-case words of a search text."""
    return [w for w in re.split(r'[^0-9a-zA-Z\u00C0-\uFFFF]+', str(text).lower())
            if len(w) >= 2 and w not in _STOP]


def _word_in(word: str, text: str) -> bool:
    """Word match that also accepts common abbreviations (validation ~ val)."""
    if len(word) <= 3:
        # short words ("e1", "lr") must be a whole token, not part of a UUID
        return word in re.split(r'[^0-9a-z\u00C0-\uFFFF]+', text)
    if word in text:
        return True
    # abbreviation: "validation" ~ "val", "training" ~ "train"; never for names with digits
    if len(word) < 5 or any(c.isdigit() for c in word):
        return False
    tokens = [t for t in re.split(r'[^0-9a-z]+', text) if t]
    if any(word.startswith(t) and 3 <= len(t) <= len(word) - 2 for t in tokens):
        return True
    # same stem: "parameters" ~ "params" (first 5 letters, both words long enough)
    return any(len(t) >= 5 and t[:5] == word[:5] for t in tokens)


DOC: ProvDocument | None = None   # the document loaded in this session


PROV_SECTIONS = {'prefix', 'bundle', *NODE_KINDS, *RELATIONS}


def load_provenance(path: str) -> ProvDocument:
    """Load a PROV-JSON file and make it the current document."""
    global DOC
    if os.path.isdir(path):
        raise ValueError(f'{path} is a directory, not a PROV-JSON file.')
    with open(path, encoding='utf-8-sig') as f:     # -sig: tolerate a BOM
        try:
            raw = json.load(f)
        except UnicodeDecodeError:
            raise ValueError(f'{os.path.basename(path)} is not UTF-8 text; PROV-JSON must be '
                             f'UTF-8.') from None
        except RecursionError:
            raise ValueError(f'{os.path.basename(path)} is nested too deeply to be a '
                             f'PROV-JSON document.') from None
        except json.JSONDecodeError as exc:
            raise ValueError(
                f'{os.path.basename(path)} is not valid JSON ({exc}). '
                f'yProvTalk reads PROV-JSON; convert PROV-N / PROV-XML first.'
            ) from None
    if not isinstance(raw, dict) or not PROV_SECTIONS & raw.keys():
        raise ValueError(
            f'{os.path.basename(path)} is not a PROV-JSON document '
            f'(no entity, activity, agent or relation sections found).'
        )
    try:
        doc = ProvDocument(raw, path=os.path.abspath(path))
    except RecursionError:
        raise ValueError(f'{os.path.basename(path)} contains values nested too deeply '
                         f'to read.') from None
    if not doc.nodes:
        raise ValueError(f'{os.path.basename(path)} contains no PROV nodes.')
    DOC = doc
    print(f'[loader] {len(DOC.nodes)} nodes  {len(DOC.edges)} relations  '
          f'{len(DOC.bundles)} bundles  file={DOC.name}')
    return DOC
