#!/usr/bin/env python3
"""
md_graph_chunker.py — hierarchical (parent → child → grandchild …) Markdown chunking
driven by the heading tree and solved with graph algorithms.

MACRO VIEW
----------
1. PARSE    Markdown → rooted tree. Node = one heading section (# … ######),
            weight = size of its own text (heading line + body, before its first sub-heading).
            Code fences are respected (a "# comment" inside ``` is not a heading).

2. ATOMIZE  Any section whose own text is larger than the parent budget is split on
            structure (paragraphs → lines → sentences → words → hard cut) and the extra
            pieces become *synthetic children* of that section ("children of the children").

3. PARENTS  Tree partitioning: cut the tree into the MINIMUM number of connected
            sub-trees, each ≤ parent budget  (Kundu & Misra 1977, bottom-up greedy:
            when a node's subtree is too heavy, cut its heaviest child sub-trees first —
            provably optimal for the number of components).
            Then consecutive cut siblings that fit together are packed into one parent
            (greedy contiguous bin packing, optimal for contiguous segments).
            --mode contiguous keeps the longest prefix of children instead, so every parent
            is one slice of the document; --mode auto (default) runs both, keeps the fewer.
            Optional --target-parents: binary search on the budget to get the smallest,
            most balanced parents that still give ≤ N parents.

4. CHILDREN Inside each parent: shortest path in a DAG.
            Vertices = cut positions between atomic units (paragraphs …);
            edge i→j exists iff units[i:j] fit in the child budget;
            edge cost = underfill² penalty + penalty if j cuts *inside* a section.
            Solved per number of edges k (layered DP) so you control the fan-out:
            k ∈ [kmin, kmax], optional target k. Recurses for grandchildren, etc.

5. CONTEXT  (default on) a parent never mixes sections that have different parent headings
            (--no-respect-sections to allow it), and every chunk that does not start at the top
            repeats its ancestor headings first, e.g. "# Bank cards\n\n## Limits\n\n…"
            (--no-heading-context to turn off). Those heading lines count in the budget and are
            stored apart in "context_prefix", so the lossless checks still hold on the body.

   TOPIC    (opt-in, --topic tfidf | st:<model>) every possible cut gets a cost = how similar the
            text just before and just after it is. The DP (and the splitting of oversized
            sections) then prefers cuts where the subject changes.

6. OVERLAP  0 by default: every cut is on a structural boundary, so children concatenate
            back to their parent exactly. Optional sentence-snapped overlap (budget reserved).

7. VERIFY   Every chunk ≤ its budget, parents losslessly rebuild the document, children
            losslessly rebuild their parent; stats include the theoretical lower bound
            ceil(total / budget) on the number of parents.

Usage
-----
  python md_graph_chunker.py doc.md --levels 4000,1000 --fanout 2-8
  python md_graph_chunker.py doc.md --levels 4000,1000,300 --fanout "2-6;2-4" --unit tokens
  python md_graph_chunker.py doc.md --levels 4000,1000 --target-parents 5 --target-children 4 --tree
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

Measure = Callable[[str], int]


# ════════════════════════════════════════════════════════════════════════════
# 0. Measuring (characters or tokens)
# ════════════════════════════════════════════════════════════════════════════
def make_measure(unit: str) -> Measure:
    if unit == "chars":
        return len
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return lambda s: len(enc.encode(s, disallowed_special=()))
    except ImportError:
        print("[warn] tiktoken not installed → tokens ≈ chars/4", file=sys.stderr)
        return lambda s: math.ceil(len(s) / 4)


# ════════════════════════════════════════════════════════════════════════════
# 1. Parsing Markdown into a heading tree
# ════════════════════════════════════════════════════════════════════════════
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


@dataclass(eq=False)
class Section:
    level: int                      # 0 = virtual root (document preamble)
    title: str
    text: str = ""                  # verbatim own text (heading line + body) → lossless
    children: list["Section"] = field(default_factory=list)
    parent: Optional["Section"] = None
    synthetic: bool = False
    order: int = 0                  # preorder index = document order

    @property
    def path(self) -> tuple[str, ...]:
        out, n = [], self
        while n is not None and n.level > 0:
            out.append(n.title)
            n = n.parent
        return tuple(reversed(out))


def _fence_update(fence: Optional[str], line: str) -> tuple[Optional[str], bool]:
    """Returns (new_fence_state, line_is_inside_or_on_fence)."""
    m = FENCE_RE.match(line.rstrip("\n"))
    if fence:
        if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
            return None, True
        return fence, True
    if m:
        return m.group(1), True
    return None, False


def parse_markdown(md: str) -> Section:
    root = Section(level=0, title="")
    stack = [root]
    fence = None
    for line in md.splitlines(keepends=True):
        fence, in_code = _fence_update(fence, line)
        m = None if in_code else HEADING_RE.match(line.rstrip("\n"))
        if m:
            level = len(m.group(1))
            while stack[-1].level >= level:
                stack.pop()
            node = Section(level=level, title=m.group(2).strip(), parent=stack[-1])
            stack[-1].children.append(node)
            stack.append(node)
        stack[-1].text += line
    return root


def heading_line(sec: Section) -> str:
    if sec.level == 0 or sec.synthetic or not sec.text.strip():
        return ""
    return sec.text.splitlines()[0].rstrip() + "\n\n"


def heading_prefix(sec: Optional[Section], include_self: bool) -> str:
    """Heading lines of the ancestors (top → down), e.g. '# Bank cards\n\n## Limits\n\n'."""
    chain, n = [], (sec if include_self else (sec.parent if sec else None))
    while n is not None:
        chain.append(heading_line(n))
        n = n.parent
    return "".join(reversed(chain))


def preorder(root: Section) -> list[Section]:
    out, st = [], [root]
    while st:
        n = st.pop()
        out.append(n)
        st.extend(reversed(n.children))
    return out


# ════════════════════════════════════════════════════════════════════════════
# 2. Atomic units & structural splitting
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class Unit:
    text: str
    size: int
    starts_section: bool            # a cut *before* this unit is a clean structural cut
    path: tuple[str, ...]
    order: int                      # order of the section it comes from
    core: int = -1                  # size without trailing whitespace

    def __post_init__(self):
        if self.core < 0:
            self.core = self.size


def split_blocks(text: str) -> list[str]:
    """Paragraph blocks (blank-line separated), code fences kept whole. ''.join(out) == text."""
    blocks, cur, fence = [], [], None
    for line in text.splitlines(keepends=True):
        was_fence = fence
        fence, in_code = _fence_update(fence, line)
        if in_code or was_fence:
            if not was_fence and cur and cur[-1].strip() == "":
                blocks.append("".join(cur))
                cur = []
            cur.append(line)
            continue
        if line.strip() and cur and cur[-1].strip() == "":
            blocks.append("".join(cur))
            cur = []
        cur.append(line)
    if cur:
        blocks.append("".join(cur))
    return blocks


_SPLITTERS = [re.compile(r"\n"), re.compile(r"[.!?;:](?=\s)\s*"), re.compile(r"\s+")]


def _cut_after(text: str, rx: re.Pattern) -> list[str]:
    parts, prev = [], 0
    for m in rx.finditer(text):
        if m.end() > prev and m.end() < len(text):
            parts.append(text[prev:m.end()])
            prev = m.end()
    parts.append(text[prev:])
    return [p for p in parts if p]


def _hard_cut(text: str, cap: int, measure: Measure) -> list[str]:
    out = []
    while text:
        lo, hi = 1, len(text)
        while lo < hi:                          # largest prefix that fits
            mid = (lo + hi + 1) // 2
            if measure(text[:mid]) <= cap:
                lo = mid
            else:
                hi = mid - 1
        out.append(text[:lo])
        text = text[lo:]
    return out


def fits(text: str, cap: int, measure: Measure) -> bool:
    """Budget convention: trailing whitespace is free (never creates a chunk of its own)."""
    return measure(text.rstrip()) <= cap


def pack_contiguous(pieces: list[str], cap: int, measure: Measure) -> list[str]:
    """Greedy contiguous packing — optimal for minimising the number of contiguous groups."""
    out, cur = [], ""
    for p in pieces:
        if cur and not p.strip():
            cur += p
        elif cur and not fits(cur + p, cap, measure):
            out.append(cur)
            cur = p
        else:
            cur += p
    if cur:
        out.append(cur)
    return out


def split_to_fit(text: str, cap: int, measure: Measure, depth: int = 0) -> list[str]:
    if fits(text, cap, measure):
        return [text]
    if depth >= len(_SPLITTERS):
        return _hard_cut(text, cap, measure)
    parts = _cut_after(text, _SPLITTERS[depth])
    if len(parts) == 1:
        return split_to_fit(text, cap, measure, depth + 1)
    fine = [q for p in parts for q in split_to_fit(p, cap, measure, depth + 1)]
    return pack_contiguous(fine, cap, measure)


def section_units(sec: Section, cap: int, measure: Measure) -> list[Unit]:
    blocks = split_blocks(sec.text)
    # glue a heading-only first block to the next block (never leave a lonely title)
    if len(blocks) > 1 and HEADING_RE.match(blocks[0].strip()) and "\n" not in blocks[0].strip():
        blocks = [blocks[0] + blocks[1]] + blocks[2:]
    units = []
    for b in blocks:
        for piece in split_to_fit(b, cap, measure):
            if units and not piece.strip():          # whitespace never stands alone
                u = units[-1]
                units[-1] = Unit(u.text + piece, measure(u.text + piece), u.starts_section,
                                 u.path, u.order, u.core)
                continue
            units.append(Unit(piece, measure(piece), not units, sec.path, sec.order,
                              measure(piece.rstrip())))
    return glue_headings(units, cap, measure)


def _is_heading_only(u: Unit) -> bool:
    t = u.text.strip()
    return "\n" not in t and bool(HEADING_RE.match(t))


def glue_headings(units: list[Unit], cap: int, measure: Measure) -> list[Unit]:
    """A heading never ends up alone: re-split the next unit so its first piece has room for it."""
    out, i = [], 0
    while i < len(units):
        u = units[i]
        nxt = units[i + 1] if i + 1 < len(units) else None
        room = cap - u.size
        if _is_heading_only(u) and nxt is not None and nxt.order == u.order and room > 0:
            first, *rest = split_to_fit(nxt.text, room, measure)
            rest = pack_contiguous(rest, cap, measure) if rest else []
            t = u.text + first
            out.append(Unit(t, measure(t), u.starts_section, u.path, u.order, measure(t.rstrip())))
            out += [Unit(r, measure(r), False, nxt.path, nxt.order, measure(r.rstrip())) for r in rest]
            i += 2
        else:
            out.append(u)
            i += 1
    return out


def refit(units: list[Unit], cap: int, measure: Measure) -> list[Unit]:
    out = []
    for u in units:
        if u.core <= cap:
            out.append(u)
            continue
        for i, p in enumerate(split_to_fit(u.text, cap, measure)):
            out.append(Unit(p, measure(p), u.starts_section and i == 0, u.path, u.order,
                            measure(p.rstrip())))
    return glue_headings(out, cap, measure)


def explode_oversized(root: Section, cap: int, measure: Measure, ctx: bool = False,
                      topic: Optional["TopicScorer"] = None, w_topic: float = 1.0) -> int:
    """Sections whose own text > cap get their overflow moved into synthetic children."""
    created = 0
    for sec in preorder(root):
        cap_s = max(1, cap - (measure(heading_prefix(sec, True)) if ctx else 0))
        if fits(sec.text, cap_s, measure):
            continue
        units = section_units(sec, cap_s, measure)
        if topic:      # cut the oversized section where its subject changes, not just where it's full
            segs, _ = segment(units, cap_s, SegParams(w_topic=w_topic), cutcost=topic.cut_costs(units))
            groups = ["".join(u.text for u in sg) for sg in segs]
        else:
            groups = pack_contiguous([u.text for u in units], cap_s, measure)
        sec.text = groups[0]
        extra = [
            Section(level=sec.level + 1, title=f"{sec.title or 'preamble'} (part {k})",
                    text=g, parent=sec, synthetic=True)
            for k, g in enumerate(groups[1:], start=2)
        ]
        sec.children[0:0] = extra
        created += len(extra)
    for i, n in enumerate(preorder(root)):
        n.order = i
    return created


# ════════════════════════════════════════════════════════════════════════════
# 2b. Topic shifts: how similar is the text on both sides of each possible cut?
# ════════════════════════════════════════════════════════════════════════════
_STOP = set("""the and for are but not you your with this that from have has was were will can its
our they them their then than into out about also any all one two more most such only over
les des une un est pas pour par sur dans avec qui que aux ces son ses sont mais plus vous nous
leur leurs elle ils elles été être fait faire comme tout tous très bien même entre sans sous""".split())


class TopicScorer:
    """cut_costs(units)[j] ∈ [0, 1]: high = the text before and after cut j talks about the same
    thing (cutting there splits a topic), low = the subject changes there (a good place to cut).

    embedder 'tfidf'      : built-in lexical similarity, no dependency (fitted on the document)
    embedder 'st:<model>' : sentence-transformers model, e.g. st:paraphrase-multilingual-MiniLM-L12-v2
    """

    def __init__(self, embedder: str = "tfidf", window: int = 1, doc: str = ""):
        self.window, self.kind, self.cache = window, embedder, {}
        if embedder.startswith("st:"):
            from sentence_transformers import SentenceTransformer  # type: ignore
            self.model = SentenceTransformer(embedder[3:])
        else:
            blocks = [b for b in split_blocks(doc) if b.strip()] or [doc]
            df: dict = {}
            for b in blocks:
                for t in set(self._tokens(b)):
                    df[t] = df.get(t, 0) + 1
            n = len(blocks)
            self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [t for t in re.findall(r"[^\W\d_]{3,}", text.lower()) if t not in _STOP]

    def _vec(self, text: str):
        if text not in self.cache:
            if self.kind.startswith("st:"):
                self.cache[text] = self.model.encode([text], normalize_embeddings=True)[0].tolist()
            else:
                v: dict = {}
                for t in self._tokens(text):
                    v[t] = v.get(t, 0) + self.idf.get(t, 1.0)
                norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
                self.cache[text] = {k: x / norm for k, x in v.items()}
        return self.cache[text]

    @staticmethod
    def _cos(a, b) -> float:
        if isinstance(a, dict):
            if len(a) > len(b):
                a, b = b, a
            return sum(x * b.get(k, 0.0) for k, x in a.items())
        return sum(x * y for x, y in zip(a, b))

    def similarities(self, units: list["Unit"]) -> list[float]:
        n, w = len(units), self.window
        sims = [0.0] * (n + 1)
        for j in range(1, n):
            left = "".join(u.text for u in units[max(0, j - w):j])
            right = "".join(u.text for u in units[j:j + w])
            sims[j] = max(0.0, self._cos(self._vec(left), self._vec(right)))
        return sims

    def cut_costs(self, units: list["Unit"]) -> list[float]:
        sims = self.similarities(units)
        top = max(sims) or 1.0
        return [x / top for x in sims]          # relative: the most "same-topic" cut costs 1


# ════════════════════════════════════════════════════════════════════════════
# 3. Parents: optimal tree partitioning (Kundu–Misra) + sibling packing
# ════════════════════════════════════════════════════════════════════════════
def kundu_misra(root: Section, cap: int, w: dict, contiguous: bool = False,
                capf: Optional[Callable[[Section], int]] = None, hard_root: bool = False) -> tuple[set, dict]:
    """optimal : cut heaviest child sub-trees first → provably minimum #components.
    contiguous : keep the longest *prefix* of children that fits, cut the rest → every
                 parent is one contiguous slice of the document (slightly more parents)."""
    cut, resid, truncated = {root}, {}, {}

    def visit(v: Section) -> int:
        res = [(visit(c), c) for c in v.children]
        truncated[v] = False
        cv = capf(v) if capf else cap        # room left once the ancestor headings are repeated
        if hard_root and v.level == 0:       # top-level '#' sections never share a parent
            for _, c in res:
                cut.add(c)
            truncated[v] = True
            resid[v] = w[v]
            return w[v]
        if contiguous:
            total, overflow = w[v], False
            for r, c in res:
                if overflow or total + r > cv:
                    overflow = True
                    cut.add(c)
                else:
                    total += r
                    if truncated[c]:      # c's slice ends early → nothing after it may join
                        overflow = True
            truncated[v] = overflow
        else:
            total = w[v] + sum(r for r, _ in res)
            for r, c in sorted(res, key=lambda x: -x[0]):   # heaviest first
                if total <= cv:
                    break
                cut.add(c)
                total -= r
        resid[v] = total
        return total

    sys.setrecursionlimit(max(1000, 10 * len(w)))
    visit(root)
    return cut, resid


def component(c: Section, cut: set) -> list[Section]:
    out, st = [], [c]
    while st:
        n = st.pop()
        out.append(n)
        st.extend(ch for ch in reversed(n.children) if ch not in cut)
    return out


def group_roots(m: list[Section]) -> list[Section]:
    ms = set(m)
    return [n for n in m if n.parent not in ms]


def build_parents(root: Section, cap: int, measure: Measure, contiguous: bool = False,
                  respect: bool = False, ctx: bool = False) -> list[list[Section]]:
    nodes = preorder(root)
    w = {n: measure(n.text) for n in nodes}
    pre_excl = {n: (measure(heading_prefix(n, False)) if ctx else 0) for n in nodes}
    pre_incl = {n: (measure(heading_prefix(n, True)) if ctx else 0) for n in nodes}
    cut, resid = kundu_misra(root, cap, w, contiguous, capf=lambda v: max(1, cap - pre_excl[v]),
                             hard_root=respect)

    # pack runs of *adjacent* cut siblings (text between them is not owned by the parent)
    groups: list[list[Section]] = [[root]]
    for v in nodes:
        run: list[Section] = []
        for ch in v.children + [None]:
            if ch is not None and ch in cut:
                run.append(ch)
                continue
            cur, size = [], 0
            room = cap - pre_incl[v]                   # packed siblings repeat v's headings
            if respect and v.level == 0:
                room = -1                              # never pack two top-level sections together
            for c in run:
                if cur and size + resid[c] > room:
                    groups.append(cur)
                    cur, size = [], 0
                cur.append(c)
                size += resid[c]
            if cur:
                groups.append(cur)
            run = []

    parents = []
    for g in groups:
        members = sorted((n for c in g for n in component(c, cut)), key=lambda n: n.order)
        if "".join(n.text for n in members).strip():
            parents.append(members)
    parents.sort(key=lambda m: m[0].order)

    # final pass: merge neighbouring parents that are adjacent slices of the document
    def is_slice(m):
        return m[-1].order - m[0].order == len(m) - 1

    def same_parent(a, b):
        ps = {r.parent for r in group_roots(a) + group_roots(b)}
        return len(ps) == 1 and next(iter(ps)) is not None and next(iter(ps)).level > 0

    merged: list[list[Section]] = []
    for m in parents:
        if (merged and is_slice(merged[-1]) and is_slice(m)
                and m[0].order == merged[-1][-1].order + 1
                and (not respect or same_parent(merged[-1], m))
                and fits((heading_prefix(group_roots(merged[-1])[0], False) if ctx else "")
                         + "".join(n.text for n in merged[-1] + m), cap, measure)):
            merged[-1] = merged[-1] + m
        else:
            merged.append(m)
    return merged


# ════════════════════════════════════════════════════════════════════════════
# 4. Children: k-constrained shortest path in the cut-position DAG
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class SegParams:
    kmin: int = 1
    kmax: int = 10**9
    target: Optional[int] = None
    w_count: float = 1.0      # each extra child costs this much
    w_fill: float = 0.5       # (1 - fill)² per child → balanced, well-filled children
    w_cut: float = 0.3        # cutting in the middle of a section
    w_target: float = 1.0     # |k - target|
    w_ctx: float = 0.2        # per ancestor heading dropped from a chunk's repeated headings
    w_topic: float = 0.0      # × similarity across the cut (only with a TopicScorer)


def segment(units: list[Unit], cap: int, p: SegParams,
            ctxfn: Optional[Callable[[int, int], tuple[int, int]]] = None,
            cutcost: Optional[list[float]] = None) -> tuple[list[list[Unit]], bool]:
    """Returns (segments, fanout_constraint_respected).
    ctxfn(i, body_size) → (size of the headings repeated if a chunk starts at unit i,
                           number of ancestor headings that had to be dropped to fit)."""
    n = len(units)
    if n == 0:
        return [], True
    pre = [0]
    for u in units:
        pre.append(pre[-1] + u.size)
    INF = float("inf")
    ctxfn = ctxfn or (lambda i, b: (0, 0))

    def cut_pen(j: int) -> float:
        if j == n:
            return 0.0
        topic = p.w_topic * cutcost[j] if cutcost else 0.0      # cutting inside a topic costs more
        return (0.0 if units[j].starts_section else p.w_cut) + topic

    prev = [INF] * (n + 1)
    prev[0] = 0.0
    backs: list[list[int]] = []
    best = None           # (score, k) respecting [kmin, kmax]
    fallback = None       # best over any k (if constraints infeasible)
    for k in range(1, n + 1):
        cur, bk = [INF] * (n + 1), [-1] * (n + 1)
        for j in range(1, n + 1):
            i = j - 1
            last = units[j - 1].core                 # trailing whitespace of a chunk is free
            while i >= 0 and pre[j - 1] - pre[i] + last <= cap:
                b = pre[j - 1] - pre[i] + last
                hsize, dropped = ctxfn(i, b)
                s = b + hsize
                if prev[i] < INF and s <= cap:
                    c = prev[i] + p.w_fill * ((cap - s) / cap) ** 2 + cut_pen(j) + p.w_ctx * dropped
                    if c < cur[j]:
                        cur[j], bk[j] = c, i
                i -= 1
        backs.append(bk)
        if cur[n] < INF:
            score = cur[n] + p.w_count * k + (p.w_target * abs(k - p.target) if p.target else 0)
            if p.kmin <= k <= p.kmax and (best is None or score < best[0]):
                best = (score, k)
            if fallback is None or (k < p.kmin and k > fallback[1]) or (k > p.kmax and fallback[1] > p.kmax and k < fallback[1]):
                fallback = (score, k)
        prev = cur
        if k >= p.kmax and (best is not None or fallback is not None):
            break
    ok = best is not None
    _, k = best if ok else fallback
    segs, j = [], n
    for layer in range(k - 1, -1, -1):
        i = backs[layer][j]
        segs.append(units[i:j])
        j = i
    return list(reversed(segs)), ok


def overlap_prefix(prev_text: str, budget: int, measure: Measure) -> str:
    if budget <= 0:
        return ""
    sents = _cut_after(prev_text, _SPLITTERS[1])
    out = ""
    for s in reversed(sents):
        if measure(s + out) > budget:
            break
        out = s + out
    return out


# ════════════════════════════════════════════════════════════════════════════
# 5. Orchestration
# ════════════════════════════════════════════════════════════════════════════
def _common_path(paths: list[tuple]) -> list[str]:
    if not paths:
        return []
    out = []
    for parts in zip(*paths):
        if all(x == parts[0] for x in parts):
            out.append(parts[0])
        else:
            break
    return out


def _parents_for_cap(md: str, cap: int, measure: Measure, mode: str = "auto",
                     respect: bool = True, ctx: bool = True, topic=None, w_topic: float = 1.0):
    """mode: 'tree' (Kundu–Misra, heaviest child cut first), 'contiguous' (keep children in order,
    no hole), or 'auto' = whichever gives fewer parents, ties → contiguous.
    respect=True: a parent stays inside one branch and top-level '#' sections never share a parent."""
    best = None
    modes = ["contiguous", "tree"] if mode == "auto" else [mode]
    for m in modes:
        root = parse_markdown(md)
        synthetic = explode_oversized(root, cap, measure, ctx, topic, w_topic)
        parents = build_parents(root, cap, measure, contiguous=(m == "contiguous"), respect=respect, ctx=ctx)
        if best is None or len(parents) < len(best[1]):
            best = (root, parents, synthetic, m)
    return best


def chunk_markdown(
    md: str,
    levels: list[int],
    unit: str = "chars",
    fanout: Optional[list[tuple[int, int]]] = None,
    target_children: Optional[int] = None,
    target_parents: Optional[int] = None,
    overlap: int = 0,
    seg_weights: Optional[dict] = None,
    mode: str = "auto",
    respect_sections: bool = True,
    heading_context: bool = True,
    topic: Optional[str] = None,
    w_topic: float = 1.0,
    topic_window: int = 1,
) -> dict:
    measure = make_measure(unit)
    fanout = fanout or [(1, 10**9)]
    margin = 0 if unit == "chars" else 0.02          # token sums are not exactly additive
    caps = [max(1, int(c * (1 - margin))) for c in levels]

    scorer = TopicScorer(topic, topic_window, md) if topic else None

    # ── level 1: parents ────────────────────────────────────────────────────
    cap1 = caps[0]
    root, parents, synthetic, mode_used = _parents_for_cap(md, cap1, measure, mode, respect_sections, heading_context, scorer, w_topic)
    if target_parents and len(parents) <= target_parents:
        lo, hi = 1, cap1                              # smallest cap still giving ≤ N parents
        while lo < hi:
            mid = (lo + hi) // 2
            if len(_parents_for_cap(md, mid, measure, mode, respect_sections, heading_context, scorer, w_topic)[1]) <= target_parents:
                hi = mid
            else:
                lo = mid + 1
        cap1 = lo
        root, parents, synthetic, mode_used = _parents_for_cap(md, cap1, measure, mode, respect_sections, heading_context, scorer, w_topic)

    chunks: list[dict] = []
    warnings: list[str] = []
    if target_parents and len(parents) > target_parents:
        warnings.append(f"target_parents={target_parents} infeasible at cap {levels[0]}: "
                        f"minimum is {len(parents)} → raise the parent budget")

    secmap = {n.order: n for n in preorder(root)}

    def ctx_chain(u: Unit) -> list[str]:
        """Ancestor heading lines (top → nearest) a chunk starting with unit u should repeat."""
        if not heading_context:
            return []
        sec = secmap[u.order]
        n = sec if not u.starts_section else sec.parent
        out = []
        while n is not None:
            h = heading_line(n)
            if h:
                out.append(h)
            n = n.parent
        return out[::-1]

    def fit_ctx(u: Unit, body_size: int, room: int) -> tuple[str, int]:
        """Full sentences win over context: drop the TOP headings first, keep the nearest."""
        chain = ctx_chain(u)
        for k in range(len(chain) + 1):
            cand = "".join(chain[k:])
            if body_size + measure(cand) <= room:
                return cand, k
        return "", len(chain)

    def emit(cid, level, parent_id, units, cap, prefix="", ctx=""):
        body = "".join(u.text for u in units)
        rec = {
            "id": cid, "level": level, "parent_id": parent_id,
            "heading_path": _common_path([u.path for u in units]) or list(units[0].path),
            "sections": sorted({" > ".join(u.path) or "(preamble)" for u in units}),
            "size": measure((ctx + prefix + body).rstrip()), "cap": cap,
            "context_prefix": ctx, "overlap_prefix": prefix, "text": ctx + prefix + body, "children": [],
        }
        chunks.append(rec)
        return rec, body

    def recurse(rec, body_units, depth):
        if depth >= len(caps):
            return
        cap = caps[depth]
        kmin, kmax = fanout[min(depth - 1, len(fanout) - 1)]
        params = SegParams(kmin=kmin, kmax=kmax, target=target_children,
                           w_topic=w_topic if scorer else 0.0, **(seg_weights or {}))
        room = max(1, cap - overlap)
        units = refit(body_units, room, measure)       # split text exactly as without headings
        cache: dict = {}

        def ctxfn(i, b):
            if (i, b) not in cache:
                t, k = fit_ctx(units[i], b, room)
                cache[(i, b)] = (measure(t), k)
            return cache[(i, b)]

        segs, ok = segment(units, room, params, ctxfn, scorer.cut_costs(units) if scorer else None)
        if not ok:
            warnings.append(f"{rec['id']}: fan-out {kmin}-{kmax} infeasible at cap {cap} → {len(segs)} children")
        prev_body = ""
        for i, seg in enumerate(segs, start=1):
            pre = overlap_prefix(prev_body, overlap, measure) if i > 1 else ""
            bsize = measure("".join(u.text for u in seg).rstrip())
            child, prev_body = emit(f"{rec['id']}.{i}", depth + 1, rec["id"], seg, cap, pre,
                                    fit_ctx(seg[0], bsize, room)[0])
            rec["children"].append(child["id"])
            recurse(child, seg, depth + 1)

    for pi, members in enumerate(parents, start=1):
        units = [u for s in members for u in section_units(s, cap1, measure)]
        rec, _ = emit(f"p{pi}", 1, None, units, levels[0], "",
                      heading_prefix(group_roots(members)[0], False) if heading_context else "")
        rec["section_roots"] = [" > ".join(s.path) or "(preamble)" for s in members
                                if s.parent is None or s.parent not in members]
        recurse(rec, units, 1)

    # ── verification ────────────────────────────────────────────────────────
    by_id = {c["id"]: c for c in chunks}
    lvl1 = [c for c in chunks if c["level"] == 1]
    nodes_sorted = sorted((n for m in parents for n in m), key=lambda n: n.order)
    lossless_doc = "".join(n.text for n in nodes_sorted) == md
    def body(c):
        return c["text"][len(c["context_prefix"]) + len(c["overlap_prefix"]):]

    lossless_children = all(
        "".join(body(by_id[k]) for k in c["children"]) == body(c) for c in chunks if c["children"]
    )
    over = [c["id"] for c in chunks if c["size"] > c["cap"]]

    total = measure(md)
    stats = {"total_size": total, "unit": unit, "synthetic_sections_created": synthetic,
             "parent_cap_used": cap1, "partition_mode_used": mode_used, "lossless_document": lossless_doc,
             "lossless_children": lossless_children, "over_budget_chunks": over, "levels": {}}
    for L in range(1, len(levels) + 1):
        cs = [c for c in chunks if c["level"] == L]
        if not cs:
            continue
        sizes = [c["size"] for c in cs]
        fan = [len(c["children"]) for c in chunks if c["level"] == L - 1] if L > 1 else []
        st = {"count": len(cs), "cap": levels[L - 1], "min": min(sizes), "max": max(sizes),
              "mean": round(sum(sizes) / len(sizes), 1),
              "mean_fill": round(sum(sizes) / len(sizes) / levels[L - 1], 3)}
        if L == 1:
            st["lower_bound_count"] = math.ceil(total / levels[0])
        else:
            st["fanout_min_max"] = [min(fan), max(fan)] if fan else None
            dup = sum(measure(c["overlap_prefix"]) for c in cs)   # duplicated content
            st["overlap_ratio"] = round(dup / sum(sizes), 4) if sum(sizes) else 0
        hdr = sum(measure(c["context_prefix"]) for c in cs)       # repeated heading lines
        st["repeated_heading_ratio"] = round(hdr / sum(sizes), 4) if sum(sizes) else 0
        stats["levels"][L] = st
    stats["warnings"] = warnings
    return {"config": {"levels": levels, "unit": unit, "fanout": fanout,
                       "target_children": target_children, "target_parents": target_parents,
                       "overlap": overlap, "mode": mode,
                       "respect_sections": respect_sections, "heading_context": heading_context,
                       "topic": topic, "w_topic": w_topic if topic else None},
            "stats": stats, "chunks": chunks}


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════
def print_tree(result: dict) -> None:
    by_id = {c["id"]: c for c in result["chunks"]}

    def show(cid, indent):
        c = by_id[cid]
        path = " > ".join(c["heading_path"]) or "(preamble)"
        bar = "█" * max(1, round(10 * c["size"] / c["cap"]))
        print(f"{'  ' * indent}{c['id']:<10} {c['size']:>6}/{c['cap']:<6} {bar:<10} {path}")
        for k in c["children"]:
            show(k, indent + 1)

    for c in result["chunks"]:
        if c["level"] == 1:
            show(c["id"], 0)


def _parse_fanout(s: str) -> list[tuple[int, int]]:
    out = []
    for part in s.split(";"):
        a, _, b = part.strip().partition("-")
        out.append((int(a), int(b) if b else int(a)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("markdown")
    ap.add_argument("--levels", default="4000,1000", help="budget per level, e.g. 4000,1000,300")
    ap.add_argument("--unit", choices=["chars", "tokens"], default="chars")
    ap.add_argument("--fanout", default="1-1000000", help="children per chunk 'min-max', per level with ';'")
    ap.add_argument("--target-children", type=int)
    ap.add_argument("--target-parents", type=int)
    ap.add_argument("--overlap", type=int, default=0, help="sentence-snapped overlap budget (default 0)")
    ap.add_argument("--w-cut", type=float, default=0.3, help="penalty for cutting inside a section")
    ap.add_argument("--w-fill", type=float, default=0.5, help="penalty weight for under-filled children")
    ap.add_argument("--mode", choices=["auto", "tree", "contiguous"], default="auto",
                    help="tree = Kundu–Misra min connected sub-trees; contiguous = each parent is one "
                         "slice of the doc; auto = whichever gives fewer parents (ties → contiguous)")
    ap.add_argument("--no-respect-sections", action="store_true",
                    help="allow a parent to mix sections from different parent headings (fewer parents)")
    ap.add_argument("--no-heading-context", action="store_true",
                    help="do not repeat the ancestor headings at the top of each chunk")
    ap.add_argument("--topic", metavar="EMBEDDER",
                    help="topic-aware cuts: 'tfidf' (built-in) or 'st:<sentence-transformers model>'")
    ap.add_argument("--w-topic", type=float, default=1.0, help="weight of the topic cost (default 1.0)")
    ap.add_argument("-o", "--out", help="write JSON here")
    ap.add_argument("--tree", action="store_true", help="print the chunk tree")
    a = ap.parse_args()

    md = open(a.markdown, encoding="utf-8").read()
    res = chunk_markdown(
        md, [int(x) for x in a.levels.split(",")], a.unit, _parse_fanout(a.fanout),
        a.target_children, a.target_parents, a.overlap, {"w_cut": a.w_cut, "w_fill": a.w_fill}, a.mode,
        not a.no_respect_sections, not a.no_heading_context, a.topic, a.w_topic,
    )
    if a.tree:
        print_tree(res)
        print()
    print(json.dumps(res["stats"], indent=2, ensure_ascii=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
