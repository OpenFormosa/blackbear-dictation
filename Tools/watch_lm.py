#!/usr/bin/env python3
"""Token 3-gram language model and CTC prefix beam search for BlackBear Flash on Apple Watch.

The LM's units are the Flash CTC vocabulary itself (byte-level BPE, 8,192 ids, id 0 = CTC blank), so the watch
decoder scores every emitted token directly, with no word lexicon. Estimation is interpolated modified Kneser-Ney
with optional count pruning; backoff weights are renormalised afterwards so each conditional distribution sums to
one even after pruning.

Binary layout (little-endian, every section naturally aligned; "ln" = natural log):

    header  64 bytes  magic b"BBLM", u32 version=1, order=3, vocab=V, bos, eos, n2, n3, scale, 7 x u32 reserved
    f32[V]            unigram ln p                (bos and blank: -100)
    f32[V]            unigram ln backoff
    u32[V+1]          bigram offsets by history token
    u32[n2+1]         trigram offsets by bigram index
    u16[n2]           bigram word (sorted within each history)
    i16[n2]           bigram ln p * scale
    i16[n2]           bigram ln backoff * scale
    u16[n3]           trigram word (sorted within each bigram history)
    i16[n3]           trigram ln p * scale

`FlashBeamSearch.swift` mirrors `TokenTrigram` and `beam_search` exactly; Tests/WatchFlashChecks.swift compares them.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOKENS = 8192
BOS = TOKENS
EOS = TOKENS + 1
VOCAB = TOKENS + 2
SCALE = 1024
MAGIC = b"BBLM"
HEADER = 64
FLOOR = -100.0
SENTENCE_END = set("。！？!?；;…\n\r")


# ---------------------------------------------------------------------------------------------- text
def _is_han(ch: str) -> bool:
    o = ord(ch)
    return 0x3400 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F or 0x3100 <= o <= 0x312F


def normalize(text: str) -> list[str]:
    """Split into sentences, as CTC targets look: NFKC, no punctuation or symbols, no spaces between Han characters.

    Only sentence-final punctuation starts a new LM sentence; commas and quotes are dropped in place, because the
    watch decodes up to 10 s of speech as one utterance and clauses must stay joined.
    """
    out, cur = [], []

    def flush():
        s = "".join(cur)
        s = " ".join(s.split())
        chars = list(s)
        kept = [c for i, c in enumerate(chars)
                if not (c == " " and 0 < i < len(chars) - 1 and (_is_han(chars[i - 1]) or _is_han(chars[i + 1])))]
        s = "".join(kept).strip()
        if s:
            out.append(s)
        cur.clear()

    for ch in unicodedata.normalize("NFKC", text):
        if ch in SENTENCE_END:
            flush()
        elif ch.isspace():
            cur.append(" ")
        elif unicodedata.category(ch)[0] in "PSC":
            cur.append(" ")  # dropped beside Han; separates Latin words
        else:
            cur.append(ch)
    flush()
    return out


def read_corpus(paths: list[Path], jsonl_field: str | None) -> list[str]:
    lines = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                if jsonl_field:
                    value = json.loads(raw)
                    for key in jsonl_field.split("."):
                        value = value.get(key) if isinstance(value, dict) else None
                    if not isinstance(value, str):
                        continue
                    raw = value
                lines.extend(normalize(raw))
    return lines


def ctc_vocab_check(tokenizer_path: Path) -> set[int]:
    cfg = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if cfg["model"]["type"] != "BPE" or len(cfg["model"]["vocab"]) != TOKENS:
        raise ValueError("expected the 8,192-entry Flash CTC byte-level BPE tokenizer")
    return {t["id"] for t in cfg.get("added_tokens", []) if t.get("special")}


def encode(lines: list[str], tokenizer_path: Path) -> list[np.ndarray]:
    from tokenizers import Tokenizer
    special = ctc_vocab_check(tokenizer_path)
    tk = Tokenizer.from_file(str(tokenizer_path))
    out = []
    for i in range(0, len(lines), 4096):
        for enc in tk.encode_batch(lines[i:i + 4096], add_special_tokens=False):
            ids = [t for t in enc.ids if t not in special and 0 < t < TOKENS]
            if ids:
                out.append(np.asarray(ids, dtype=np.int64))
    return out


# ---------------------------------------------------------------------------------------------- estimation
def _discounts(counts: np.ndarray) -> np.ndarray:
    """Modified Kneser-Ney D1, D2, D3+ from count-of-counts (Chen & Goodman), with safe fallbacks."""
    t = [int(np.sum(counts == k)) for k in (1, 2, 3, 4)]
    fallback = np.array([0.5, 1.0, 1.5])
    if min(t) == 0:
        return fallback
    y = t[0] / (t[0] + 2 * t[1])
    d = np.array([1 - 2 * y * t[1] / t[0], 2 - 3 * y * t[2] / t[1], 3 - 4 * y * t[3] / t[2]])
    if not np.all((d > 0) & (d < np.array([1, 2, 3]))):
        return fallback
    return d


def _discount_of(counts: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.where(counts >= 3, d[2], np.where(counts == 2, d[1], np.where(counts == 1, d[0], 0.0)))


def _gamma_mass(hist_index: np.ndarray, counts: np.ndarray, d: np.ndarray, size: int) -> np.ndarray:
    mass = np.zeros(size)
    for k, dk in ((1, d[0]), (2, d[1])):
        np.add.at(mass, hist_index[counts == k], dk)
    np.add.at(mass, hist_index[counts >= 3], d[2])
    return mass


@dataclass
class Estimate:
    uni_logp: np.ndarray       # f64[V]
    uni_bo: np.ndarray         # f64[V]
    bi_keys: np.ndarray        # i64 sorted, h*V+w
    bi_logp: np.ndarray
    bi_bo: np.ndarray
    tri_keys: np.ndarray       # i64 sorted, (u*V+v)*V+w
    tri_logp: np.ndarray
    discounts: dict
    tokens: int
    sentences: int


def estimate(sentences: list[np.ndarray], prune2: int = 1, prune3: int = 1) -> Estimate:
    if not sentences:
        raise ValueError("empty corpus")
    V = VOCAB
    seq = np.concatenate([np.concatenate([[BOS], s, [EOS]]) for s in sentences]).astype(np.int64)
    a, b, c = seq[:-2], seq[1:-1], seq[2:]
    ok3 = (a != EOS) & (b != EOS)
    k3, c3 = np.unique((a[ok3] * V + b[ok3]) * V + c[ok3], return_counts=True)
    x, y = seq[:-1], seq[1:]
    ok2 = x != EOS
    k2, c2raw = np.unique(x[ok2] * V + y[ok2], return_counts=True)

    # adjusted counts: continuation counts below the top order, raw counts for n-grams starting at <s>
    suffix, cont2 = np.unique(k3 % (V * V), return_counts=True)
    a2 = c2raw.astype(np.float64)
    hist2 = k2 // V
    pos = np.searchsorted(suffix, k2)
    found = (pos < len(suffix)) & (suffix[np.minimum(pos, len(suffix) - 1)] == k2)
    use_cont = (hist2 != BOS) & found
    a2[use_cont] = cont2[pos[use_cont]]
    a1 = np.bincount(k2 % V, minlength=V).astype(np.float64)  # distinct left contexts of each word
    a1[BOS] = 0
    a1[0] = 0

    d1, d2, d3 = _discounts(a1[a1 > 0]), _discounts(a2), _discounts(c3.astype(np.float64))

    # unigrams: interpolate with uniform over predictable tokens (1..8191 and </s>)
    predictable = np.ones(V, dtype=bool)
    predictable[[0, BOS]] = False
    total1 = a1.sum()
    gamma0 = _gamma_mass(np.zeros(int((a1 > 0).sum()), dtype=np.int64), a1[a1 > 0], d1, 1)[0] / total1
    p1 = np.maximum(a1 - _discount_of(a1, d1), 0) / total1 + gamma0 / predictable.sum()
    p1[~predictable] = 0

    # bigrams (full interpolated values for every observed bigram)
    tot2 = np.bincount(hist2, weights=a2, minlength=V)
    gam2 = _gamma_mass(hist2, a2, d2, V) / np.maximum(tot2, 1e-300)
    w2 = k2 % V
    p2 = np.maximum(a2 - _discount_of(a2, d2), 0) / tot2[hist2] + gam2[hist2] * p1[w2]

    # trigrams
    h3k = k3 // V
    h3, h3_inv = np.unique(h3k, return_inverse=True)
    tot3 = np.bincount(h3_inv, weights=c3.astype(np.float64))
    gam3 = _gamma_mass(h3_inv, c3, d3, len(h3)) / tot3
    sfx = np.searchsorted(k2, k3 % (V * V))
    p3 = np.maximum(c3 - _discount_of(c3.astype(np.float64), d3), 0) / tot3[h3_inv] + gam3[h3_inv] * p2[sfx]

    # pruning by raw count; keep every bigram that is the history of a kept trigram
    keep3 = c3 >= prune3
    keep2 = c2raw >= prune2
    keep2[np.searchsorted(k2, h3k[keep3])] = True
    bk, bp, bh, bw = k2[keep2], p2[keep2], hist2[keep2], w2[keep2]
    tk, tp = k3[keep3], p3[keep3]

    # renormalised backoffs: bo(h) = (1 - sum_kept p(w|h)) / (1 - sum_kept p_lower(w|h'))
    num = 1 - np.bincount(bh, weights=bp, minlength=V)
    den = 1 - np.bincount(bh, weights=p1[bw], minlength=V)
    has = np.bincount(bh, minlength=V) > 0
    uni_bo = np.where(has, np.maximum(num, 1e-12) / np.maximum(den, 1e-12), 1.0)

    def lower_bigram(v: np.ndarray, w: np.ndarray) -> np.ndarray:
        key = v * V + w
        i = np.searchsorted(bk, key)
        hit = (i < len(bk)) & (bk[np.minimum(i, len(bk) - 1)] == key)
        return np.where(hit, bp[np.minimum(i, len(bk) - 1)], uni_bo[v] * p1[w])

    th = tk // V
    tw = tk % V
    tv = th % V
    bidx = np.searchsorted(bk, th)
    num3 = 1 - np.bincount(bidx, weights=tp, minlength=len(bk))
    den3 = 1 - np.bincount(bidx, weights=lower_bigram(tv, tw), minlength=len(bk))
    has3 = np.bincount(bidx, minlength=len(bk)) > 0
    bi_bo = np.where(has3, np.maximum(num3, 1e-12) / np.maximum(den3, 1e-12), 1.0)

    with np.errstate(divide="ignore"):
        uni_logp = np.where(predictable, np.log(np.maximum(p1, 1e-300)), FLOOR)
    return Estimate(uni_logp, np.log(uni_bo), bk, np.log(bp), np.log(bi_bo), tk, np.log(tp),
                    {"unigram": d1.tolist(), "bigram": d2.tolist(), "trigram": d3.tolist()},
                    int(sum(len(s) for s in sentences)), len(sentences))


# ---------------------------------------------------------------------------------------------- binary
def _q(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * SCALE), -32768, 32767).astype("<i2")


def write_binary(est: Estimate, path: Path) -> None:
    V = VOCAB
    n2, n3 = len(est.bi_keys), len(est.tri_keys)
    bi_hist = est.bi_keys // V
    bi_off = np.searchsorted(bi_hist, np.arange(V + 1)).astype("<u4")
    tri_hist = est.tri_keys // V
    tri_bidx = np.searchsorted(est.bi_keys, tri_hist)
    tri_off = np.searchsorted(tri_bidx, np.arange(n2 + 1)).astype("<u4")
    header = struct.pack("<4s15I", MAGIC, 1, 3, V, BOS, EOS, n2, n3, SCALE, *([0] * 7))
    assert len(header) == HEADER
    with path.open("wb") as f:
        f.write(header)
        f.write(est.uni_logp.astype("<f4").tobytes())
        f.write(est.uni_bo.astype("<f4").tobytes())
        f.write(bi_off.tobytes())
        f.write(tri_off.tobytes())
        f.write((est.bi_keys % V).astype("<u2").tobytes())
        f.write(_q(est.bi_logp).tobytes())
        f.write(_q(est.bi_bo).tobytes())
        f.write((est.tri_keys % V).astype("<u2").tobytes())
        f.write(_q(est.tri_logp).tobytes())


def write_arpa(est: Estimate, path: Path, names=None) -> None:
    """Optional, for inspection with standard tools; token i is written as t<i>."""
    V = VOCAB
    name = names or (lambda i: "<s>" if i == BOS else "</s>" if i == EOS else f"t{i}")
    ln10 = math.log(10)
    uni = [i for i in range(V) if i == BOS or est.uni_logp[i] > FLOOR]
    with path.open("w", encoding="utf-8") as f:
        f.write(f"\\data\\\nngram 1={len(uni)}\nngram 2={len(est.bi_keys)}\nngram 3={len(est.tri_keys)}\n\n\\1-grams:\n")
        for i in uni:
            lp = -99.0 if i == BOS else est.uni_logp[i] / ln10
            f.write(f"{lp:.6f}\t{name(i)}\t{est.uni_bo[i] / ln10:.6f}\n")
        f.write("\n\\2-grams:\n")
        for k, lp, bo in zip(est.bi_keys, est.bi_logp, est.bi_bo):
            f.write(f"{lp / ln10:.6f}\t{name(k // V)} {name(k % V)}\t{bo / ln10:.6f}\n")
        f.write("\n\\3-grams:\n")
        for k, lp in zip(est.tri_keys, est.tri_logp):
            f.write(f"{lp / ln10:.6f}\t{name(k // V // V)} {name(k // V % V)} {name(k % V)}\n")
        f.write("\n\\end\\\n")


class TokenTrigram:
    """Reads the binary exactly as the watch does (same quantisation, same lookup order)."""

    def __init__(self, path: Path):
        data = path.read_bytes()
        magic, version, order, V, bos, eos, n2, n3, scale = struct.unpack_from("<4s8I", data)
        if magic != MAGIC or version != 1 or order != 3 or V != VOCAB or (bos, eos) != (BOS, EOS):
            raise ValueError("not a BlackBear Flash 3-gram LM")
        o = HEADER

        def take(dtype, n):
            nonlocal o
            arr = np.frombuffer(data, dtype=dtype, count=n, offset=o)
            o += arr.nbytes
            return arr

        self.uni_logp = take("<f4", V).astype(np.float64)
        self.uni_bo = take("<f4", V).astype(np.float64)
        self.bi_off = take("<u4", V + 1)
        self.tri_off = take("<u4", n2 + 1)
        self.bi_word = take("<u2", n2)
        self.bi_logp = take("<i2", n2).astype(np.float64) / scale
        self.bi_bo = take("<i2", n2).astype(np.float64) / scale
        self.tri_word = take("<u2", n3)
        self.tri_logp = take("<i2", n3).astype(np.float64) / scale
        if o != len(data):
            raise ValueError("truncated or oversized LM file")

    @staticmethod
    def _find(words: np.ndarray, lo: int, hi: int, w: int) -> int:
        i = lo + int(np.searchsorted(words[lo:hi], w))
        return i if i < hi and words[i] == w else -1

    def bigram(self, v: int, w: int) -> int:
        return self._find(self.bi_word, int(self.bi_off[v]), int(self.bi_off[v + 1]), w)

    def score(self, u: int, v: int, w: int) -> float:
        """ln p(w | u v); u = -1 means only <s> or one token of history is known."""
        bo = 0.0
        if u >= 0:
            uv = self.bigram(u, v)
            if uv >= 0:
                t = self._find(self.tri_word, int(self.tri_off[uv]), int(self.tri_off[uv + 1]), w)
                if t >= 0:
                    return float(self.tri_logp[t])
                bo += float(self.bi_bo[uv])
        vw = self.bigram(v, w)
        if vw >= 0:
            return bo + float(self.bi_logp[vw])
        return bo + float(self.uni_bo[v]) + float(self.uni_logp[w])


# ---------------------------------------------------------------------------------------------- decoding
NEG = -1e30


def lae(a: float, b: float) -> float:
    if a <= NEG:
        return b
    if b <= NEG:
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def beam_search(top_ids, top_logp, blank_logp, frames: int, lm: TokenTrigram | None, alpha: float, beta: float,
                beam: int = 10, token_floor: float = -12.0, blank_skip: float = math.log(0.999)) -> list[int]:
    """CTC prefix beam search with token 3-gram shallow fusion. Mirrors FlashBeamSearch.swift line by line."""
    parent, token, lmscore = [-1], [-1], [0.0]   # node 0 = empty prefix
    children: dict[tuple[int, int], int] = {}
    beams = {0: (0.0, NEG)}
    use_lm = lm is not None and alpha != 0

    def context(node: int) -> tuple[int, int]:
        if node == 0:
            return -1, BOS
        p = parent[node]
        return (BOS if p == 0 else token[p]), token[node]

    def child(node: int, c: int) -> int:
        key = (node, c)
        if key in children:
            return children[key]
        s = lmscore[node] + beta
        if use_lm:
            u, v = context(node)
            s += alpha * lm.score(u, v, c)
        parent.append(node); token.append(c); lmscore.append(s)
        children[key] = len(token) - 1
        return len(token) - 1

    for t in range(frames):
        b = float(blank_logp[t])
        ids, lps = top_ids[t], top_logp[t]
        best = max(float(x) for x in lps)
        cands = [] if b >= blank_skip else [(int(i), float(l)) for i, l in zip(ids, lps)
                                            if int(i) != 0 and float(l) >= best + token_floor]
        nxt: dict[int, list[float]] = {}

        def slot(n):
            if n not in nxt:
                nxt[n] = [NEG, NEG]
            return nxt[n]

        for node in sorted(beams):
            pb, pnb = beams[node]
            total = lae(pb, pnb)
            s = slot(node)
            s[0] = lae(s[0], total + b)
            last = token[node] if node else -1
            for c, l in cands:
                if c == last:
                    s[1] = lae(s[1], pnb + l)
                    ch = slot(child(node, c))
                    ch[1] = lae(ch[1], pb + l)
                else:
                    ch = slot(child(node, c))
                    ch[1] = lae(ch[1], total + l)
        ranked = sorted(nxt.items(), key=lambda kv: (-(lae(kv[1][0], kv[1][1]) + lmscore[kv[0]]), kv[0]))
        beams = {n: (v[0], v[1]) for n, v in ranked[:beam]}

    def final(node):
        s = lae(*beams[node]) + lmscore[node]
        if use_lm:
            u, v = context(node)
            s += alpha * lm.score(u, v, EOS)
        return s

    best = max(sorted(beams), key=final)   # first maximum in node order, like the Swift port
    out = []
    while best:
        out.append(token[best])
        best = parent[best]
    return out[::-1]


def greedy(frame_ids, frames: int) -> list[int]:
    out, last = [], 0
    for i in frame_ids[:frames]:
        i = int(i)
        if i and i != last:
            out.append(i)
        last = i
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
