"""Recognition noise for requests that have no recording (synthetic data, step D).

At inference the model reads the recogniser's N-best, not the reference text, so scenario requests trained on clean
text would be easier than the real thing. `ErrorModel` learns how the recogniser actually errs from (reference,
N-best) pairs of train_fit (the cross-fitted cache, so these are errors on audio the recogniser never trained on):

- chunk confusions: aligned runs of wrong words, e.g. "zalo" -> "da lô", "sếp dũng" -> "sép dũng", "7" -> "bảy";
- how often each word is misrecognised (smoothed towards the corpus rate), so names and loanwords get errors more
  often than function words;
- for words never seen in train, the shape of errors on rare words: same letters with another tone or diacritic,
  a split or a deletion;
- the N-best shape: how often lower ranks exist and how far they are from the 1-best;
- the output style (casing, punctuation).

`ErrorModel.nbest(text, rng, k)` then writes k distinct hypotheses for a new reference text. `check` measures how
close the synthetic errors are to the real ones on held-out train_fit samples (WER, oracle WER, N-best length).
"""
from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..asr.normalize import corpus_rates, normalize, oracle_rates

WORD = re.compile(r"\w+", re.UNICODE)
TONES = ["", "́", "̀", "̉", "̃", "̣"]  # ngang, sắc, huyền, hỏi, ngã, nặng
MAX_CHUNK = 3


def align(ref: list[str], hyp: list[str]) -> list[tuple[list[str], list[str]]]:
    """Levenshtein alignment as runs: [(ref words, hyp words)], equal runs have ref == hyp."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops = []
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append((ref[i - 1], None))
            i -= 1
        else:
            ops.append((None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    runs: list[tuple[list[str], list[str]]] = []
    for r, h in ops:
        same = r is not None and r == h
        if runs and (runs[-1][0] == runs[-1][1]) == same and not same:
            runs[-1][0].extend([r] if r else [])
            runs[-1][1].extend([h] if h else [])
        else:
            runs.append(([r] if r else [], [h] if h else []))
    return runs


def strip_tone(word: str) -> tuple[str, int, str]:
    """(word without its tone mark, position of the toned letter, the mark)."""
    nfd = unicodedata.normalize("NFD", word)
    for i, c in enumerate(nfd):
        if c in TONES[1:]:
            return unicodedata.normalize("NFC", nfd[:i] + nfd[i + 1:]), i, c
    return word, -1, ""


MODIFIED = "ăâêôơư"
VOWELS = "aeiouyăâêôơư"


def tone_position(base: str) -> int:
    """Index (in the NFC toneless syllable) of the letter that carries the tone, by the usual spelling rules."""
    low = base.lower()
    start = 2 if low[:2] in ("qu", "gi") and len(low) > 2 and low[2] in VOWELS else 0
    idx = [i for i in range(start, len(low)) if low[i] in VOWELS]
    if not idx:
        idx = [i for i in range(len(low)) if low[i] in VOWELS]
        if not idx:
            return -1
    run = [idx[0]]
    for i in idx[1:]:
        if i == run[-1] + 1:
            run.append(i)
    modified = [i for i in run if low[i] in MODIFIED]
    if modified:
        return modified[-1]  # ươ -> ơ, uâ -> â
    if len(run) == 1:
        return run[0]
    closed = run[-1] + 1 < len(low)
    if closed or len(run) == 3 or low[run[0]:run[0] + 2] in ("oa", "oe", "uy"):
        return run[1]
    return run[0]


def retone(word: str, rng: random.Random) -> str:
    """The same syllable with another tone (the commonest recognition error on Vietnamese words)."""
    base, _, old = strip_tone(word)
    pos = tone_position(base)
    if pos < 0:
        return word
    new = rng.choice([t for t in TONES if t != old])
    nfd = unicodedata.normalize("NFD", base[pos]) + new
    return base[:pos] + unicodedata.normalize("NFC", nfd) + base[pos + 1:]


def undiacritic(word: str) -> str:
    t = unicodedata.normalize("NFD", word).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in t if not unicodedata.combining(c))


@dataclass
class ErrorModel:
    chunks: dict = field(default_factory=lambda: defaultdict(Counter))  # first ref word -> Counter((ref chunk, hyp chunk))
    seen: Counter = field(default_factory=Counter)  # ref word -> occurrences
    wrong: Counter = field(default_factory=Counter)  # ref word -> times inside a wrong run
    words: int = 0
    errors: int = 0
    insertions: Counter = field(default_factory=Counter)  # words the recogniser adds with an empty ref side
    rare_ops: Counter = field(default_factory=Counter)  # shape of errors on rare words: retone, undiacritic, split, delete, other
    nbest_len: Counter = field(default_factory=Counter)
    rank_edits: dict = field(default_factory=lambda: defaultdict(list))  # rank -> word edits from the 1-best
    cased: float = 0.0
    punct: float = 0.0
    smoothing: float = 4.0
    scale: float = 1.0

    # -- learning -------------------------------------------------------------------------------------
    def fit(self, pairs: list[tuple[str, list[str]]], nbest_stats: bool = True) -> "ErrorModel":
        """`nbest_stats=False` for history turns (1-best only): they add word errors, not N-best or style."""
        cased = punct = hyps = 0
        for ref_text, nbest in pairs:
            nbest = [h for h in nbest if h is not None] or [""]
            ref = normalize(ref_text).split()
            if not ref:
                continue
            if nbest_stats:
                self.nbest_len[len(nbest)] += 1
            for h in nbest[:1] if nbest_stats else []:
                hyps += 1
                cased += h != h.lower()
                punct += bool(re.search(r"[.,?!]", h))
            top = normalize(nbest[0]).split()
            self.words += len(ref)
            for w in ref:
                self.seen[w] += 1
            for r, h in align(ref, top):
                if r == h:
                    continue
                self.errors += max(len(r), len(h))
                if not r:
                    self.insertions[" ".join(h)] += 1
                    continue
                for w in r:
                    self.wrong[w] += 1
                if len(r) <= MAX_CHUNK:
                    self.chunks[r[0]][(tuple(r), tuple(h))] += 1
                if len(r) == 1:
                    self.rare_ops[self._shape(r[0], h)] += 1
            for rank, h in enumerate(nbest[1:], 2):
                hw = normalize(h).split()
                self.rank_edits[rank].append(sum(max(len(a), len(b)) for a, b in align(top, hw) if a != b))
        if hyps:
            self.cased = cased / hyps
            self.punct = punct / hyps
        return self

    @staticmethod
    def _shape(r: str, h: list[str]) -> str:
        if not h:
            return "delete"
        if len(h) == 1 and strip_tone(h[0])[0] == strip_tone(r)[0]:
            return "retone"
        if len(h) == 1 and undiacritic(h[0]) == undiacritic(r):
            return "undiacritic"
        if len(h) > 1 and "".join(h) == r:
            return "split"
        return "other"

    @property
    def rate(self) -> float:
        return self.errors / max(1, self.words)

    def p_wrong(self, word: str) -> float:
        k = self.smoothing
        return min(0.9, self.scale * (self.wrong[word] + k * self.rate) / (self.seen[word] + k))

    # -- writing ----------------------------------------------------------------------------------------
    def corrupt(self, text: str, rng: random.Random, scale: float = 1.0) -> str:
        surface = WORD.findall(unicodedata.normalize("NFC", text or ""))
        words = [w.lower() for w in surface]
        out: list[str] = []
        i = 0
        while i < len(words):
            w = words[i]
            if rng.random() < self.p_wrong(w) * scale:
                options = [(r, h, c) for (r, h), c in self.chunks.get(w, {}).items() if tuple(words[i:i + len(r)]) == r]
                if options and rng.random() < 0.9:
                    r, h, _ = rng.choices(options, [c for *_, c in options])[0]
                    out.extend(h)
                    i += len(r)
                    continue
                out.extend(self._rare(w, rng))
            else:
                out.append(surface[i] if self.cased >= 0.5 else w)
            i += 1
            if self.insertions and rng.random() < self.scale * scale * sum(self.insertions.values()) / max(1, self.words):
                out.append(rng.choices(list(self.insertions), list(self.insertions.values()))[0])
        hyp = " ".join(out)
        if self.cased >= 0.5 and hyp:
            hyp = hyp[0].upper() + hyp[1:]
        if self.punct >= 0.5 and hyp:
            hyp += "?" if text.rstrip().endswith("?") else "."
        return hyp

    def _rare(self, word: str, rng: random.Random) -> list[str]:
        ops = self.rare_ops or Counter({"retone": 1})
        op = rng.choices(list(ops), list(ops.values()))[0]
        if op == "delete":
            return []
        if op == "undiacritic":
            return [undiacritic(word)]
        if op == "split" and len(word) > 4:
            k = rng.randint(2, len(word) - 2)
            return [word[:k], word[k:]]
        return [retone(word, rng)]

    def nbest(self, text: str, rng: random.Random, k: int = 3) -> list[str]:
        """k distinct hypotheses at most (as many as the real N-best has, by its length distribution)."""
        n = rng.choices(list(self.nbest_len), list(self.nbest_len.values()))[0] if self.nbest_len else k
        n = max(1, min(k, n))
        out = [self.corrupt(text, rng)]
        tries = 0
        while len(out) < n and tries < 12:
            tries += 1
            h = self.corrupt(text, rng, scale=1.0 + 0.25 * tries)
            if h not in out:
                out.append(h)
        return out


def check(model: ErrorModel, pairs: list[tuple[str, list[str]]], rng: random.Random, k: int = 3) -> dict:
    """Real recogniser vs synthetic noise on held-out (reference, N-best) pairs."""
    synth = [(ref, model.nbest(ref, rng, k)) for ref, _ in pairs]
    real1 = corpus_rates([(r, (h or [""])[0]) for r, h in pairs])
    syn1 = corpus_rates([(r, h[0]) for r, h in synth])
    return {"real_wer": round(real1["wer"], 4), "synthetic_wer": round(syn1["wer"], 4),
            "real_oracle_wer": round(oracle_rates([(r, h[:k]) for r, h in pairs])["wer"], 4),
            "synthetic_oracle_wer": round(oracle_rates(synth)["wer"], 4),
            "real_nbest": round(sum(len(h[:k]) for _, h in pairs) / max(1, len(pairs)), 2),
            "synthetic_nbest": round(sum(len(h) for _, h in synth) / max(1, len(synth)), 2)}


def calibrate(model: ErrorModel, pairs: list[tuple[str, list[str]]], seed: int = 0, k: int = 3) -> dict:
    """Set `scale` so the synthetic 1-best WER on held-out pairs matches the real one (bisection)."""
    lo, hi = 0.2, 3.0
    for _ in range(10):
        model.scale = (lo + hi) / 2
        stats = check(model, pairs, random.Random(seed), k)
        if stats["synthetic_wer"] < stats["real_wer"]:
            lo = model.scale
        else:
            hi = model.scale
    return dict(check(model, pairs, random.Random(seed), k), scale=round(model.scale, 3))
