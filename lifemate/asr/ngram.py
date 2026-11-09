"""Round 17, step 1: an in-domain n-gram language model that re-orders the recogniser's N-best list.

The recogniser's own decoder only knows general Vietnamese; the requests of this task repeat a small set of phrasings
(apps, actions, times, amounts). A word n-gram model of the train requests (and of the round-15 TTS texts) scores each
hypothesis, and the hypothesis with the best combined score becomes the 1-best (the others keep their order). This is
N-best rescoring with an external LM (shallow fusion done after decoding), the cheapest form of the LM integration of
Whisper-LM (Interspeech 2025) and of the N-best correction setups of HyPoradise (NeurIPS 2023).

Score of hypothesis k (0 = the recogniser's 1-best):
    - k  +  alpha * log P_lm(words)  +  beta * len(words)  +  gamma * (bigrams shared with the sample's context)
The rank term stands in for the recogniser's score (the transcript cache keeps the text of the N-best, not its
log-probabilities): a hypothesis must beat the ones above it by at least one rank unit. The context is what the
runtime may see: the history (user turns as recognised, assistant replies, tool results) and the user profile.

Words are compared after `canon_words`: lower case, no punctuation, every number read out in words ("4" and "bốn",
"8 giờ kém 15" and "tám giờ kém mười lăm" are the same words). So a hypothesis that differs from the 1-best only in how
a number is written gets the same LM score and never replaces it (the agent reads both the same way), and the corpus
counts both spellings as one.

The LM is an interpolated Kneser-Ney model (Chen & Goodman 1998) with one discount, built at load time from a corpus of
raw sentences (about 1 s for 33k sentences), so no binary model is shipped.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
GROUPS = ["", "nghìn", "triệu", "tỷ"]
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SPLIT = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def _three(n: int, full: bool) -> list[str]:
    """0 < n < 1000; `full`: inside a longer number (so 5 reads "không trăm linh năm")."""
    h, r = divmod(n, 100)
    t, u = divmod(r, 10)
    out = [DIGITS[h], "trăm"] if (h or full) else []
    if t == 0:
        if u:
            out += (["linh"] if out else []) + [DIGITS[u]]
    elif t == 1:
        out += ["mười"] + ([DIGITS[u]] if u else [])
    else:
        out += [DIGITS[t], "mươi"] + ([DIGITS[u]] if u else [])
    return out


def read_integer(digits: str) -> list[str]:
    """The words of a number written in digits. Leading zeros (phone numbers, codes) and numbers of more than 12
    digits are read digit by digit."""
    if len(digits) > 1 and digits[0] == "0" or len(digits) > 12:
        return [DIGITS[int(d)] for d in digits]
    n = int(digits)
    if n == 0:
        return ["không"]
    parts, first = [], True
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        parts += _three(g, full=not first) + ([GROUPS[i]] if GROUPS[i] else [])
        first = False
    return parts


def _read_number(text: str) -> str:
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", text):          # 1.234.000 / 1,234,000
        return " ".join(read_integer(re.sub(r"[.,]", "", text)))
    pieces = re.split(r"[.,]", text)
    if len(pieces) == 2:                                     # 38.2 / 38,5
        return " ".join(read_integer(pieces[0]) + ["phẩy"] + read_integer(pieces[1]))
    return " ".join(w for p in pieces for w in read_integer(p))


def canon_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text or "").lower()
    text = _SPLIT.sub(" ", text.replace("%", " phần trăm "))
    text = _NUMBER.sub(lambda m: " " + _read_number(m.group(0)) + " ", text)
    words = _PUNCT.sub(" ", text).split()
    out = []
    for i, w in enumerate(words):
        prev = out[-1] if out else ""
        if w == "lăm":
            w = "năm"
        elif w == "ngàn":
            w = "nghìn"
        elif w == "lẻ" and prev == "trăm":
            w = "linh"
        elif prev == "mươi" and w in ("mốt", "tư"):
            w = "một" if w == "mốt" else "bốn"
        elif w == "h" and prev in DIGITS + ["mười", "mươi"]:
            w = "giờ"
        out.append(w)
    return out


class KneserNey:
    """Interpolated Kneser-Ney language model of order `order` over words, one discount `discount`."""

    def __init__(self, sentences: list[list[str]], order: int = 4, discount: float = 0.75):
        self.order, self.discount = order, discount
        n = order
        grams = [Counter() for _ in range(n + 1)]
        for s in sentences:
            w = ["<s>"] * (n - 1) + list(s) + ["</s>"]
            for k in range(1, n + 1):
                for i in range(n - k, len(w) - k + 1):
                    grams[k][tuple(w[i:i + k])] += 1
        self.counts = [Counter() for _ in range(n + 1)]
        self.counts[n] = grams[n]
        for k in range(1, n):   # lower orders: continuation counts (how many distinct words precede the gram)
            cont = Counter(g[1:] for g in grams[k + 1])
            for g, v in grams[k].items():
                if g[0] == "<s>":   # a gram at the sentence start has no preceding word: its raw count
                    cont[g] = max(cont[g], v)
            self.counts[k] = cont
        self.context = [dict() for _ in range(n + 1)]   # history -> (total count, distinct next words)
        for k in range(1, n + 1):
            acc: dict = {}
            for g, v in self.counts[k].items():
                tot, distinct = acc.get(g[:-1], (0, 0))
                acc[g[:-1]] = (tot + v, distinct + 1)
            self.context[k] = acc
        self.vocab = len(self.counts[1]) + 1

    def prob(self, history: tuple, word: str) -> float:
        p = 1.0 / self.vocab
        for k in range(1, self.order + 1):
            h = tuple(history[len(history) - (k - 1):]) if k > 1 else ()
            if k > 1 and len(h) < k - 1:
                break
            entry = self.context[k].get(h)
            if not entry:
                continue
            tot, distinct = entry
            c = self.counts[k].get(h + (word,), 0)
            p = max(c - self.discount, 0.0) / tot + self.discount * distinct / tot * p
        return p

    def logprob(self, words: list[str]) -> float:
        n = self.order
        w = ["<s>"] * (n - 1) + list(words) + ["</s>"]
        return sum(math.log(self.prob(tuple(w[i - n + 1:i]), w[i])) for i in range(n - 1, len(w)))


# -- the context of a sample (what the runtime may see) ----------------------------------------------------------------
def _strings(obj, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _strings(v, out)


def context_text(sample: dict, history: dict[int, str] | None = None) -> str:
    """User turns of the history as recognised (`history`: turn index -> 1-best), the assistant's replies, tool call
    arguments and results, and the user profile. Never the reference text of a turn."""
    parts: list[str] = []
    for i, turn in enumerate(sample.get("history") or []):
        if turn.get("role") == "user":
            if history and i in history:
                parts.append(history[i])
        else:
            parts.append(turn.get("text") or "")
            _strings(turn.get("tool_calls") or [], parts)
            _strings(turn.get("tool_results") or [], parts)
    _strings((sample.get("context") or {}).get("user_profile") or {}, parts)
    return " . ".join(p for p in parts if p)


def bigrams(words: list[str]) -> set[tuple[str, str]]:
    return set(zip(words, words[1:]))


# -- rescoring --------------------------------------------------------------------------------------------------------
@dataclass
class RescoreParams:
    alpha: float = 0.3     # weight of the LM log-probability (natural log), in rank units
    beta: float = 0.0      # per word (a positive value favours longer hypotheses)
    gamma: float = 0.0     # per bigram shared with the sample's context
    order: int = 4
    discount: float = 0.75


class Rescorer:
    def __init__(self, sentences: list[str], params: RescoreParams):
        self.params = params
        self.lm = KneserNey([canon_words(s) for s in sentences], params.order, params.discount)

    @classmethod
    def from_files(cls, corpus: str | Path, params: dict | RescoreParams) -> "Rescorer":
        if isinstance(params, dict):
            params = RescoreParams(**{k: v for k, v in params.items() if k in RescoreParams.__dataclass_fields__})
        lines = Path(corpus).read_text(encoding="utf-8").splitlines()
        return cls([x for x in lines if x.strip()], params)

    def scores(self, nbest: list[str], context: str = "") -> list[float]:
        p = self.params
        ctx = bigrams(canon_words(context)) if (p.gamma and context) else set()
        out = []
        for k, text in enumerate(nbest):
            words = canon_words(text)
            s = -k + p.alpha * self.lm.logprob(words) + p.beta * len(words)
            if ctx:
                s += p.gamma * len(bigrams(words) & ctx)
            out.append(s)
        return out

    def best(self, nbest: list[str], context: str = "") -> int:
        if len(nbest) < 2:
            return 0
        s = self.scores(nbest, context)
        return max(range(len(nbest)), key=lambda k: (s[k], -k))

    def rescore(self, nbest: list[str], context: str = "") -> list[str]:
        """The best hypothesis first, the others in their order. Unchanged when the 1-best stays best."""
        b = self.best(nbest, context)
        return list(nbest) if b == 0 else [nbest[b]] + [h for k, h in enumerate(nbest) if k != b]


def load_rescorer(lm: dict) -> Rescorer | None:
    """`asr.lm` of the config: {corpus: path of raw sentences, params: path of a params JSON (scripts/lm_tune.py) or
    inline alpha / beta / gamma / order / discount}. None when no corpus is set."""
    if not lm or not lm.get("corpus"):
        return None
    params = {k: v for k, v in lm.items() if k in RescoreParams.__dataclass_fields__}
    if lm.get("params"):
        params = {**json.loads(Path(lm["params"]).read_text(encoding="utf-8")), **params}
    return Rescorer.from_files(lm["corpus"], params)
