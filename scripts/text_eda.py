"""Text and label features of a set of requests, and an added set compared with the real one (round 25 EDA).

Added requests (templates, LLM-written text, pseudo-labelled ones) should look like the real requests they stand in
for before a model is trained on them: same length, same number of apps and calls per request, same share of
references to earlier things, self-corrections and asks. The audio counterpart is scripts/audio_eda.py.

    python scripts/text_eda.py --real runs/submission/public_asr_cache.jsonl \
        --real-calls runs/submission/public_r22_rules13.jsonl --only-apps stocks grocery parking \
        --new runs/sft/scen_public2.jsonl --catalog /content/data/public_test/public_test_tools_catalog.json \
        --out runs/round25/text_public_apps.md

A set is one or more .jsonl files of any of these rows:
  split rows        {"audio_text", "label": {"tool_calls"}, "history"}             (train.jsonl, a synthetic split)
  transcript cache  {"id", "final_nbest"} with the calls in --real-calls / --new-calls {"id", "tool_calls"}
  SFT trajectories  {"messages", "calls", "transcripts"}: the request is read back from the prompt; with reference
                    and recognised copies of one sample, the reference copy is used
--only-apps keeps the requests of the REAL set whose calls use one of these apps (the added set is taken whole).
The report holds counts and percentiles only, no request text. Numeric features: p10/p50/p90 (mean) and the
Kolmogorov-Smirnov distance (0 = same distribution, 1 = disjoint); above --flag (default 0.2) it is marked. Coverage
(needs scikit-learn): character n-gram TF-IDF similarity of every real request to its nearest added one.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audio_eda import ks

from eval.asr_groups import TIME, is_number, tokens_cased
from lifemate.asr.normalize import normalize

CONDITION = re.compile(r"\b(nếu|trường hợp|khi nào|hễ|miễn là|còn không|không thì|nếu không)\b")
CORRECTION = re.compile(r"\b(à thôi|à không|à mà thôi|nhầm|lộn|ý là|ý tôi là|ý em là|ý anh là|khoan|quên)\b")
FILLER = re.compile(r"\b(ờ|ừm|ừ|ờm|à|ơ|ê|ủa|thì là|kiểu|kiểu như)\b")
SEQUENCE = re.compile(r"\b(rồi|sau đó|xong|đồng thời|tiện thể|luôn|và|với cả|cũng)\b")
REFERENCE = re.compile(r"\b(đó|ấy|này|kia|vừa rồi|lúc nãy|hồi nãy|như cũ|như trước|lần trước)\b")
NUMERIC = ("words", "clauses", "sequence", "numbers", "times", "capitals", "calls", "reads", "writes", "apps")
MARKERS = ("condition", "correction", "filler", "reference", "history", "ask", "two_apps")
FINAL, HISTORY, NBEST = "# Final request\n", "# History (oldest first)\n", "(speech recognition hypotheses"


def text_features(text: str) -> dict:
    low = normalize(text)
    words = low.split()
    return {"words": len(words), "clauses": 1 + len(re.findall(r"[,;.]\s", text.strip())),
            "sequence": len(SEQUENCE.findall(low)), "numbers": sum(is_number(w) for w in words),
            "times": sum(w in TIME for w in words), "capitals": sum(1 for w in tokens_cased(text)[1:] if w[:1].isupper()),
            "condition": int(bool(CONDITION.search(low))), "correction": int(bool(CORRECTION.search(low))),
            "filler": int(bool(FILLER.search(low))), "reference": int(bool(REFERENCE.search(low)))}


def label_features(calls: list[dict], kinds: dict[str, str]) -> dict:
    names = [c.get("name", "") for c in calls]
    real = [n for n in names if not n.startswith("sys.")]
    apps = sorted({n.split(".")[0] for n in real})
    ask = int(any(n.startswith("sys.ask") for n in names))
    writes = sum(kinds.get(n) == "write" for n in real)
    if not names:
        shape = "no call"
    elif ask:
        shape = "calls then ask" if real else "ask only"
    elif len(apps) >= 2:
        shape = "2 apps" if len(apps) == 2 else "3+ apps"
    elif writes == 0:
        shape = "reads only"
    else:
        shape = "1 write" if len(real) == 1 else "several calls, 1 app"
    return {"calls": len(real), "reads": sum(kinds.get(n) == "read" for n in real), "writes": writes,
            "apps": len(apps), "app_names": apps, "ask": ask, "two_apps": int(len(apps) >= 2), "shape": shape}


def request_of_prompt(messages: list[dict]) -> tuple[str, bool] | None:
    """(final request, has history) read back from the user message of an SFT trajectory."""
    user = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
    if FINAL not in user:
        return None
    request = user.rsplit(FINAL, 1)[1].strip()
    if request.startswith(NBEST):
        first = [x for x in request.splitlines()[1:] if x.strip()]
        request = re.sub(r"^1\.\s*", "", first[0]) if first else ""
    history = user.split(HISTORY, 1)[1].split("\n\n", 1)[0] if HISTORY in user else ""
    return request, bool(history.strip()) and "(no earlier turns)" not in history


def load_set(files: list[str], calls_file: str | None, kinds: dict[str, str]) -> list[dict]:
    """One feature row per request of the files (see the module text for the row kinds)."""
    calls_of = {}
    if calls_file:
        lines = Path(calls_file).read_text(encoding="utf-8").splitlines()
        calls_of = {r["id"]: r.get("tool_calls") or [] for r in map(json.loads, filter(str.strip, lines))}
    rows: dict[str, dict] = {}
    for n, path in enumerate(files):
        for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            key = f"{n}:{r.get('id', i)}"
            if "messages" in r:
                got = request_of_prompt(r["messages"])
                if got is None or (key in rows and r.get("transcripts") != "reference"):
                    continue
                text, history, calls = got[0], got[1], r.get("calls") or []
            elif "final_nbest" in r:
                text, calls = (r.get("final_nbest") or [""])[0], calls_of.get(r.get("id"), [])
                history = bool(r.get("history"))
            else:
                text, calls = r.get("audio_text") or "", (r.get("label") or {}).get("tool_calls") or []
                history = bool(r.get("history"))
            rows[key] = {"text": text, "history": int(history), **text_features(text), **label_features(calls, kinds)}
    return list(rows.values())


def coverage(real: list[dict], new: list[dict], sample: int = 800) -> list[str]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        return ["(coverage skipped: scikit-learn is not installed)"]
    a, b = [normalize(r["text"]) for r in real], [normalize(r["text"]) for r in new]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(a + b)
    A, B = vec.transform(a), vec.transform(b)
    near = (A @ B.T).max(axis=1).toarray().ravel()
    part = B[:sample]
    own = (part @ B.T).toarray()
    own[np.arange(part.shape[0]), np.arange(part.shape[0])] = 0
    among = (A @ A.T).toarray()  # the yardstick: how close real requests are to each other
    np.fill_diagonal(among, 0)
    row = lambda name, v: (f"| {name} | {' / '.join(f'{x:.2f}' for x in np.percentile(v, [10, 50, 90]))} | "
                           f"{np.mean(v >= 0.65):.1%} | {np.mean(v < 0.5):.1%} |")
    return ["| nearest-request similarity | p10 / p50 / p90 | share >= 0.65 | share < 0.5 |", "|---|---|---|---|",
            row("a real request to its nearest added one", near),
            row("a real request to its nearest other real one (the yardstick)", among.max(axis=1)),
            row(f"an added request to its nearest other added one (first {part.shape[0]})", own.max(axis=1))]


def compare(real: list[dict], new: list[dict], flag: float = 0.2) -> str:
    pct = lambda v: " / ".join(f"{x:.3g}" for x in np.percentile(v, [10, 50, 90])) + f" ({np.mean(v):.3g})"
    out = [f"real requests: {len(real)} · added requests: {len(new)}", "",
           "| feature | real p10 / p50 / p90 (mean) | added | KS | |", "|---|---|---|---|---|"]
    for k in NUMERIC:
        a, b = np.array([r[k] for r in real], float), np.array([r[k] for r in new], float)
        d = ks(a, b)
        out.append(f"| {k} | {pct(a)} | {pct(b)} | {d:.2f} | {'DIFFERENT' if d > flag else ''} |")
    out += ["", "| share of requests | real | added | |", "|---|---|---|---|"]
    for k in MARKERS:
        a, b = float(np.mean([r[k] for r in real])), float(np.mean([r[k] for r in new]))
        out.append(f"| {k} | {a:.1%} | {b:.1%} | {'DIFFERENT' if abs(a - b) > flag / 2 else ''} |")
    shapes = lambda rows: Counter(r["shape"] for r in rows)
    sa, sb = shapes(real), shapes(new)
    out += ["", "| answer shape | real | added |", "|---|---|---|"]
    out += [f"| {k} | {sa[k] / len(real):.1%} | {sb[k] / len(new):.1%} |" for k in sorted(set(sa) | set(sb), key=lambda k: -sa[k])]
    return "\n".join(out + [""] + coverage(real, new)) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="+", required=True)
    ap.add_argument("--real-calls", default=None, help="answers {id, tool_calls} for a transcript cache")
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--new-calls", default=None)
    ap.add_argument("--catalog", nargs="*", default=[], help="tool catalogs (read / write kind of each tool)")
    ap.add_argument("--only-apps", nargs="*", default=None, help="real requests whose calls use one of these apps")
    ap.add_argument("--flag", type=float, default=0.2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    kinds = {t["name"]: t.get("kind", "") for path in args.catalog
             for a in json.loads(Path(path).read_text(encoding="utf-8"))["apps"] for t in a["tools"]}
    real, new = load_set(args.real, args.real_calls, kinds), load_set(args.new, args.new_calls, kinds)
    if args.only_apps:
        real = [r for r in real if set(r["app_names"]) & set(args.only_apps)]
    assert real and new, f"empty set: real {len(real)}, added {len(new)}"
    text = compare(real, new, args.flag)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
