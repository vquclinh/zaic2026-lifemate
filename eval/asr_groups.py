"""ASR step 0: where the recogniser's errors are, and how many leaderboard points each kind of error costs.

Inputs are two finished runs of eval/run_eval.py on the same ids: one with the real recogniser (`--asr-run`, its
logs hold the transcripts it used) and one with the reference transcripts (`--gold-run`, asr.kind=gold). A request
whose gold score is higher than its ASR score "gains" from a perfect transcript; the sum of the gains is the
ceiling of any ASR work. Every word error of the final request is put in one group, and each gaining request is
listed with its groups, so the ceiling is split by group:

    number   digits or number words (một ... chín, mười, mươi, lăm, trăm, nghìn, triệu, rưỡi ...)
    time     words of times and dates (giờ, phút, sáng, chiều, ngày, tháng, thứ, mai, tuần ...)
    name     a word written with a capital in the reference (not the first word): people, places, brands
    latin    a name of ASCII letters that is not a Vietnamese syllable shape (brands, English words)
    tone     the hypothesis equals the reference once tone marks are removed
    other    everything else

It also reports, per group, how often the right words are in the N-best (rescoring or GER can reach them; if not,
only acoustic training can), how often a misheard name is among the strings the phone returned in that request's
tool results (the ceiling of correcting names with on-device data), and the WER of requests that use central
dialect words (rứa, mô, ni, răng, chừ ...) against the rest.

    python eval/asr_groups.py --data /content/data/train --asr-run runs/round15/dev_asr --gold-run runs/round15/dev_gold \
        --out runs/round15/asr_groups_dev.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr.normalize import normalize
from lifemate.io.dataset import Split, read_jsonl


def _words(text: str) -> set[str]:
    return set(text.split())


NUMBER = _words("không một mốt hai ba bốn tư năm lăm nhăm sáu bảy bẩy tám chín mười mươi trăm nghìn ngàn triệu tỷ tỉ "
             "linh lẻ rưỡi chục nửa phẩy")
TIME = _words("giờ tiếng phút giây sáng trưa chiều tối đêm khuya ngày tháng thứ tuần mai mốt nay qua hôm sớm muộn trễ "
           "chủ nhật kém đúng")
DIALECT = _words("rứa mô ni răng chừ tê nớ nì ri hỉ hè chi bây ui")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_VI_SYLLABLE = re.compile(r"^(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?[aeiouy]{1,3}(?:ng|nh|ch|[cmnpt])?$")
GROUPS = ("number", "time", "name", "latin", "tone", "other")


def tokens_cased(text: str) -> list[str]:
    """The words of `normalize(text)` with their case kept (same split, same count)."""
    return " ".join(_PUNCT.sub(" ", unicodedata.normalize("NFC", text or "")).split()).split()


def strip_tones(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D")


def is_number(word: str) -> bool:
    return word in NUMBER or any(ch.isdigit() for ch in word)


def is_latin(cased: str) -> bool:
    w = cased.lower()
    return w.isascii() and w.isalpha() and (bool(re.search(r"[fjwz]", w)) or not _VI_SYLLABLE.match(w))


def align(ref: list[str], hyp: list[str]) -> list[tuple[int, int, int, int]]:
    """Error spans (ref_start, ref_end, hyp_start, hyp_end) of a minimal word alignment; adjacent errors merged."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and d[i][j] == d[i - 1][j - 1]:
            ops.append(("ok", i - 1, j - 1)); i, j = i - 1, j - 1
        elif i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + 1:
            ops.append(("sub", i - 1, j - 1)); i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", i - 1, j)); i -= 1
        else:
            ops.append(("ins", i, j - 1)); j -= 1
    ops.reverse()
    spans, cur = [], None
    for op, a, b in ops:
        if op == "ok":
            if cur:
                spans.append(tuple(cur)); cur = None
            continue
        r0, r1 = (a, a + 1) if op in ("sub", "del") else (a, a)
        h0, h1 = (b, b + 1) if op in ("sub", "ins") else (b, b)
        if cur is None:
            cur = [r0, r1, h0, h1]
        else:
            cur[1], cur[3] = max(cur[1], r1), max(cur[3], h1)
    if cur:
        spans.append(tuple(cur))
    return spans


def group_of(ref: list[str], cased: list[str], hyp: list[str], span) -> str:
    r0, r1, h0, h1 = span
    rw, hw = ref[r0:r1], hyp[h0:h1]
    words = rw + hw
    if any(is_number(w) for w in words):
        return "number"
    if any(w in TIME for w in words):
        return "time"
    caps = [c for k, c in enumerate(cased[r0:r1], start=r0) if k > 0 and c[:1].isupper()]
    if caps:
        return "latin" if any(is_latin(c) for c in caps) else "name"
    if rw and hw and [strip_tones(w) for w in rw] == [strip_tones(w) for w in hw]:
        return "tone"
    return "other"


def strings_in(obj, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            strings_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            strings_in(v, out)


def load_run(run: Path) -> tuple[dict[str, float], dict[str, dict]]:
    scores = {str(r["id"]): float(r["score"]) for r in read_jsonl(run / "scores.jsonl")}
    logs = {}
    for p in sorted((run / "logs").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        logs[str(d.get("id", p.stem))] = d
    return scores, logs


def word_errors(ref: list[str], hyp: list[str]) -> int:
    return sum(max(r1 - r0, h1 - h0) for r0, r1, h0, h1 in align(ref, hyp))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--asr-run", required=True)
    parser.add_argument("--gold-run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--show", type=int, default=40, help="gaining requests listed with their words")
    args = parser.parse_args()

    split = Split.load(args.data)
    by_id = split.by_id()
    a_scores, a_logs = load_run(Path(args.asr_run))
    g_scores, _ = load_run(Path(args.gold_run))
    ids = [i for i in a_scores if i in g_scores and i in a_logs]

    totals = Counter()            # word errors per group (final request, 1-best)
    spans_n = Counter()           # error spans per group
    in_nbest = Counter()          # spans whose reference words appear in some N-best hypothesis
    on_device = Counter()         # name/latin spans whose reference words are in this request's tool results
    gain_groups = defaultdict(list)   # group -> [(id, gain)]
    sole_gain = Counter()
    rows, words_total, err_total, oracle_err, hist_err, hist_words = [], 0, 0, 0, 0, 0
    dia = {"dialect": [0, 0], "rest": [0, 0]}
    for sid in ids:
        sample = by_id[sid]
        log = a_logs[sid]
        tr = log.get("transcripts") or {}
        nbest = tr.get("final_nbest") or [""]
        cased = tokens_cased(sample.get("audio_text") or "")
        ref = normalize(sample.get("audio_text") or "").split()
        hyps = [normalize(h).split() for h in nbest]
        hyp = hyps[0]
        spans = align(ref, hyp)
        errs = sum(max(r1 - r0, h1 - h0) for r0, r1, h0, h1 in spans)
        words_total += len(ref); err_total += errs
        oracle_err += min(word_errors(ref, h) for h in hyps)
        key = "dialect" if DIALECT & set(ref) else "rest"
        dia[key][0] += errs; dia[key][1] += len(ref)
        for i, turn in enumerate(sample.get("history") or []):
            if turn.get("role") == "user" and turn.get("audio_text") is not None:
                h = (tr.get("history") or {}).get(str(i), "")
                hr = normalize(turn["audio_text"]).split()
                hist_err += word_errors(hr, normalize(h if isinstance(h, str) else (h or [""])[0]).split())
                hist_words += len(hr)
        texts: list[str] = []
        for s in (log.get("trace") or {}).get("steps", []):
            strings_in(s.get("result"), texts)
        device = " " + " ".join(normalize(t) for t in texts) + " "
        groups = []
        for sp in spans:
            g = group_of(ref, cased, hyp, sp)
            r0, r1, h0, h1 = sp
            groups.append(g)
            spans_n[g] += 1
            totals[g] += max(r1 - r0, h1 - h0)
            want = " ".join(ref[r0:r1])
            window = " ".join(ref[max(0, r0 - 1):r1 + 1])  # with one neighbour on each side, so "hai" alone does not count
            if want and any(f" {window} " in f" {' '.join(h)} " for h in hyps[1:]):
                in_nbest[g] += 1
            if g in ("name", "latin") and want and f" {want} " in device:
                on_device[g] += 1
        gain = g_scores[sid] - a_scores[sid]
        uniq = sorted(set(groups))
        if gain > 1e-9:
            for g in uniq:
                gain_groups[g].append((sid, gain))
            if len(uniq) == 1:
                sole_gain[uniq[0]] += gain
        rows.append({"id": sid, "gain": round(gain, 3), "asr": a_scores[sid], "gold": g_scores[sid], "groups": uniq,
                     "errors": errs, "ref": sample.get("audio_text"), "hyp": nbest[0]})

    n = len(ids)
    gains = [r for r in rows if r["gain"] > 1e-9]
    losses = [r for r in rows if r["gain"] < -1e-9]
    wer = err_total / max(1, words_total)
    oracle = oracle_err / max(1, words_total)
    hist = hist_err / max(1, hist_words)
    ceiling = sum(r["gain"] for r in rows) / max(1, n) * 100
    gold_mean = sum(g_scores[i] for i in ids) / max(1, n)
    asr_mean = sum(a_scores[i] for i in ids) / max(1, n)
    up = sum(r["gain"] for r in gains) / max(1, n) * 100
    down = sum(r["gain"] for r in losses) / max(1, n) * 100
    dia_wer = dia["dialect"][0] / max(1, dia["dialect"][1])
    rest_wer = dia["rest"][0] / max(1, dia["rest"][1])
    header = ("| group | word errors | share | spans | right words in N-best 2+ | names in tool results "
              "| gaining requests | their gain (points) | gain where it is the only group |")
    out = [
        f"# ASR error groups: {Path(args.asr_run).name} vs {Path(args.gold_run).name} ({n} requests)\n",
        f"- final request WER (1-best): {wer:.4f}; N-best oracle WER: {oracle:.4f}; history turns WER: {hist:.4f}",
        f"- perfect-transcript ceiling: {ceiling:+.2f} points (gold run {gold_mean:.4f} vs ASR run {asr_mean:.4f}); "
        + f"{len(gains)} requests gain {up:+.2f}, {len(losses)} lose {down:+.2f} (losses = run-to-run drift or luck)",
        "- gaining requests with no word error in the final request (history errors or drift): "
        + str(sum(1 for r in gains if not r["groups"])),
        f"- dialect-word requests: WER {dia_wer:.4f} ({dia['dialect'][1]} words) vs rest {rest_wer:.4f}\n",
        header,
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for g in GROUPS:
        gg = gain_groups.get(g, [])
        out.append(f"| {g} | {totals[g]} | {totals[g] / max(1, err_total):.0%} | {spans_n[g]} | {in_nbest[g]} | "
                   f"{on_device[g] if g in ('name', 'latin') else '-'} | {len(gg)} | "
                   f"{sum(x for _, x in gg) / max(1, n) * 100:+.2f} | {sole_gain[g] / max(1, n) * 100:+.2f} |")
    out.append(f"\n## Gaining requests (top {args.show} by gain)\n")
    for r in sorted(gains, key=lambda r: -r["gain"])[:args.show]:
        out.append(f"- {r['id']} {r['asr']:.2f} -> {r['gold']:.2f} {r['groups']}\n  - ref: {r['ref']}\n  - asr: {r['hyp']}")
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                    encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
