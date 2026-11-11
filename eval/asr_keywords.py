"""Argument-word errors of the recogniser: the ASR measure that tracks the leaderboard (round 24 EDA).

On dev only 11% of the recogniser's word errors fall on words that the gold calls use as argument values, but a
request with such an error fails 71% of the time against 20% for the rest. So an ASR change is judged here by:

    WER     word errors / reference words (final request, 1-best), as eval/asr_groups.py counts them
    AWER    argument words inside an error span / argument words of the reference; an argument word is a reference
            word that also appears in a string argument of the request's gold calls (dates and numbers the calls
            write in another form are not counted, so AWER undercounts them)
    exact   the same for EXACT arguments only: the scorer needs them identical, while a fuzzy argument
            (catalog x-match: fuzzy, the free text a person says) passes with token-F1 > 0.6 and is left out of the
            state hash (zaic_tools canon drops free-text fields). A word in both kinds counts as exact.
    hit     share of requests with at least one error span on an (exact) argument word

per error group (eval/asr_groups.py), per main app (the app of the request's last non-sys call) and, with --scores,
the failure rate of requests with and without an argument-word error. Transcripts come from a finished run of
eval/run_eval.py (--run, its logs) or from a transcript cache (--cache, rows {id, final_nbest}).

    python eval/asr_keywords.py --data /content/data/train --ids eval/splits/train_dev.txt \
        --run runs/round18/r24_dev --scores runs/round18/r24_dev/scores.jsonl --out runs/round24/asr_keywords_dev.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.asr_groups import GROUPS, align, group_of, strings_in, tokens_cased
from lifemate.asr.normalize import normalize
from lifemate.io.catalog import Catalog
from lifemate.io.dataset import Split, read_jsonl


def argument_words(calls: list[dict], fuzzy_of=None) -> set[str]:
    """Normalised words of the string arguments of `calls` (sys.* calls included: an ask names its slot); with
    `fuzzy_of` (tool name -> its fuzzy parameter names), the words of the exact arguments only."""
    texts: list[str] = []
    for call in calls or []:
        fuzzy = fuzzy_of(call["name"]) if fuzzy_of else set()
        strings_in({k: v for k, v in (call.get("arguments") or {}).items() if k not in fuzzy}, texts)
    return {w for t in texts for w in normalize(t).split()}


def main_app(calls: list[dict]) -> str:
    apps = [c["name"].split(".")[0] for c in calls or [] if not c["name"].startswith("sys.")]
    return apps[-1] if apps else "-"


def measure(sample: dict, hyp_text: str, fuzzy_of=None) -> dict:
    """Counts of one request: reference words, word errors, argument words, argument words in an error span (all
    arguments, and exact ones only with `fuzzy_of`), and the word errors per group."""
    cased = tokens_cased(sample.get("audio_text") or "")
    ref = normalize(sample.get("audio_text") or "").split()
    hyp = normalize(hyp_text or "").split()
    calls = (sample.get("label") or {}).get("tool_calls") or []
    args = argument_words(calls)
    exact = argument_words(calls, fuzzy_of) if fuzzy_of else args
    is_arg, is_exact = [w in args for w in ref], [w in exact for w in ref]
    out = {"words": len(ref), "errors": 0, "arg_words": sum(is_arg), "arg_errors": 0, "exact_words": sum(is_exact),
           "exact_errors": 0, "groups": Counter(), "arg_groups": Counter()}
    for span in align(ref, hyp):
        r0, r1, h0, h1 = span
        n = max(r1 - r0, h1 - h0)
        group = group_of(ref, cased, hyp, span)
        out["errors"] += n
        out["groups"][group] += n
        hits = sum(is_arg[r0:r1])
        if hits:
            out["arg_errors"] += hits
        exact_hits = sum(is_exact[r0:r1])
        if exact_hits:
            out["exact_errors"] += exact_hits
            out["arg_groups"][group] += n
    return out


def load_transcripts(run: str | None, cache: str | None) -> dict[str, str]:
    if cache:
        return {str(r["id"]): (r.get("final_nbest") or [""])[0] for r in read_jsonl(cache)}
    out = {}
    for p in sorted((Path(run) / "logs").glob("*.json")):
        log = json.loads(p.read_text(encoding="utf-8"))
        out[str(log.get("id", p.stem))] = ((log.get("transcripts") or {}).get("final_nbest") or [""])[0]
    return out


def report(rows: dict[str, dict], apps: dict[str, str], failed: dict[str, bool] | None) -> str:
    tot = Counter()
    groups, arg_groups = Counter(), Counter()
    per_app = defaultdict(Counter)
    for sid, m in rows.items():
        for k in ("words", "errors", "arg_words", "arg_errors", "exact_words", "exact_errors"):
            tot[k] += m[k]
            per_app[apps[sid]][k] += m[k]
        per_app[apps[sid]]["requests"] += 1
        per_app[apps[sid]]["hit"] += m["exact_errors"] > 0
        groups.update(m["groups"])
        arg_groups.update(m["arg_groups"])
    hit = sum(m["exact_errors"] > 0 for m in rows.values())
    lines = [f"# Argument-word errors ({len(rows)} requests)", "",
             f"WER {tot['errors'] / max(1, tot['words']):.4f} | AWER {tot['arg_errors'] / max(1, tot['arg_words']):.4f} "
             f"({tot['arg_errors']} of {tot['arg_words']} argument words) | exact AWER "
             f"{tot['exact_errors'] / max(1, tot['exact_words']):.4f} ({tot['exact_errors']} of {tot['exact_words']}) | "
             f"requests with an exact-argument-word error {hit} ({hit / max(1, len(rows)):.1%})", "",
             "| group | share of word errors | share of the group's errors on exact argument words |", "|---|---|---|"]
    for g in GROUPS:
        lines.append(f"| {g} | {groups[g] / max(1, tot['errors']):.1%} | {arg_groups[g] / max(1, groups[g]):.1%} |")
    if failed is not None:
        with_err = [sid for sid, m in rows.items() if m["exact_errors"] and sid in failed]
        without = [sid for sid, m in rows.items() if not m["exact_errors"] and sid in failed]
        rate = lambda ids: sum(failed[i] for i in ids) / max(1, len(ids))
        lines += ["", f"failed answers: {rate(with_err):.1%} of the {len(with_err)} requests with an exact-argument-word "
                      f"error, {rate(without):.1%} of the {len(without)} without"]
    lines += ["", "| main app | requests | WER | AWER | exact AWER | with an exact-argument-word error |",
              "|---|---|---|---|---|---|"]
    for app, c in sorted(per_app.items(), key=lambda kv: -kv[1]["requests"]):
        lines.append(f"| {app} | {c['requests']} | {c['errors'] / max(1, c['words']):.3f} | "
                     f"{c['arg_errors'] / max(1, c['arg_words']):.3f} | "
                     f"{c['exact_errors'] / max(1, c['exact_words']):.3f} | {c['hit']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="labelled split folder (train)")
    parser.add_argument("--ids", default=None, help="ids file (default: every request with a transcript)")
    parser.add_argument("--run", default=None, help="a finished eval/run_eval.py run (its logs hold the transcripts)")
    parser.add_argument("--cache", default=None, help="a transcript cache (rows {id, final_nbest})")
    parser.add_argument("--scores", default=None, help="scores.jsonl of the same requests (failure rates)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if bool(args.run) == bool(args.cache):
        parser.error("give --run or --cache")
    split = Split.load(args.data)
    by_id = split.by_id()
    catalog = Catalog.load(split.catalog_path)
    hyps = load_transcripts(args.run, args.cache)
    ids = [x.strip() for x in Path(args.ids).read_text().splitlines() if x.strip()] if args.ids else sorted(hyps)
    ids = [i for i in ids if i in hyps and i in by_id]
    rows = {i: measure(by_id[i], hyps[i], catalog.fuzzy_params) for i in ids}
    apps = {i: main_app((by_id[i].get("label") or {}).get("tool_calls") or []) for i in ids}
    failed = None
    if args.scores:
        failed = {str(r["id"]): float(r["score"]) < 0.999 for r in read_jsonl(args.scores)}
    text = report(rows, apps, failed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
