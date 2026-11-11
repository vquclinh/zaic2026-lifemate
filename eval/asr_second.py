"""Round 23, step 0 of a second recogniser: does it hear right what PhoWhisper hears wrong?

Two transcript caches of the same ids (eval/cache_asr.py): the system's PhoWhisper N-best (`--base`) and the second
recogniser's 1-best (`--second`, e.g. gipformer). Only the final request is compared (the agent sees the N-best of the
final request only). Two normalisations: `plain` (lower case, no punctuation) and `spoken` (digits, times, dates,
percentages read out as words first, number words in one form), because gipformer writes numbers as words while the
references often use digits.

The report has
- word error rates: PhoWhisper 1-best, its N-best oracle, the second 1-best, the oracle of the N-best plus the second
  hypothesis, and the oracle when the second hypothesis takes slot `--slot` (the prompt keeps its size);
- requests: how many are heard exactly right by some PhoWhisper hypothesis, by the second only, by both;
- error spans of the PhoWhisper 1-best (spoken words) by group (eval/asr_groups.py): whether the right words (with one neighbour
  each side) are in PhoWhisper's other hypotheses, in the second one, only in the second one, or nowhere.
The gate line passes when the second recogniser alone recovers at least `--gate-spans` of the error spans and the slot
oracle WER is at most `--gate-oracle` times PhoWhisper's own oracle. With `--merged` it also writes the cache with the
second hypothesis in slot `--slot` (history turns unchanged), for the agent run of step 2.

    python eval/asr_second.py --data /content/data/train --ids eval/splits/train_dev.txt \
        --base runs/round18/asr_base_dev.jsonl --second runs/round23/asr_gip_dev.jsonl \
        --out runs/round23/second_dev.md --merged runs/round23/asr_merged_dev.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.asr_groups import (
    GROUPS,
    align,
    group_of,
    tokens_cased,
    word_errors,
)
from lifemate.asr.normalize import normalize
from lifemate.io.dataset import Split, read_jsonl, write_jsonl
from lifemate.synth.tts_text import speakable

# number words with several spoken forms -> one form (applied to both sides)
_CANON = {"tư": "bốn", "mốt": "một", "lăm": "năm", "nhăm": "năm", "ngàn": "nghìn", "lẻ": "linh", "bẩy": "bảy",
          "tỉ": "tỷ"}
_HAS_DIGIT = re.compile(r"\d")


def plain(text: str) -> list[str]:
    return normalize(text).split()


def spoken_text(text: str) -> str:
    text = text or ""
    return speakable(text, rng=random.Random(0)) if _HAS_DIGIT.search(text) else text


def spoken(text: str) -> list[str]:
    return [_CANON.get(w, w) for w in normalize(spoken_text(text)).split()]


def final_nbest(row: dict | None) -> list[str]:
    return [h for h in ((row or {}).get("final_nbest") or []) if h] or [""]


def slot_list(base: list[str], second: str, slot: int) -> list[str]:
    """`base` with `second` in position `slot` (1-based): the hypotheses after it are dropped, so the list keeps the
    size the agent was trained on. Nothing changes when `second` is empty or already in the list (same normalised
    words)."""
    if not second or any(plain(h) == plain(second) for h in base):
        return list(base)
    k = max(1, min(slot, len(base) + 1))
    return base[:k - 1] + [second]


def covered(ref: list[str], span, hyps: list[list[str]]) -> bool:
    """The reference words of an error span, with one neighbour on each side, appear in one of `hyps`."""
    r0, r1 = span[0], span[1]
    window = " ".join(ref[max(0, r0 - 1):r1 + 1])
    return bool(" ".join(ref[r0:r1])) and any(f" {window} " in f" {' '.join(h)} " for h in hyps)


def compare(samples: list[dict], base: dict, second: dict, slot: int) -> dict:
    out = {"n": 0, "words": {"plain": 0, "spoken": 0}, "errors": {}, "requests": Counter(), "spans": Counter(),
           "by_group": {g: Counter() for g in GROUPS}, "ids_new_exact": [], "ids_lost_exact": []}
    for key in ("top1", "oracle", "second", "oracle_plus", "oracle_slot"):
        out["errors"][key] = {"plain": 0, "spoken": 0}
    for s in samples:
        sid = s["id"]
        if sid not in base or sid not in second:
            continue
        out["n"] += 1
        ref_text = s.get("audio_text") or ""
        nb = final_nbest(base[sid])
        sec = final_nbest(second[sid])[0]
        merged = slot_list(nb, sec, slot)
        for name, norm in (("plain", plain), ("spoken", spoken)):
            ref = norm(ref_text)
            out["words"][name] += len(ref)
            errs = [word_errors(ref, norm(h)) for h in nb]
            sec_err = word_errors(ref, norm(sec))
            e = out["errors"]
            e["top1"][name] += errs[0]
            e["oracle"][name] += min(errs)
            e["second"][name] += sec_err
            e["oracle_plus"][name] += min(errs + [sec_err])
            e["oracle_slot"][name] += min(word_errors(ref, norm(h)) for h in merged)
            if name == "spoken":
                base_exact, sec_exact = min(errs) == 0, sec_err == 0
                r = out["requests"]
                r["base_exact"] += base_exact
                r["second_exact"] += sec_exact
                r["both_exact"] += base_exact and sec_exact
                r["only_second_exact"] += sec_exact and not base_exact
                r["only_base_exact"] += base_exact and not sec_exact
                r["second_beats_all"] += sec_err < min(errs)
                r["second_worse_than_top1"] += sec_err > errs[0]
                if sec_exact and not base_exact:
                    out["ids_new_exact"].append(sid)
                if base_exact and not sec_exact:
                    out["ids_lost_exact"].append(sid)
        # error spans of the PhoWhisper 1-best (spoken words; groups as in eval/asr_groups.py)
        ref = spoken(ref_text)
        cased = tokens_cased(spoken_text(ref_text))
        hyps = [spoken(h) for h in nb]
        sec_words = spoken(sec)
        for sp in align(ref, hyps[0]):
            g = group_of(ref, cased, hyps[0], sp)
            in_base = covered(ref, sp, hyps[1:])
            in_sec = covered(ref, sp, [sec_words])
            for c in (out["spans"], out["by_group"][g]):
                c["spans"] += 1
                c["in_base"] += in_base
                c["in_second"] += in_sec
                c["only_second"] += in_sec and not in_base
                c["nowhere"] += not (in_base or in_sec)
    return out


def report(res: dict, name: str, slot: int, gate_spans: float, gate_oracle: float) -> tuple[str, bool]:
    def wer(key, norm):
        return res["errors"][key][norm] / max(1, res["words"][norm])

    lines = [f"# Second recogniser: {name} ({res['n']} final requests)", "",
             "| transcript | WER plain | WER spoken |", "|---|---|---|"]
    labels = {"top1": "PhoWhisper 1-best", "oracle": "PhoWhisper N-best oracle", "second": "second 1-best",
              "oracle_plus": "oracle of N-best + second", "oracle_slot": f"oracle with second in slot {slot}"}
    for key, label in labels.items():
        lines.append(f"| {label} | {wer(key, 'plain'):.4f} | {wer(key, 'spoken'):.4f} |")
    r = res["requests"]
    lines += ["", "Requests heard exactly right (spoken normalisation):", "",
              ("| PhoWhisper (any hyp) | second | both | only second | only PhoWhisper | second beats all hyps | "
               "second worse than 1-best |"), "|---|---|---|---|---|---|---|",
              (f"| {r['base_exact']} | {r['second_exact']} | {r['both_exact']} | {r['only_second_exact']} | "
               f"{r['only_base_exact']} | {r['second_beats_all']} | {r['second_worse_than_top1']} |"), "",
              "Error spans of the PhoWhisper 1-best (right words with one neighbour each side):", "",
              "| group | spans | in PhoWhisper 2..N | in second | only in second | nowhere |", "|---|---|---|---|---|---|"]
    for g in list(GROUPS) + ["all"]:
        c = res["spans"] if g == "all" else res["by_group"][g]
        if not c["spans"]:
            continue
        lines.append(f"| {g} | {c['spans']} | {c['in_base']} | {c['in_second']} | {c['only_second']} | "
                     f"{c['nowhere']} |")
    spans = res["spans"]["spans"]
    share = res["spans"]["only_second"] / max(1, spans)
    ratio = wer("oracle_slot", "spoken") / max(1e-9, wer("oracle", "spoken"))
    ok = share >= gate_spans and ratio <= gate_oracle
    lines += ["", (f"GATE {'PASS' if ok else 'FAIL'}: only-second spans {share:.1%} (need >= {gate_spans:.0%}), "
                   f"slot oracle / PhoWhisper oracle (spoken) {ratio:.3f} (need <= {gate_oracle})"), "",
              f"New exactly right requests: {' '.join(res['ids_new_exact']) or '-'}",
              f"Lost exactly right requests (if second were the 1-best): {' '.join(res['ids_lost_exact']) or '-'}"]
    return "\n".join(lines) + "\n", ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--base", required=True, help="PhoWhisper N-best cache")
    parser.add_argument("--second", required=True, help="second recogniser cache (1-best)")
    parser.add_argument("--slot", type=int, default=3)
    parser.add_argument("--gate-spans", type=float, default=0.15)
    parser.add_argument("--gate-oracle", type=float, default=0.9)
    parser.add_argument("--out", required=True)
    parser.add_argument("--merged", default=None, help="write the base cache with the second hypothesis in --slot")
    args = parser.parse_args()
    split = Split.load(args.data)
    ids = [x for x in Path(args.ids).read_text().split() if x]
    base = {r["id"]: r for r in read_jsonl(args.base)}
    second = {r["id"]: r for r in read_jsonl(args.second)}
    res = compare(split.subset(ids), base, second, args.slot)
    text, _ok = report(res, Path(args.ids).stem, args.slot, args.gate_spans, args.gate_oracle)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    if args.merged:
        rows = []
        for sid, row in base.items():
            new = dict(row)
            if sid in second:
                new["final_nbest"] = slot_list(final_nbest(row), final_nbest(second[sid])[0], args.slot)
            rows.append(new)
        write_jsonl(args.merged, rows)
        print(json.dumps({"merged": args.merged, "rows": len(rows)}))


if __name__ == "__main__":
    main()
