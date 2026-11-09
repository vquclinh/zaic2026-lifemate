"""Round 17, step 1a (CPU, about 1 min): the n-gram rescorer of lifemate/asr/ngram.py, tuned on train only.

    python scripts/lm_tune.py --data /content/data/train --cache <train transcript cache> \
        --extra runs/round15/tts_text.jsonl --out runs/round17/lm

- alpha / beta / gamma are chosen on train_fit_seen by cross-fitting: the requests of fold k (id mod --folds) are
  rescored with an LM of the other folds' texts (+ --extra), so no request is scored by an LM that holds its own text.
  The transcripts of train_fit_seen in the cache are cross-fitted too (fold models of notebook 01), so their errors
  are those of an unseen recording.
- dev and unseen are then rescored once, with the chosen values and an LM of all train_fit_seen texts (+ --extra):
  no dev or unseen text is in it (the same rule as the agent's training data). They only report, they choose nothing.

Writes in --out: params.json (the chosen values), corpus_eval.txt (train_fit_seen + extra: for dev / unseen runs),
corpus_all.txt (every train text + extra: for the public and private test), report.md (WER before / after, oracle,
requests whose 1-best changed: better / worse / same, the best 15 grid points, the changed dev and unseen requests)
and changed_dev.txt / changed_unseen.txt (ids whose 1-best changes: the agent only needs to run again on those).
Texts are the final requests and the user turns of the history (reference transcripts of train); --extra rows give
their "label" (the round-15 TTS corpus: scenario requests of public / invented apps, dense numbers and names).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr.ngram import KneserNey, RescoreParams, bigrams, canon_words, context_text  # noqa: E402
from lifemate.asr.normalize import normalize  # noqa: E402
from lifemate.io.dataset import Split  # noqa: E402

ALPHAS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0)
BETAS = (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
GAMMAS = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
# the grid optimum is flat: among the points within TOLERANCE of the best WER, the one that changes the fewest 1-bests
# (round 15: every changed transcript is a risk for an agent trained on the old ones)
TOLERANCE = 0.0003


def edits(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def texts_of(row: dict) -> list[str]:
    out = [row["audio_text"]] if row.get("audio_text") else []
    out += [t["audio_text"] for t in row.get("history") or [] if t.get("role") == "user" and t.get("audio_text")]
    return out


class Item:
    """One request: its N-best, reference and the features of each hypothesis under one LM."""

    def __init__(self, sid: str, nbest: list[str], ref: str, context: str):
        self.id, self.nbest, self.ref = sid, nbest, ref
        self.ref_c = canon_words(ref)
        self.ref_n = normalize(ref).split()
        self.words = [canon_words(h) for h in nbest]
        self.err_c = [edits(self.ref_c, w) for w in self.words]
        self.err_n = [edits(self.ref_n, normalize(h).split()) for h in nbest]
        ctx = bigrams(canon_words(context))
        self.ctx = [len(bigrams(w) & ctx) for w in self.words]
        self.lp: list[float] = []

    def score_with(self, lm: KneserNey) -> None:
        self.lp = [lm.logprob(w) for w in self.words]

    def pick(self, a: float, b: float, g: float) -> int:
        s = [-k + a * self.lp[k] + b * len(self.words[k]) + g * self.ctx[k] for k in range(len(self.nbest))]
        return max(range(len(s)), key=lambda k: (s[k], -k))


def evaluate(items: list[Item], a: float, b: float, g: float) -> dict:
    ec = en = changed = better = worse = 0
    for it in items:
        k = it.pick(a, b, g)
        ec += it.err_c[k]
        en += it.err_n[k]
        if k:
            changed += 1
            d = it.err_c[k] - it.err_c[0]
            better += d < 0
            worse += d > 0
    words_c = sum(len(i.ref_c) for i in items)
    words_n = sum(len(i.ref_n) for i in items)
    return {"wer_c": ec / words_c, "wer_n": en / words_n, "changed": changed, "better": better, "worse": worse}


def baseline(items: list[Item]) -> dict:
    words_c = sum(len(i.ref_c) for i in items)
    words_n = sum(len(i.ref_n) for i in items)
    return {"wer_c": sum(i.err_c[0] for i in items) / words_c, "wer_n": sum(i.err_n[0] for i in items) / words_n,
            "oracle_c": sum(min(i.err_c) for i in items) / words_c}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="the train split folder (train.jsonl)")
    parser.add_argument("--cache", required=True, help="transcript cache of train (cross-fitted, notebook 01)")
    parser.add_argument("--extra", nargs="*", default=[], help="JSONL files whose rows have a 'label' text")
    parser.add_argument("--splits", default=str(Path(__file__).resolve().parents[1] / "eval/splits"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--no-context", action="store_true", help="gamma fixed at 0")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {r["id"]: r for r in Split.load(args.data).samples}
    cache = {}
    for line in open(args.cache, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            cache[r["id"]] = r
    ids = lambda name: Path(args.splits, name).read_text().split()  # noqa: E731
    seen, dev, unseen = ids("train_fit_seen.txt"), ids("train_dev.txt"), ids("train_dev_unseen.txt")
    extra = [json.loads(x)["label"] for f in args.extra for x in open(f, encoding="utf-8") if x.strip()]

    def item(sid: str) -> Item:
        c = cache[sid]
        history = {int(k): v for k, v in (c.get("history") or {}).items()}
        return Item(sid, c["final_nbest"] or [""], rows[sid]["audio_text"], context_text(rows[sid], history))

    items = {sid: item(sid) for sid in seen + dev + unseen if sid in cache}
    fold = lambda sid: int(sid.rsplit("_", 1)[-1]) % args.folds  # noqa: E731
    for k in range(args.folds):
        corpus = [t for sid in seen if fold(sid) != k for t in texts_of(rows[sid])] + extra
        lm = KneserNey([canon_words(t) for t in corpus], args.order)
        for sid in seen:
            if fold(sid) == k and sid in items:
                items[sid].score_with(lm)
    train_items = [items[s] for s in seen if s in items]
    gammas = (0.0,) if args.no_context else GAMMAS
    grid = []
    for a, b, g in itertools.product(ALPHAS, BETAS, gammas):
        r = evaluate(train_items, a, b, g)
        grid.append((r["wer_c"], r["changed"], a, b, g, r))
    grid.sort(key=lambda x: (x[0], x[1]))
    near = [x for x in grid if x[0] <= grid[0][0] + args.tolerance]
    _, _, a, b, g, best = min(near, key=lambda x: (x[1], x[0]))
    params = {"alpha": a, "beta": b, "gamma": g, "order": args.order, "discount": 0.75}
    (out / "params.json").write_text(json.dumps(params, indent=1) + "\n", encoding="utf-8")

    eval_corpus = [t for sid in seen for t in texts_of(rows[sid])] + extra
    all_corpus = [t for r in rows.values() for t in texts_of(r)] + extra
    (out / "corpus_eval.txt").write_text("\n".join(" ".join(t.split()) for t in eval_corpus) + "\n", encoding="utf-8")
    (out / "corpus_all.txt").write_text("\n".join(" ".join(t.split()) for t in all_corpus) + "\n", encoding="utf-8")
    lm = KneserNey([canon_words(t) for t in eval_corpus], args.order)
    lines = ["# N-gram rescoring of the N-best (round 17, step 1a)", "",
             f"LM: order {args.order}, {len(eval_corpus)} sentences for dev / unseen ({len(extra)} of them from "
             f"--extra), {len(all_corpus)} for the test. Chosen on train_fit_seen ({args.folds}-fold cross-fit): "
             f"alpha {a}, beta {b}, gamma {g} (the fewest changed 1-bests within {args.tolerance} of the best "
             f"cross-fit WER {grid[0][0]:.4f}).", "",
             "WER (c): numbers read out in words (what the rescorer compares); WER (n): eval/cache_wer.py "
             "normalisation (the earlier tables).", "",
             "| set | requests | WER (n) before | WER (n) after | WER (c) before | WER (c) after | oracle (c) | "
             "1-best changed | better | worse |", "|---|---|---|---|---|---|---|---|---|---|"]
    changed_lists = {}
    for name, sids in (("train_fit_seen (cross-fit)", seen), ("dev", dev), ("unseen", unseen)):
        its = [items[s] for s in sids if s in items]
        if name != "train_fit_seen (cross-fit)":
            for it in its:
                it.score_with(lm)
        b0, r = baseline(its), evaluate(its, a, b, g)
        lines.append(f"| {name} | {len(its)} | {b0['wer_n']:.4f} | {r['wer_n']:.4f} | {b0['wer_c']:.4f} | "
                     f"{r['wer_c']:.4f} | {b0['oracle_c']:.4f} | {r['changed']} | {r['better']} | {r['worse']} |")
        if name != "train_fit_seen (cross-fit)":
            changed_lists[name] = [it for it in its if it.pick(a, b, g)]
    for name, its in changed_lists.items():
        (out / f"changed_{name}.txt").write_text("".join(it.id + "\n" for it in its), encoding="utf-8")
    lines += ["", "## Best grid points on train_fit_seen", "", "| alpha | beta | gamma | WER (c) | changed | better | "
              "worse |", "|---|---|---|---|---|---|---|"]
    for wer, ch, a2, b2, g2, r in grid[:15]:
        lines.append(f"| {a2} | {b2} | {g2} | {wer:.4f} | {ch} | {r['better']} | {r['worse']} |")
    for name, its in changed_lists.items():
        lines += ["", f"## Changed 1-best on {name}", ""]
        for it in its:
            k = it.pick(a, b, g)
            lines += [f"- {it.id} ({it.err_c[k] - it.err_c[0]:+d} words)", f"  - before: {it.nbest[0]}",
                      f"  - after:  {it.nbest[k]}", f"  - ref:    {it.ref}"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    head = next(i for i, x in enumerate(lines) if x.startswith("## Changed"))
    print("\n".join(lines[:head]))


if __name__ == "__main__":
    main()
