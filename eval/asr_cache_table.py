"""One table of every cached recogniser variant on the same requests, by the errors that cost points.

Each transcript cache (jsonl rows {id, final_nbest}; eval/cache_asr.py and the notebooks write them) found under
--root is measured on the --ids requests with eval/asr_keywords.py: WER, the error rate of exact-argument words
(the scorer needs those arguments identical), and the number of requests whose 1-best has an error on an
exact-argument word, on a fuzzy-argument word only, on other words only, or none. A cache that covers fewer than
--min-share of the ids is skipped. CPU only, nothing is recognised again:

    python eval/asr_cache_table.py --data /content/data/train --ids eval/splits/train_dev.txt \
        --root /content/drive/MyDrive/PROJECT/ZAIC-LifeMate/runs --out runs/round24/asr_cache_table_dev.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.asr_keywords import measure
from lifemate.io.catalog import Catalog
from lifemate.io.dataset import Split


def read_cache(path: Path) -> dict[str, str] | None:
    """{id: 1-best} of a transcript cache, or None when the file is not one."""
    out = {}
    try:
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("final_nbest"), list):
                    return None
                out[str(row.get("id"))] = (row["final_nbest"] or [""])[0]
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return out or None


def row_of(samples: dict[str, dict], hyps: dict[str, str], fuzzy_of) -> dict:
    tot = {"requests": 0, "words": 0, "errors": 0, "exact_words": 0, "exact_errors": 0, "exact": 0, "fuzzy": 0,
           "other": 0, "clean": 0}
    for sid, sample in samples.items():
        if sid not in hyps:
            continue
        m = measure(sample, hyps[sid], fuzzy_of)
        tot["requests"] += 1
        for k in ("words", "errors", "exact_words", "exact_errors"):
            tot[k] += m[k]
        kind = "exact" if m["exact_errors"] else "fuzzy" if m["arg_errors"] else "other" if m["errors"] else "clean"
        tot[kind] += 1
    return tot


def table(rows: list[tuple[str, dict]]) -> str:
    lines = ["| cache | requests | WER | exact-argument word error rate | requests: exact-argument error | "
             "fuzzy-argument error only | other words only | no error |", "|---|---|---|---|---|---|---|---|"]
    for name, t in rows:
        lines.append(f"| {name} | {t['requests']} | {t['errors'] / max(1, t['words']):.4f} | "
                     f"{t['exact_errors'] / max(1, t['exact_words']):.4f} | {t['exact']} | {t['fuzzy']} | "
                     f"{t['other']} | {t['clean']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="labelled split folder (train)")
    parser.add_argument("--ids", required=True)
    parser.add_argument("--root", nargs="+", required=True, help="folders searched for transcript caches")
    parser.add_argument("--pattern", default="*asr*.jsonl")
    parser.add_argument("--depth", type=int, default=3, help="how many folder levels below each root are searched")
    parser.add_argument("--min-share", type=float, default=0.9)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    split = Split.load(args.data)
    by_id = split.by_id()
    ids = [x.strip() for x in Path(args.ids).read_text().splitlines() if x.strip()]
    samples = {i: by_id[i] for i in ids if i in by_id}
    fuzzy_of = Catalog.load(split.catalog_path).fuzzy_params
    rows = []
    for root in map(Path, args.root):
        paths = {p for d in range(args.depth + 1) for p in root.glob("/".join(["*"] * d + [args.pattern]))}
        for path in sorted(paths):
            hyps = read_cache(path)
            if hyps is None or sum(i in hyps for i in samples) < args.min_share * len(samples):
                continue
            rows.append((str(path.relative_to(root)), row_of(samples, hyps, fuzzy_of)))
            print("measured", path, flush=True)
    rows.sort(key=lambda r: (r[1]["exact"] + r[1]["fuzzy"], r[1]["errors"]))
    text = f"# Cached recogniser variants on {len(samples)} requests ({args.ids})\n\n" + table(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
