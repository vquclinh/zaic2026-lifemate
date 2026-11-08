"""Where an eval run loses points, by kind of request (notebook 04, G3): what the gold does (act / ask / none), how
many calls it makes, the new app and the scenario template (synthetic sets) and the error category
(scoring/taxonomy.py).

Each group shows its samples, the share that are wrong (score < 1), its mean score and the points it costs the whole
run (the score gained if every sample of the group were right). Round-3 data is written only for groups (kind, app,
template) that fail at least --min-fail of the time with at least --min-n samples; the last table lists them.

    python eval/error_types.py --run runs/fresh_public /content/synth/fresh_public \
        --run runs/dev runs/data/train --out runs/error_types.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ASK_TOOL = "sys.ask_missing_info"


def kind(sample: dict) -> str:
    calls = (sample.get("label") or {}).get("tool_calls") or []
    if not calls:
        return "none"
    return "ask" if calls[-1].get("name") == ASK_TOOL else "act"


def load_samples(data: Path) -> dict[str, dict]:
    files = sorted(p for p in data.glob("*.jsonl") if not p.name.endswith(("_states.jsonl", "_environment.jsonl")))
    out: dict[str, dict] = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if "id" in row and "label" in row:
                    out[row["id"]] = row
    return out


def groups(rows: list[dict], samples: dict[str, dict]) -> dict[str, dict[str, list[dict]]]:
    out: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        s = samples.get(r["id"])
        if s is None:
            continue
        n_calls = len((s.get("label") or {}).get("tool_calls") or [])
        out["kind"][kind(s)].append(r)
        out["gold calls"][str(min(n_calls, 4)) + ("+" if n_calls >= 4 else "")].append(r)
        out["category"][r.get("category", "?")].append(r)
        synth = s.get("synth") or {}
        if synth.get("apps"):  # the new app(s) the request is about
            out["app"]["+".join(sorted(synth["apps"]))].append(r)
        if synth.get("template"):
            out["template"][synth["template"]].append(r)
    return out


def summary(members: list[dict], total: int) -> dict:
    n = len(members)
    wrong = [m for m in members if m["score"] < 1.0]
    cats = Counter(m.get("category", "?") for m in wrong)
    return {"n": n, "fail": len(wrong) / max(1, n), "mean": sum(m["score"] for m in members) / max(1, n),
            "lost": sum(1.0 - m["score"] for m in members) / max(1, total),
            "top": ", ".join(f"{c} {k}" for c, k in cats.most_common(2))}


def run_report(name: str, rows: list[dict], samples: dict[str, dict], min_fail: float, min_n: int) \
        -> tuple[list[str], list[tuple]]:
    total = len(rows)
    mean = sum(r["score"] for r in rows) / max(1, total)
    lines = [f"## {name}: {total} samples, score {mean:.4f}", ""]
    weak = []
    for by, members in groups(rows, samples).items():
        lines += [f"### by {by}", "", "| group | n | wrong | mean | points lost | main errors |", "|---|---|---|---|---|---|"]
        stats = sorted(((g, summary(m, total)) for g, m in members.items()), key=lambda kv: -kv[1]["lost"])
        for g, st in stats:
            lines.append(f"| {g} | {st['n']} | {st['fail']:.0%} | {st['mean']:.3f} | {st['lost']:.4f} | {st['top']} |")
            if by in ("app", "template", "kind") and st["n"] >= min_n and st["fail"] >= min_fail:
                weak.append((name, by, g, st))
        lines.append("")
    return lines, weak


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("RUN_DIR", "DATA_DIR"),
                        help="an eval/run_eval.py output folder and the split folder it ran on (repeatable)")
    parser.add_argument("--min-fail", type=float, default=0.10)
    parser.add_argument("--min-n", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    lines, weak = ["# Error types", ""], []
    for run_dir, data_dir in args.run:
        path = Path(run_dir) / "scores.jsonl"
        if not path.is_file():
            print(f"skip {run_dir}: no scores.jsonl")
            continue
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        part, w = run_report(Path(run_dir).name, rows, load_samples(Path(data_dir)), args.min_fail, args.min_n)
        lines += part
        weak += w
    lines += [f"## Groups wrong at least {args.min_fail:.0%} of the time (n >= {args.min_n})", "",
              "| run | by | group | n | wrong | points lost | main errors |", "|---|---|---|---|---|---|---|"]
    for name, by, g, st in sorted(weak, key=lambda w: -w[3]["lost"]):
        lines.append(f"| {name} | {by} | {g} | {st['n']} | {st['fail']:.0%} | {st['lost']:.4f} | {st['top']} |")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
