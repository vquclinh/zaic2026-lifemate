"""Scoring a submission on a labelled split, with the error taxonomy and a short Markdown report."""
from __future__ import annotations

import json
from pathlib import Path

from ..io.catalog import Catalog
from ..io.dataset import Split, write_jsonl
from ..io.zaic import load_zaic_tools
from .scorer import Scorer, summarize
from .taxonomy import classify, report


def evaluate(split: Split, lines: list[dict], ids: list[str] | None = None, replay: bool = True) -> dict:
    catalog = Catalog.load(split.catalog_path)
    zaic = load_zaic_tools(split.split_dir, split.name)
    scorer = Scorer(zaic, catalog)
    samples = split.subset(ids) if ids else split.samples
    by_id = {line["id"]: line for line in lines}
    samples = [s for s in samples if s["id"] in by_id] if ids is None else samples
    scores = scorer.score_submission(samples, by_id, replay=replay)
    rows = []
    for sample, sc in zip(samples, scores):
        calls = by_id.get(sample["id"], {}).get("tool_calls") or []
        env = zaic.tool_env(sample["id"])
        rejected = sum(1 for c in calls if not env.validate(c.get("name", ""), c.get("arguments") or {})["ok"])
        category, subtype = classify(sample, calls, sc, catalog, rejected)
        rows.append({**sc.to_dict(), "category": category, "subtype": subtype, "rejected": rejected})
    return {"summary": summarize(scores), "taxonomy": report(rows), "rows": rows}


def write_report(result: dict, out_dir: str | Path, title: str = "Evaluation") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "scores.jsonl", result["rows"])
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in result.items() if k != "rows"}, f, ensure_ascii=False, indent=1)
    s = result["summary"]
    lines = [f"# {title}", "", f"- samples: {s['n']}", f"- score: {s['score']:.4f}",
             f"- F1 without hash: {s['f1_no_hash']:.4f}", f"- hash accuracy: {s['hash_acc']:.4f}", "",
             "| category | samples | points lost | sub-types |", "|---|---|---|---|"]
    for name, c in result["taxonomy"].items():
        subs = ", ".join(f"{k} {v}" for k, v in c["subtypes"].items())
        lines.append(f"| {name} | {c['samples']} | {c['points_lost']:.4f} | {subs} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
