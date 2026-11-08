"""Chooses plan.ask_threshold from two eval runs per set, without any more GPU time.

Per set (dev, unseen): a base run (the system as it is, arg-max mode) and an "ask-all" run of the same system with
plan.ask_threshold=0, in which every sample whose plan did not ask was decoded again as "ask" and run to the end
(its log keeps P(ask) of the first plan in trace.plan.mode_probs and the first plan in trace.plan.switched). With a
threshold t, a switched sample takes its ask-all score when P(ask) >= t and its base score otherwise; samples that
were not switched always keep their base score. So every threshold is scored from the saved per-sample scores.

The threshold is chosen on dev and checked on unseen (and the other way round, as a check of stability). Each row
also gives the paired 95% bootstrap interval of the change against the base run. "ceiling" is the best possible
choice per sample (ask-all score when it is higher), the upper bound of any rule on the plan mode.

    python eval/ask_threshold.py --set dev runs/round5/dev_sft2 runs/round6/dev_askall \
        --set unseen runs/round5/unseen_sft2 runs/round6/unseen_askall --out runs/round6/ask_threshold
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def scores(run: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in (run / "scores.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def plans(run: Path) -> dict[str, dict]:
    out = {}
    for path in sorted((run / "logs").glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out[record.get("id", path.stem)] = (record.get("trace") or {}).get("plan") or {}
    return out


def mode_of(plan: dict) -> str | None:
    return ((plan or {}).get("plan") or {}).get("mode")


def load_set(base_dir: Path, ask_dir: Path) -> dict:
    base, ask = scores(base_dir), scores(ask_dir)
    base_plans, ask_plans = plans(base_dir), plans(ask_dir)
    rows, mismatch, no_probs = [], 0, 0
    for sid, b in base.items():
        a, plan = ask.get(sid), ask_plans.get(sid) or {}
        first = (plan.get("switched") or {}).get("from") or plan.get("plan") or {}
        if base_plans.get(sid) and first and mode_of(base_plans[sid]) != first.get("mode"):
            mismatch += 1  # the first plan of the two runs differs (GPU nondeterminism); reported only
        probs = plan.get("mode_probs")
        if probs is None:
            no_probs += 1
        switched = a is not None and "switched" in plan and probs is not None
        rows.append({"id": sid, "base": float(b["score"]), "ask": float(a["score"]) if switched else None,
                     "p_ask": float(probs["ask"]) if switched else None, "mass": (probs or {}).get("mass"),
                     "subtype": b.get("subtype"), "category": b.get("category")})
    return {"rows": rows, "mismatch": mismatch, "no_probs": no_probs, "missing": len(set(base) - set(ask))}


def apply(rows: list[dict], t: float) -> list[float]:
    return [r["ask"] if r["ask"] is not None and r["p_ask"] >= t else r["base"] for r in rows]


def paired(rows: list[dict], t: float, n_boot: int = 10000, seed: int = 0) -> dict:
    diffs = [new - r["base"] for new, r in zip(apply(rows, t), rows)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"delta": sum(diffs) / len(diffs), "low": means[int(0.025 * n_boot)],
            "high": means[int(0.975 * n_boot) - 1], "better": sum(d > 0 for d in diffs),
            "worse": sum(d < 0 for d in diffs),
            "switched": sum(1 for r in rows if r["ask"] is not None and r["p_ask"] >= t)}


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def best_threshold(rows: list[dict], grid: list[float]) -> float:
    """The threshold with the highest mean; ties go to the highest threshold (fewest switched samples)."""
    return max(grid, key=lambda t: (round(mean(apply(rows, t)), 9), t))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", nargs=3, action="append", required=True, metavar=("NAME", "BASE_RUN", "ASK_RUN"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sets = {name: load_set(Path(b), Path(a)) for name, b, a in args.set}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lines = ["# Ask threshold on the plan step", ""]
    for name, s in sets.items():
        rows = s["rows"]
        ceiling = mean([max(r["base"], r["ask"]) if r["ask"] is not None else r["base"] for r in rows])
        n_sw = sum(r["ask"] is not None for r in rows)
        lines += [f"## {name}", "",
                  f"- samples {len(rows)}; base {mean([r['base'] for r in rows]):.4f}; if every plan asked "
                  f"{mean(apply(rows, 0.0)):.4f}; ceiling (best of the two per sample) {ceiling:.4f} "
                  f"(+{ceiling - mean([r['base'] for r in rows]):.4f})",
                  f"- plans that did not ask (switched in the ask-all run): {n_sw}; ask-all better on "
                  f"{sum(1 for r in rows if r['ask'] is not None and r['ask'] > r['base'])}, worse on "
                  f"{sum(1 for r in rows if r['ask'] is not None and r['ask'] < r['base'])}",
                  f"- checks: first plan differs between the two runs on {s['mismatch']} samples; no mode "
                  f"probabilities on {s['no_probs']}; missing from the ask-all run {s['missing']}",
                  "", "P(ask) of the base run's did_not_ask samples (the errors a threshold could fix): " +
                  ", ".join(f"{r['p_ask']:.3f}" for r in sorted(rows, key=lambda r: -(r["p_ask"] or 0))
                            if r["subtype"] == "did_not_ask" and r["p_ask"] is not None), ""]

    grid = sorted({r["p_ask"] for s in sets.values() for r in s["rows"] if r["p_ask"] is not None} | {1.01})
    names = list(sets)
    head = ["threshold"] + [f"{n}: switched / Δ / 95% CI / better-worse" for n in names]
    lines += ["## Sweep", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    shown = [t for t in grid if t >= 0.01 or t == grid[0]]
    for t in shown:
        cells = [f"{t:.3f}" if t <= 1 else "never"]
        for n in names:
            d = paired(sets[n]["rows"], t, n_boot=2000)
            cells.append(f"{d['switched']} / {d['delta']:+.4f} / [{d['low']:+.3f}, {d['high']:+.3f}] / "
                         f"{d['better']}-{d['worse']}")
        lines.append("| " + " | ".join(cells) + " |")

    choice = {}
    for pick in names:
        t = best_threshold(sets[pick]["rows"], grid)
        choice[pick] = {"threshold": t, **{n: paired(sets[n]["rows"], t) for n in names}}
        lines += ["", f"**Chosen on {pick}: threshold {t:.3f}** " + "; ".join(
            f"{n} {choice[pick][n]['delta']:+.4f} [{choice[pick][n]['low']:+.3f}, {choice[pick][n]['high']:+.3f}] "
            f"({choice[pick][n]['switched']} switched, {choice[pick][n]['better']} better, "
            f"{choice[pick][n]['worse']} worse)" for n in names)]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
