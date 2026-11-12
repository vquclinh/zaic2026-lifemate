"""Scenario splits (synthetic data, steps B and C): new requests for apps train does not use, on carrier samples from
train_fit, labelled by gold programs run in the simulator (lifemate/synth/scenarios).

    python scripts/make_scenarios.py --base /content/data/train --ids eval/splits/train_fit_seen.txt \
        --holdout eval/splits/holdout_apps.txt --public-tools /content/drive/MyDrive/ZAIC-LifeMate/public_tools \
        --set public --n 6000 --out /content/synth

writes /content/synth/scen_public (a split in the organisers' layout; its runtime is the train runtime plus the public
apps' simulator code, loaded by the split's zaic_tools shim). `--set invented` uses the invented apps
(lifemate/synth/invented) instead, `--set hard` the round-3 contrastive templates for the train apps
(lifemate/synth/scenarios/hard_v3.py: ask or act, conditions on results, choosing by a criterion, time arithmetic),
`--exclude-apps` keeps some apps for an evaluation set, and `--eval --apps ...` writes that set on dev carriers. make_synth.py can then take it as --base to make
renamed worlds of it. `--set v4` uses the round-4 apps (lifemate/synth/v4_catalog.py: hand-written multi-app
scenarios with their own history, and templates) except the held-out ones; `--set v4eval --eval` uses only the held-out
round-4 apps (the gate and evaluation set of notebook 06). The final requests have no recording: build_sft uses their text
(and noisy versions, step D).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if os.environ.get("PYTHONHASHSEED") != "0":  # set order feeds the random draws: fix it so a split is the same in every session
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from lifemate.synth.augment import Base, distractor_pool, used_apps  # noqa: E402
from lifemate.synth.invented_catalog import INVENTED_APPS, invented_catalog, invented_modules  # noqa: E402
from lifemate.synth.runtime import extend_runtime  # noqa: E402
from lifemate.synth.scenarios import REGISTRY, Ctx, Skip  # noqa: E402
from lifemate.synth.split import write_split  # noqa: E402
from lifemate.synth.v4_catalog import V4_HELDOUT, V4_TRAIN, v4_catalog, v4_modules  # noqa: E402
from lifemate.synth.world import make_world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_APPS = ["stocks", "translator", "grocery", "recipes", "public_transit", "parking", "train_bus_tickets",
               "ecommerce", "event_tickets", "habit_tracker", "pantry"]


def read_ids(path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def public_extra(public_tools: Path) -> tuple[list[Path], dict, list[dict]]:
    """Module files, catalog file and catalog entries of the public test apps (from the copy in public_tools)."""
    apps_dir = public_tools / "zaic_tools" / "apps"
    modules = [apps_dir / f"{a}.py" for a in PUBLIC_APPS] + sorted(apps_dir.glob("_*.py"))
    modules = [m for m in modules if m.name != "__init__.py"]
    catalog_path = next(public_tools.glob("*_tools_catalog.json"))
    entries = [a for a in json.loads(catalog_path.read_text(encoding="utf-8"))["apps"] if a["id"] in PUBLIC_APPS]
    return modules, {"path": str(catalog_path.resolve()), "apps": PUBLIC_APPS}, entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="train split folder (carriers and runtime)")
    parser.add_argument("--ids", required=True, help="carrier ids (train_fit or train_fit_seen)")
    parser.add_argument("--holdout", default=None)
    parser.add_argument("--public-tools", default=None, help="copy of the public test tool definitions and code (--set public/all)")
    parser.add_argument("--set", default="public", choices=["public", "invented", "all", "hard", "v4", "v4eval", "real"],
                        help="template set")
    parser.add_argument("--apps", nargs="*", default=None, help="only the templates of these apps")
    parser.add_argument("--exclude-apps", nargs="*", default=(), help="leave these apps out (kept for an evaluation set)")
    parser.add_argument("--skip-templates", nargs="*", default=(), help="leave these templates out (ones already mastered)")
    parser.add_argument("--eval", action="store_true", help="an evaluation set: carriers may be dev samples")
    parser.add_argument("--n", type=int, default=6000)
    parser.add_argument("--withdraw", type=float, default=0.05, help="share of act samples turned into withdrawals")
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--per-app", action="store_true",
                        help="take the apps in turn (each gets the same number of samples), and a template of the app by weight")
    parser.add_argument("--voice", type=int, default=None, choices=[1, 2],
                        help="wording version (default 2, or 1 with --eval: the round-1 new-app set is rebuilt unchanged)")
    parser.add_argument("--disfluent", type=float, default=0.0,
                        help="share of requests with fillers, a pause or a word said twice; 0.6 times it per spoken value "
                             "said wrong first and then corrected (default 0: the sets are made as before)")
    args = parser.parse_args()

    from lifemate.synth.scenarios import hard_v3, invented_apps, invented_family, invented_services, invented_utilities, public_apps  # noqa: F401  (registers the templates)
    from lifemate.synth.scenarios import v4_heldout  # noqa: F401  (round 4; its templates only serve the v4 apps)
    from lifemate.synth.scenarios import public_real  # (round 25: real-shaped requests of the public apps, --set real)
    if args.set == "v4eval" and not args.eval:
        parser.error("--set v4eval is an evaluation set: add --eval")
    ids = read_ids(args.ids)
    dev = set(read_ids(ROOT / "eval/splits/train_dev.txt"))
    assert args.eval or not dev & set(ids), "dev samples must not be carriers of training data"
    holdout = set(read_ids(args.holdout)) if args.holdout else set()
    base = Base.load(args.base, ids)
    name = args.name or f"scen_{args.set}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    modules, catalogs, entries, apps = [], [], [], []
    if args.set in ("public", "all", "real"):
        if not args.public_tools:
            parser.error("--public-tools is needed for the public apps")
        m, cat, e = public_extra(Path(args.public_tools))
        modules += m
        catalogs.append(cat)
        entries += e
        apps += PUBLIC_APPS

    def chosen(app_ids):
        return [a for a in app_ids if (args.apps is None or a in args.apps) and a not in set(args.exclude_apps)]

    apps = chosen(apps)
    if args.set in ("invented", "all"):
        # only the chosen invented apps (and the helper modules) go into the split's runtime
        mine = chosen(INVENTED_APPS)
        inv = dict(invented_catalog())
        inv["apps"] = [a for a in inv["apps"] if a["id"] in mine]
        path = out / f"{name}_invented_catalog.json"
        path.write_text(json.dumps(inv, ensure_ascii=False, indent=1), encoding="utf-8")
        modules += [m for m in invented_modules() if m.stem.startswith("_") or m.stem in mine]
        catalogs.append({"path": str(path.resolve()), "apps": mine})
        entries += inv["apps"]
        apps += mine
    if args.set in ("v4", "v4eval"):  # round 4: training apps, or only the held-out ones
        mine = chosen(V4_TRAIN if args.set == "v4" else V4_HELDOUT)
        cat = dict(v4_catalog())
        cat["apps"] = [a for a in cat["apps"] if a["id"] in mine]
        path = out / f"{name}_v4_catalog.json"
        path.write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding="utf-8")
        modules += v4_modules(mine)
        catalogs.append({"path": str(path.resolve()), "apps": mine})
        entries += cat["apps"]
        apps += mine
    entries = [e for e in entries if e["id"] in apps]
    extend_runtime(base.module, modules)
    known = {a["id"] for a in base.catalog["apps"]}
    base.catalog = dict(base.catalog, apps=base.catalog["apps"] + [e for e in entries if e["id"] not in known])
    for app in entries:
        base.app_tools[app["id"]] = [t["name"] for t in app["tools"]]
        base.groups[app["id"]] = app.get("group", app["id"])
        base.refs[app["id"]] = {p["x-ref"].split(".")[0] for t in app["tools"]
                                for p in t.get("parameters", {}).get("properties", {}).values()
                                if isinstance(p, dict) and "x-ref" in p} - {app["id"]}
    carriers = [s for s in base.samples(ids) if not used_apps(s) & holdout]
    pool = distractor_pool(base, [c["id"] for c in carriers], holdout)
    if args.set == "hard":  # train apps only: the runtime and catalog stay those of train
        templates = [t for t in REGISTRY if t.name.startswith(hard_v3.HARD) and t.app in chosen([t.app for t in REGISTRY])]
        apps = sorted({t.app for t in templates})
    elif args.set == "real":  # round 25: only the real-shaped templates of the public apps
        templates = [t for t in REGISTRY if t.app in apps and t.name.startswith(public_real.REAL)]
    else:
        templates = [t for t in REGISTRY if t.app in apps and not t.name.startswith((hard_v3.HARD, public_real.REAL))]
    unknown = set(args.skip_templates) - {t.name for t in REGISTRY}
    assert not unknown, f"unknown templates: {sorted(unknown)}"
    templates = [t for t in templates if t.name not in set(args.skip_templates)]
    assert templates, "no template left"
    weights = [t.weight for t in templates]
    rng = random.Random(args.seed)
    voice = args.voice or (1 if args.eval else 2)
    world = make_world(base.catalog, 0)
    samples, states, skipped, made = [], {}, Counter(), Counter()
    attempts = 0
    while len(samples) < args.n and attempts < args.n * 20:
        attempts += 1
        if args.per_app:  # the apps in turn, so that each gets the same number of samples
            app_list = sorted({t.app for t in templates})
            app_t = [t for t in templates if t.app == app_list[len(samples) % len(app_list)]]
            t = rng.choices(app_t, [t.weight for t in app_t])[0]
        else:
            t = rng.choices(templates, weights)[0]
        carrier = rng.choice(carriers)
        sid = f"{name}_{len(samples):05d}"
        drng = random.Random(rng.random()) if args.disfluent else None
        ctx = Ctx(base, pool, carrier, random.Random(rng.random()), sid, base.app_tools, holdout, voice, args.disfluent, drng)
        try:
            t.fn(ctx)
            withdraw = bool(ctx.calls) and t.kind == "act" and rng.random() < args.withdraw
            sample, state = ctx.build(t.name, withdraw)
        except Skip as e:
            skipped[f"{t.name}: {e}"] += 1
            continue
        state["_meta"]["aliases"] = world.aliases(state["_meta"].get("tools", []))
        samples.append(sample)
        states[sid] = state
        made[t.name] += 1
    write_split(args.out, name, samples, states, base.catalog, args.base, base.split.name,
                extra={"apps": [str(m) for m in modules], "catalogs": catalogs})
    kinds = Counter("none" if not s["label"]["tool_calls"] else
                    "ask" if s["label"]["tool_calls"][-1]["name"] == "sys.ask_missing_info" else "act" for s in samples)
    stats = {"apps": apps, "samples": len(samples), "attempts": attempts, "kinds": dict(kinds), "per_template": dict(made),
             "skipped": dict(skipped.most_common(30))}
    if args.disfluent:
        stats["disfluent"] = dict(Counter(m for s in samples for m in s["synth"].get("disfluent", [])))
    (out / f"{name}_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in stats.items() if k != "skipped"}, ensure_ascii=False))
    print("most skipped:", skipped.most_common(8))


if __name__ == "__main__":
    main()
