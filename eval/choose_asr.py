"""Picks the recogniser with the lowest final-request WER from asr_summary.md tables (notebook 01) and writes System
A's config with that recogniser, which the transcript cache (notebook 01) and the agent runs (notebooks 03 to 12)
then use.

    python eval/choose_asr.py /content/runs/asr_dev*/asr_summary.md --model-dir /content/models \
        --out /content/runs/asr_choice/system_a_asr.yaml

--rebase OLD.yaml keeps the recogniser of a config written by an older version of the repo (its name and asr
section) and puts it on the current configs/system_a.yaml. Keys the current system no longer has (switches of
features that were tried and removed) are dropped only when they were off; every key both files have must hold the
same value, so a rebased config runs the same system as the old one.

    python eval/choose_asr.py --rebase /content/drive/.../asr_choice/system_a_asr.yaml --out /content/system_a_asr.yaml
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read_tables(paths: list[str]) -> dict[str, float]:
    final = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 5 and cells[0] not in ("variant", "") and not cells[0].startswith("-"):
                try:
                    final[cells[0]] = float(cells[4])
                except ValueError:
                    continue
    return final


# Switches of removed features (older configs): the value each had when the feature was off.
REMOVED_OFF = {
    "asr.bias_extended": False, "asr.lm": {},
    "grammar.thought": 0, "grammar.id_constraint": False,
    "guard.check_grounding": False, "guard.snap": False,
    "agent.tie_break": "greedy", "agent.adaptive": False, "agent.vote_key": "exact", "agent.self_correct": False,
    "agent.item_check": False, "agent.plan_tracker": False,
    "plan.candidates": 1, "plan.stop_on_none": False, "plan.mode_probs": False, "plan.ask_threshold": None,
    "prompt.examples": 0, "verifier.enabled": False, "runtime.batch_invariant": False,
}
REMOVED_ASR_ARGS = {"preprocess": {}, "nbest_pool": 0}  # recogniser arguments of removed features, and their off value
# Parameters of removed features that mean nothing while the feature is off.
REMOVED_PARAMS = {"guard.snap_ratio", "agent.adaptive_first", "agent.adaptive_step", "agent.adaptive_confidence",
                  "agent.self_correct_role", "agent.item_check_role", "agent.item_check_max", "plan.top_logprobs",
                  "prompt.examples_data", "prompt.examples_ids", "verifier.below", "verifier.top"}


def flatten(node: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in node.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and key.count(".") < 1:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def rebase(old: dict, base: dict) -> dict:
    """`base` with the name and the recogniser of `old`; raises when `old` differs from `base` anywhere else, or has a
    removed feature switched on."""
    problems = []
    old = copy.deepcopy(old)
    args = old["asr"].get("args") or {}
    for key, off in REMOVED_ASR_ARGS.items():
        if key in args and args.pop(key) not in (off, None):
            problems.append(f"asr.args.{key} switches on a removed feature")
    new = copy.deepcopy(base)
    new["name"] = old.get("name", base.get("name"))
    new["asr"] = {k: v for k, v in old["asr"].items() if k in base["asr"] or k in ("kind", "args", "nbest")}
    flat_old, flat_new = flatten(old), flatten(new)
    for key, value in flat_old.items():
        if key in flat_new:
            if flat_new[key] != value:
                problems.append(f"{key}: {value!r} in the old file, {flat_new[key]!r} now")
        elif key in REMOVED_OFF:
            if value != REMOVED_OFF[key] and not (value is None and REMOVED_OFF[key] in ({}, False, 0)):
                problems.append(f"{key}: {value!r} switches on a removed feature")
        elif key not in REMOVED_PARAMS:
            problems.append(f"{key}: unknown key")
    if problems:
        raise SystemExit("the old config is not the current system:\n  " + "\n  ".join(problems))
    return new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="*")
    parser.add_argument("--rebase", default=None, metavar="OLD_YAML", help="keep this config's recogniser (see above)")
    parser.add_argument("--variants", default=str(ROOT / "eval" / "asr_variants.yaml"))
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "system_a.yaml"))
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--only-kind", default="phowhisper", help="recogniser family System A may use")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.rebase:
        old = yaml.safe_load(Path(args.rebase).read_text(encoding="utf-8"))
        config = rebase(old, yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8")))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# eval/choose_asr.py --rebase {args.rebase}\n"
                       + yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        sys.path.insert(0, str(ROOT))
        from lifemate.config import load_config
        load_config(out)
        print("config:", out, "· recogniser", config["asr"]["args"].get("model"))
        return
    if not args.summaries:
        parser.error("give the asr_summary.md tables (or --rebase)")
    variants = yaml.safe_load(Path(args.variants).read_text())
    final = {k: v for k, v in read_tables(args.summaries).items()
             if k in variants and variants[k]["kind"] == args.only_kind}
    if not final:
        sys.exit("no benchmark row of a known variant found")
    best = min(final, key=final.get)
    spec = copy.deepcopy(variants[best])
    model = spec["args"]["model"]
    if args.model_dir and (Path(args.model_dir) / model.split("/")[-1]).is_dir():
        spec["args"]["model"] = str(Path(args.model_dir) / model.split("/")[-1])
    config = yaml.safe_load(Path(args.base_config).read_text())
    bias = int(spec.get("bias_terms", 0))
    config["asr"] = {"kind": spec["kind"], "args": spec["args"], "nbest": config["asr"].get("nbest", 3),
                     "bias_terms": bias, "history_bias": bias > 0}
    config["name"] = f"system_a_{best}"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# written by eval/choose_asr.py: {best} has the lowest final WER ({final[best]:.4f})\n"
                   + yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for name in sorted(final, key=final.get):
        print(f"{name:32s} final WER {final[name]:.4f}{'   <- chosen' if name == best else ''}")
    print("config:", out)


if __name__ == "__main__":
    main()
