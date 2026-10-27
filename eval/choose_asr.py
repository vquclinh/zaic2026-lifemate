"""Picks the recogniser with the lowest final-request WER from asr_summary.md tables (notebook 01) and writes System
A's config with that recogniser, which the transcript cache (notebook 01) and the agent runs (notebook 02) then use.

    python eval/choose_asr.py /content/runs/asr_dev*/asr_summary.md --model-dir /content/models \
        --out /content/runs/asr_choice/system_a_asr.yaml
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+")
    parser.add_argument("--variants", default=str(ROOT / "eval" / "asr_variants.yaml"))
    parser.add_argument("--base-config", default=str(ROOT / "configs" / "system_a.yaml"))
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--only-kind", default="phowhisper", help="recogniser family System A may use")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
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
