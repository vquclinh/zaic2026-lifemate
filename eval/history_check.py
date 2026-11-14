"""Round 31: the system measured on the organisers' history turns.

Every assistant turn of a conversation history is an organiser answer: the tool calls made for the user turn before
it, with their results. Those turns were never training targets (training/trajectories.py learns the final request
only), so they are a large set of real, labelled requests that nothing was tuned on. This script turns each of them
into a request of its own and answers it with the full agent (guard, rules, voting as configured):

- request   = the user turn right before the assistant turn (1-best of the transcript cache, or the reference text
              of a train turn with --text reference);
- history   = the turns before that user turn, as the agent sees them at inference;
- context   = the sample's own context (installed apps, profile, current time; the turns share the sample's day);
- answer    = the calls of the assistant turn (an empty list when the turn made none).

The app state at the time of a history turn is not shipped (the environment starts after the history), so tools
are not run: a ReplayEnv checks each call against the catalog schema with the split's own zaic_tools (a schema error
is turned down exactly as the real environment does), then returns the recorded result of the first unused answer
call it matches under the scoring rules (calls_match: name, argument keys, values, fuzzy free text). A call that
matches no answer call gets the recorded result of an unused answer call of the same tool when there is one (a
search with other words would likely find the same rows), else an empty neutral result; such calls are marked.

Scoring is the competition F1 without the hash (no state to hash): 1 for an empty answer met with no call, else
F1 over matched calls, rejected calls counted as unmatched. "exact" means F1 = 1.

This is an analysis tool outside the agent: it never opens state.json or calls env.get_state(), and the inference
path of a submission does not import it. Rows hold organiser text; keep them out of shared folders.

    python eval/history_check.py --data /content/data/public_test --config configs/system_a.yaml \
        --asr-cache runs/submission/public_asr_cache.jsonl --out runs/round31/public_it12 --set ...
    # gold check of guard + rules (no model): --set llm.kind=oracle (needs no GPU)
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr import Transcripts  # noqa: E402
from lifemate.config import load_config  # noqa: E402
from lifemate.io.catalog import ASK_TOOL, Catalog  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl  # noqa: E402
from lifemate.runtime.determinism import set_determinism  # noqa: E402
from lifemate.runtime.watchdog import Deadline  # noqa: E402
from lifemate.scoring.matching import calls_match  # noqa: E402
from lifemate.scoring.scorer import score_calls  # noqa: E402

log = logging.getLogger("lifemate")
NEUTRAL = {"ok": True, "done": False, "message": "Không có dữ liệu phù hợp."}


# -- turning history turns into requests -------------------------------------------------------------
def history_turns(sample: dict) -> list[dict]:
    """One entry per assistant turn of the history that follows a user turn: the index of that user turn, the index
    of the assistant turn, and the answer calls with their recorded results."""
    hist = sample.get("history") or []
    out = []
    for j, turn in enumerate(hist):
        if turn.get("role") != "assistant":
            continue
        u = next((i for i in range(j - 1, -1, -1) if hist[i].get("role") == "user"), None)
        if u is None:
            continue
        calls = [{"name": c.get("name"), "arguments": c.get("arguments") or {}} for c in turn.get("tool_calls") or []]
        results = list(turn.get("tool_results") or [])
        results += [None] * (len(calls) - len(results))
        out.append({"user": u, "assistant": j, "calls": calls, "results": results[:len(calls)]})
    return out


def turn_id(sample_id: str, assistant_index: int) -> str:
    return f"{sample_id}#h{assistant_index}"


def pseudo_sample(sample: dict, turn: dict) -> dict:
    """The request of one history turn as a sample of its own. `label` carries the answer calls only for the oracle
    backend (gold check of guard and rules); the agent never reads it otherwise."""
    hist = sample.get("history") or []
    user = hist[turn["user"]]
    return {"id": turn_id(sample["id"], turn["assistant"]), "audio": user.get("audio"),
            "context": sample["context"], "history": copy.deepcopy(hist[:turn["user"]]),
            "label": {"tool_calls": turn["calls"]}}


def pseudo_transcripts(sample: dict, turn: dict, cached: Transcripts | None, text: str) -> Transcripts:
    """1-best of the user turn as the final request, earlier turns as recognised. `text`: asr | reference."""
    hist = sample.get("history") or []
    heard = dict(cached.history) if cached else {}
    if text == "reference":
        heard = {i: (t.get("audio_text") or t.get("text") or "") for i, t in enumerate(hist) if t.get("role") == "user"}
    request = heard.get(turn["user"], "")
    return Transcripts(final_nbest=[request or ""], history={i: v for i, v in heard.items() if i < turn["user"]})


# -- the replay environment ----------------------------------------------------------------------------
class ReplayEnv:
    """Stands in for ToolEnv on a history turn: schema checks of the split's zaic_tools, recorded results."""

    def __init__(self, module, catalog_json: dict, catalog: Catalog, installed: dict, calls: list[dict],
                 results: list, mode: str = "whitespace"):
        self.module = module
        self.tools = module.catalog_tools(catalog_json)
        allowed = {t for a in installed.values() for t in (a.get("tools") or [])}
        self.allowed = (allowed | {ASK_TOOL}) if allowed else None
        self.catalog = catalog
        self.gold = calls
        self.results = results
        self.used: set[int] = set()
        self.mode = mode
        self.calls: list[dict] = []
        self.marks: list[str] = []  # per call: matched | same_tool | neutral | rejected

    def validate(self, name: str, arguments: dict | None = None) -> dict:
        err = self.module.schema_error(name, arguments or {}, self.tools, self.allowed)
        return {"ok": err is None, "error": err}

    def call(self, name: str, arguments: dict | None = None) -> dict:
        arguments = arguments or {}
        call = {"name": name, "arguments": copy.deepcopy(arguments)}
        self.calls.append(call)
        err = self.module.schema_error(name, arguments, self.tools, self.allowed)
        if err is not None:
            self.marks.append("rejected")
            return {"ok": False, "error": err}
        fuzzy = self.catalog.fuzzy_params(name)
        for i, g in enumerate(self.gold):
            if i not in self.used and calls_match(call, g, fuzzy, self.mode):
                self.used.add(i)
                self.marks.append("matched")
                return copy.deepcopy(self.results[i]) if self.results[i] is not None else {"ok": True}
        same = next((i for i, g in enumerate(self.gold) if i not in self.used and g["name"] == name), None)
        if same is not None and self.results[same] is not None:
            self.marks.append("same_tool")
            return copy.deepcopy(self.results[same])
        self.marks.append("neutral")
        return dict(NEUTRAL)

    def get_tool_calls(self) -> list[dict]:
        return copy.deepcopy(self.calls)

    def get_state_hash(self) -> str:
        return ""


class ReplayTools:
    """Takes the place of Agent.zaic: tool_env(id) hands out the ReplayEnv prepared for that request."""

    def __init__(self):
        self.next: dict[str, ReplayEnv] = {}

    def tool_env(self, sample_id: str) -> ReplayEnv:
        return self.next.pop(sample_id)


# -- scoring and the report -------------------------------------------------------------------------------
def first_difference(pred: list[dict], gold: list[dict], catalog: Catalog, marks: list[str]) -> str:
    """The kind of the first difference between the calls made and the answer calls."""
    if "rejected" in marks:
        return "rejected_call"
    left_gold = list(gold)
    extra = []
    for p in pred:
        i = next((k for k, g in enumerate(left_gold) if calls_match(p, g, catalog.fuzzy_params(g["name"]))), None)
        if i is None:
            extra.append(p)
        else:
            left_gold.pop(i)
    if not extra and not left_gold:
        return "exact"
    if not gold:
        return "acted_on_no_call_turn"
    if any(p["name"] == ASK_TOOL for p in extra):
        return "asked_wrongly"
    if any(g["name"] == ASK_TOOL for g in left_gold):
        return "did_not_ask"
    if not extra:
        return "missing_call"
    if not left_gold:
        return "extra_call"
    names_g = Counter(g["name"] for g in left_gold)
    if any(names_g[p["name"]] for p in extra):
        return "wrong_arguments"
    return "wrong_tool"


def rule_notes(record: dict) -> list[dict]:
    """The rule decisions of the trace (rule, kind, note fields such as the symbol the model wanted)."""
    steps = (record.get("trace") or {}).get("steps") or []
    return [s["rule"] for s in steps if isinstance(s.get("rule"), dict)]


def rules_fired(record: dict) -> list[str]:
    steps = (record.get("trace") or {}).get("steps") or []
    out = set()
    for s in steps:
        r = s.get("rule")
        if isinstance(r, dict):
            out.update(x for x in str(r.get("rule", "")).split("+") if x)
    return sorted(out)


def _pct(rows: list[dict], key: str = "exact") -> str:
    if not rows:
        return "-"
    return f"{100 * sum(r[key] for r in rows) / len(rows):.1f}"


def _f1(rows: list[dict]) -> str:
    return f"{100 * sum(r['f1'] for r in rows) / len(rows):.2f}" if rows else "-"


def report(rows: list[dict], title: str, other_apps: set[str] | None = None) -> str:
    """Aggregates only: counts, rates and tool names (no organiser text)."""
    lines = [f"# {title}", "", f"{len(rows)} history turns answered as requests. exact = every call right; "
             "F1 = competition F1 without the hash (100 = all exact).", "",
             "| group | turns | exact % | F1 |", "|---|---|---|---|",
             f"| all | {len(rows)} | {_pct(rows)} | {_f1(rows)} |"]
    groups = {"answer has no call": [r for r in rows if r["n_gold"] == 0],
              "answer has 1 call": [r for r in rows if r["n_gold"] == 1],
              "answer has 2+ calls": [r for r in rows if r["n_gold"] >= 2],
              "answer asks (sys.ask_missing_info)": [r for r in rows if ASK_TOOL in r["gold_tools"]]}
    if other_apps is not None:
        groups["touches an app missing from the other split"] = [r for r in rows if set(r["apps"]) & other_apps]
        groups["only apps of both splits"] = [r for r in rows if r["apps"] and not set(r["apps"]) & other_apps]
    groups["a rule acted"] = [r for r in rows if r["rules"]]
    groups["request transcript empty"] = [r for r in rows if not r["heard"]]
    for name, rs in groups.items():
        lines.append(f"| {name} | {len(rs)} | {_pct(rs)} | {_f1(rs)} |")
    kinds = Counter(r["kind"] for r in rows if r["kind"] != "exact")
    lines += ["", "## Kind of the first difference", "", "| kind | turns | share of the wrong turns |", "|---|---|---|"]
    wrong = sum(kinds.values()) or 1
    lines += [f"| {k} | {n} | {100 * n / wrong:.0f}% |" for k, n in kinds.most_common()]
    lost_gold, extra_pred, per_tool = Counter(), Counter(), defaultdict(list)
    for r in rows:
        lost_gold.update(r["missed_tools"])
        extra_pred.update(r["extra_tools"])
        for t in set(r["gold_tools"]):
            per_tool[t].append(r)
    lines += ["", "## Tools", "", "Answer calls of the tool that were not matched, calls of the tool made but not in "
              "the answer, and the exact rate of the turns whose answer uses the tool (tools with a miss or an extra "
              "call, most first).", "", "| tool | answer calls missed | extra calls | turns | exact % |",
              "|---|---|---|---|---|"]
    tools = sorted(set(lost_gold) | set(extra_pred), key=lambda t: -(lost_gold[t] + extra_pred[t]))
    lines += [f"| {t} | {lost_gold[t]} | {extra_pred[t]} | {len(per_tool[t])} | {_pct(per_tool[t])} |"
              for t in tools[:60]]
    fired = Counter(x for r in rows for x in r["rules"])
    if fired:
        lines += ["", "## Rules that acted", "", "| rule | turns | exact % of those turns |", "|---|---|---|"]
        for rule, n in fired.most_common():
            rs = [r for r in rows if rule in r["rules"]]
            lines.append(f"| {rule} | {n} | {_pct(rs)} |")
    marks = Counter(m for r in rows for m in r["marks"])
    lines += ["", "Replayed calls: " + ", ".join(f"{k} {v}" for k, v in marks.most_common()) +
              " (same_tool / neutral: a call matching no answer call; its result is a stand-in)."]
    return "\n".join(lines) + "\n"


def apps_of(calls: list[dict]) -> list[str]:
    return sorted({c["name"].split(".", 1)[0] for c in calls if c["name"] != ASK_TOOL})


# -- main -----------------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    from lifemate.runtime.pipeline import Agent, build_llm, rescore_cache

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True, help="split folder (train or public_test)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, help="folder: rows.jsonl (per turn), report.md")
    parser.add_argument("--ids", default=None, help="file with the parent sample ids (default: every sample)")
    parser.add_argument("--asr-cache", default=None, help="transcript cache with the history 1-best (--text asr)")
    parser.add_argument("--text", choices=("asr", "reference"), default="asr")
    parser.add_argument("--other-catalog", default=None,
                        help="catalog of another split: turns touching apps it lacks get their own report row")
    parser.add_argument("--title", default=None)
    parser.add_argument("--limit", type=int, default=0, help="first N turns only (a quick try)")
    parser.add_argument("--traces", action="store_true", help="also write the agent record of every turn that is "
                        "not exact to traces.jsonl")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config, args.set)
    set_determinism(config.runtime.seed, config.runtime.batch_invariant)
    split = Split.load(args.data)
    samples = split.samples
    if args.ids:
        wanted = set(Path(args.ids).read_text(encoding="utf-8").split())
        samples = [s for s in samples if s["id"] in wanted]
    cached: dict[str, Transcripts] = {}
    if args.text == "asr":
        if not args.asr_cache:
            raise SystemExit("--text asr needs --asr-cache (a cache made with the history 1-best)")
        for row in read_jsonl(args.asr_cache):
            cached[row["id"]] = Transcripts(final_nbest=row["final_nbest"],
                                            history={int(k): v for k, v in row["history"].items()})
        missing = [s["id"] for s in samples if s.get("history") and s["id"] not in cached]
        if missing:
            raise SystemExit(f"{len(missing)} samples with a history are not in the cache, e.g. {missing[:3]}")
        cached = rescore_cache(config, samples, cached)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = {r["id"] for r in read_jsonl(rows_path)} if rows_path.is_file() else set()
    jobs = [(s, t) for s in samples for t in history_turns(s)]
    if args.limit:
        jobs = jobs[:args.limit]
    log.info("%d history turns in %d samples (%d already done)", len(jobs), len(samples), len(done))

    catalog_json = json.loads(split.catalog_path.read_text(encoding="utf-8"))
    other_apps = None
    if args.other_catalog:
        mine = {t.split(".", 1)[0] for t in Catalog.load(split.catalog_path).tools}
        theirs = {t.split(".", 1)[0] for t in Catalog.load(args.other_catalog).tools}
        other_apps = mine - theirs

    agent = Agent(config, split, build_llm(config))
    module = agent.zaic.module
    agent.zaic = ReplayTools()
    t0 = time.monotonic()
    with open(rows_path, "a", encoding="utf-8") as f:
        for k, (sample, turn) in enumerate(jobs):
            tid = turn_id(sample["id"], turn["assistant"])
            if tid in done:
                continue
            pseudo = pseudo_sample(sample, turn)
            heard = pseudo_transcripts(sample, turn, cached.get(sample["id"]), args.text)
            env = ReplayEnv(module, catalog_json, agent.catalog, sample["context"].get("installed_apps") or {},
                            turn["calls"], turn["results"])
            agent.zaic.next[pseudo["id"]] = env
            start = time.monotonic()
            line, record = agent.answer(pseudo, heard, Deadline(config.runtime.sample_seconds))
            agent.zaic.next.pop(pseudo["id"], None)
            pred = line["tool_calls"]
            sc = score_calls(tid, pred, "", turn["calls"], "", agent.catalog.fuzzy_params)
            kind = first_difference(pred, turn["calls"], agent.catalog, env.marks)
            matched_gold = set()
            for p in pred:
                i = next((j for j, g in enumerate(turn["calls"]) if j not in matched_gold
                          and calls_match(p, g, agent.catalog.fuzzy_params(g["name"]))), None)
                if i is not None:
                    matched_gold.add(i)
            extra = [p["name"] for p in pred if not any(calls_match(p, g, agent.catalog.fuzzy_params(g["name"]))
                                                       for g in turn["calls"])]
            row = {"id": tid, "parent": sample["id"], "turn": turn["assistant"], "heard": heard.final_nbest[0],
                   "n_gold": len(turn["calls"]), "gold_tools": [c["name"] for c in turn["calls"]],
                   "apps": apps_of(turn["calls"]), "f1": sc.f1, "exact": float(sc.f1 == 1.0), "kind": kind,
                   "missed_tools": [g["name"] for j, g in enumerate(turn["calls"]) if j not in matched_gold],
                   "extra_tools": extra, "marks": env.marks, "rules": rules_fired(record), "rule_notes": rule_notes(record),
                   "pred": pred, "gold": turn["calls"], "error": "error" in record,
                   "seconds": round(time.monotonic() - start, 2)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if args.traces and sc.f1 < 1.0:
                with open(out / "traces.jsonl", "a", encoding="utf-8") as tf:
                    tf.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            if (k + 1) % 100 == 0:
                log.info("history turns %d/%d (%.0fs)", k + 1, len(jobs), time.monotonic() - t0)
    rows = read_jsonl(rows_path)
    title = args.title or f"History turns of {split.name} ({args.text} text)"
    (out / "report.md").write_text(report(rows, title, other_apps), encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
