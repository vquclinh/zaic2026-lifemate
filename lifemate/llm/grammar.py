"""JSON schema of one action, used for constrained decoding (vLLM structured outputs with the XGrammar backend).

The schema is an anyOf with one branch per callable tool:

    {"name": {"const": "<app.tool>"}, "arguments": {<the tool's parameters>, additionalProperties: false}}

plus local.calc / local.time (when enabled) and stop. Facts this relies on (XGrammar 0.2.7 json_schema_converter.cc
and vLLM 0.31 backend_xgrammar.py):

- with any_whitespace=False (vLLM: disable_any_whitespace=True) XGrammar emits ", " and ": " separators, the same as
  json.dumps defaults, so `prompt.builder.action_text` (training targets) and the decoded text agree byte for byte;
- properties are generated in schema order, optional ones may be skipped;
- XGrammar's built-in "time" format means HH:MM:SS+offset, while the zaic validator and the gold data use HH:MM, so
  formats are never passed through: each date/time parameter gets an explicit `pattern` instead;
- vLLM refuses a string schema mixing pattern/format with minLength/maxLength, so the two are never combined;
- many date/time parameters carry no `format`, only a description ("ISO-8601 đầy đủ giây và offset múi giờ",
  "YYYY-MM-DD", "HH:MM"); the description cue is used as well. Gold shapes in train: 9999-99-99T99:99:99+99:99,
  9999-99-99 and 99:99, with no exception.
"""
from __future__ import annotations

import copy

from ..io.catalog import ASK_TOOL, Catalog
from ..prompt.id_index import IdIndex

DATE = r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$"
TIME = r"^([01]\d|2[0-3]):[0-5]\d$"
DATETIME = r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])T([01]\d|2[0-3]):[0-5]\d:[0-5]\d[+-]([01]\d|2[0-3]):[0-5]\d$"

_KEEP = {"type", "enum", "const", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "items", "minItems",
         "maxItems"}


def string_pattern(spec: dict) -> str | None:
    """Pattern for a date/time string parameter, from its format or its description."""
    fmt = spec.get("format")
    desc = spec.get("description") or ""
    if fmt == "date-time" or "ISO-8601" in desc:
        return DATETIME
    if fmt == "date" or "YYYY-MM-DD" in desc:
        return DATE
    if fmt == "time" or "HH:MM" in desc:
        return TIME
    return None


def param_schema(spec: dict, id_values: list[str] | None = None) -> dict:
    """Decoding schema of one parameter: types, enums and ranges kept, formats turned into patterns, annotations
    dropped. `id_values` restricts an x-ref parameter to IDs already observed."""
    out = {k: copy.deepcopy(v) for k, v in spec.items() if k in _KEEP}
    if isinstance(out.get("items"), dict):
        out["items"] = param_schema(spec["items"])
    if out.get("type") == "string" and "enum" not in out:
        pattern = string_pattern(spec)
        if pattern:
            out["pattern"] = pattern
        elif id_values:
            out["enum"] = list(id_values)
    return out


def _branch(name: str, properties: dict, required: list[str], thought: int) -> dict:
    """One action. The "thought" field (round 16) comes first and is optional: the model writes it before the actions
    it was trained to reason about (writes, asks, helpers, a stop after reads) and leaves it out before plain reads."""
    props = {}
    if thought:
        props["thought"] = {"type": "string", "minLength": 1, "maxLength": thought}
    props["name"] = {"const": name}
    props["arguments"] = {"type": "object", "properties": properties, "required": required,
                          "additionalProperties": False}
    return {"type": "object", "properties": props, "required": ["name", "arguments"], "additionalProperties": False}


def _ask_branches(catalog: Catalog, tools: list[str], thought: int, max_params: int) -> list[dict]:
    """sys.ask_missing_info names one installed tool and up to `max_params` of its parameters. Every train ask
    (217 of 217) names exactly one; the organisers' sample_submission shows a two-parameter ask, so the limit is a
    setting."""
    branches = []
    for tool in tools:
        params = catalog.param_names(tool)
        if not params:
            continue
        properties = {"tool_name": {"const": tool},
                      "params": {"type": "array", "items": {"enum": params}, "minItems": 1, "maxItems": max_params}}
        branches.append(_branch(ASK_TOOL, properties, ["tool_name", "params"], thought))
    return branches


INTERNAL_SCHEMAS = {
    "local.calc": ({"expression": {"type": "string"}}, ["expression"]),
    "local.time": ({"base": {"type": "string"}, "add_minutes": {"type": "integer"}, "add_hours": {"type": "integer"},
                    "add_days": {"type": "integer"}, "set_time": {"type": "string", "pattern": TIME}}, ["base"]),
}


def action_schema(catalog: Catalog, installed_apps: dict, internal_tools: bool = True, thought: int = 0,
                  ids: IdIndex | None = None, allow_stop: bool = True, ask_max_params: int = 1) -> dict:
    """Schema of the next action. `thought` > 0 adds an optional leading free-text field of at most that many
    characters.
    `ids` (optional) restricts x-ref parameters to observed IDs when their collection has any."""
    tools = [t for t in catalog.installed_tools(installed_apps) if t != ASK_TOOL]
    branches = []
    for tool in tools:
        props, required = {}, []
        refs = catalog.ref_params(tool)
        for p in catalog.params(tool):
            id_values = ids.ids_for(refs[p.name]) if (ids is not None and p.name in refs) else None
            props[p.name] = param_schema(p.spec, id_values)
            if p.required:
                required.append(p.name)
        branches.append(_branch(tool, props, required, thought))
    branches += _ask_branches(catalog, tools, thought, ask_max_params)
    if internal_tools:
        for name, (props, required) in INTERNAL_SCHEMAS.items():
            branches.append(_branch(name, copy.deepcopy(props), list(required), thought))
    if allow_stop:
        branches.append(_branch("stop", {}, [], thought))
    return {"anyOf": branches}
