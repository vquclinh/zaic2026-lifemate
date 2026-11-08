"""Compact rendering of the catalog: one block per tool, every field the model needs and nothing else.

    sms.send [write] Gửi SMS cho liên hệ hoặc số điện thoại.
      contact_id: string, ref contacts.contacts (ID liên hệ, lấy từ contacts.search)
      content: string, fuzzy, required
      one of: [contact_id] | [phone_number]
"""
from __future__ import annotations

import json

from ..io.catalog import Catalog


def _param_line(name: str, spec: dict, required: bool) -> str:
    parts = [spec.get("type", "any")]
    if spec.get("type") == "array" and isinstance(spec.get("items"), dict):
        item = spec["items"]
        parts[0] = f"array of {item.get('type', 'any')}"
        if item.get("enum"):
            parts.append("items one of " + json.dumps(item["enum"], ensure_ascii=False))
    if spec.get("enum"):
        parts.append("one of " + json.dumps(spec["enum"], ensure_ascii=False))
    for key, label in (("minimum", ">="), ("exclusiveMinimum", ">"), ("maximum", "<="), ("exclusiveMaximum", "<")):
        if key in spec:
            parts.append(f"{label} {spec[key]}")
    if spec.get("format"):
        parts.append(f"format {spec['format']}")
    if spec.get("x-ref"):
        parts.append(f"ref {spec['x-ref']}")
    if spec.get("x-match") == "fuzzy":
        parts.append("fuzzy")
    if required:
        parts.append("required")
    line = f"  {name}: " + ", ".join(parts)
    if spec.get("description"):
        line += f" ({spec['description']})"
    return line


def render_tool(catalog: Catalog, name: str, short: bool = False, max_desc: int = 80) -> str:
    tool = catalog.tools.get(name)
    if tool is None:
        return f"{name} [unknown]"
    desc = tool.get("description", "")
    if short and len(desc) > max_desc:
        desc = desc[: max_desc - 1].rstrip() + "…"
    lines = [f"{name} [{tool.get('kind', 'write')}] {desc}".rstrip()]
    spec = tool.get("parameters") or {}
    required = set(spec.get("required") or [])
    for pname, pspec in (spec.get("properties") or {}).items():
        line = _param_line(pname, pspec, pname in required)
        if short and "(" in line:
            line = line.split(" (", 1)[0]
        lines.append(line)
    groups = spec.get("x-one-of") or []
    if groups:
        lines.append("  one of: " + " | ".join("[" + ", ".join(g) + "]" for g in groups))
    if tool.get("returns"):
        lines.append(f"  returns: {tool['returns']}")
    return "\n".join(lines)


def render_app_header(catalog: Catalog, app_id: str) -> str:
    app = catalog.app_by_id.get(app_id, {})
    name_vi = app.get("name_vi", "")
    desc = app.get("description", "")
    return f"## {app_id}" + (f" ({name_vi})" if name_vi else "") + (f": {desc}" if desc else "")


INTERNAL_TOOLS_TEXT = """## local (internal helpers, run privately, never sent to the apps)
local.calc [internal] Exact arithmetic and comparisons.
  expression: string, required (numbers with + - * / // % ( ), min, max, abs, round, comparisons, and, or, not)
local.time [internal] Exact date and time arithmetic in the user's timezone.
  base: string, required (ISO datetime, or "now")
  add_minutes: integer
  add_hours: integer
  add_days: integer
  set_time: string (HH:MM, replaces the time of day after the additions)"""


def render_tools(catalog: Catalog, installed_apps: dict, short_apps: set[str] | None = None,
                 internal_tools: bool = True) -> str:
    """All tools a sample may call, grouped by app in catalog order."""
    short_apps = short_apps or set()
    allowed = set(catalog.installed_tools(installed_apps))
    blocks = []
    for app_id in catalog.installed_app_ids(installed_apps):
        names = [n for n in catalog.tools if catalog.app_of.get(n) == app_id and n in allowed]
        if not names:
            continue
        body = "\n".join(render_tool(catalog, n, short=app_id in short_apps) for n in names)
        blocks.append(render_app_header(catalog, app_id) + "\n" + body)
    blocks.append("## sys\n" + render_tool(catalog, "sys.ask_missing_info"))
    if internal_tools:
        blocks.append(INTERNAL_TOOLS_TEXT)
    return "\n\n".join(blocks)
