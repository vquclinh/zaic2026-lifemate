"""Internal helpers: exact arithmetic and date/time shifts. They run in our process, are never sent to env.call, and
therefore never appear in the submission. Expressions are evaluated by an AST whitelist, never by eval()."""
from __future__ import annotations

import ast
import operator
from datetime import timedelta

from ..prompt.calendar import parse_iso, weekday_vi

INTERNAL_TOOLS = ("local.calc", "local.time")

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
        ast.GtE: operator.ge}
_FUNCS = {"min": min, "max": max, "abs": abs, "round": round}
MAX_ABS = 10 ** 15


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        value = _BIN[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(value, (int, float)) and abs(value) > MAX_ABS:
            raise ValueError("number too large")
        return value
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +_eval(node.operand)
        if isinstance(node.op, ast.Not):
            return not _eval(node.operand)
    if isinstance(node, ast.BoolOp):
        values = [_eval(v) for v in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Compare):
        left = _eval(node.left)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval(comp)
            if type(op) not in _CMP or not _CMP[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calc(expression: str) -> dict:
    try:
        if not isinstance(expression, str) or len(expression) > 300:
            raise ValueError("expression must be a short string")
        value = _eval(ast.parse(expression.replace("_", ""), mode="eval"))
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return {"ok": True, "value": value}
    except Exception as e:  # noqa: BLE001 - every failure becomes feedback for the model
        return {"ok": False, "error": f"cannot evaluate: {e}"}


def shift_time(now: str, base: str = "now", add_minutes: int = 0, add_hours: int = 0, add_days: int = 0,
               set_time: str | None = None) -> dict:
    try:
        ref = parse_iso(now)
        dt = ref if base in (None, "", "now") else parse_iso(base)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ref.tzinfo)
        dt = dt + timedelta(days=int(add_days or 0), hours=int(add_hours or 0), minutes=int(add_minutes or 0))
        if set_time:
            hh, mm = str(set_time).split(":")[:2]
            dt = dt.replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
        return {"ok": True, "datetime": dt.replace(microsecond=0).isoformat(), "date": dt.date().isoformat(),
                "time": dt.strftime("%H:%M"), "weekday": weekday_vi(dt.date())}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"cannot compute time: {e}"}


def run_internal(name: str, arguments: dict, now: str) -> dict:
    args = arguments or {}
    if name == "local.calc":
        return calc(args.get("expression", ""))
    if name == "local.time":
        allowed = {"base", "add_minutes", "add_hours", "add_days", "set_time"}
        return shift_time(now, **{k: v for k, v in args.items() if k in allowed})
    return {"ok": False, "error": f"unknown internal tool {name}"}

