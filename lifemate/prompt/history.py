"""Rendering of the conversation history: user transcripts, assistant replies, and their tool calls with results."""
from __future__ import annotations

import json


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))


def shrink_result(result, max_items: int = 5):
    """Shorter copy of a tool result for old history turns: long lists keep their first items and a count."""
    if isinstance(result, dict):
        return {k: shrink_result(v, max_items) for k, v in result.items()}
    if isinstance(result, list):
        head = [shrink_result(x, max_items) for x in result[:max_items]]
        if len(result) > max_items:
            head.append(f"... {len(result) - max_items} more")
        return head
    return result


def render_history(history: list[dict], transcripts: dict[int, str], drop_text_before: int = 0,
                   shrink_before: int = 0) -> str:
    """`transcripts` maps the history index of a user turn to its transcript. Turns with index < drop_text_before lose
    the assistant text, and results of turns with index < shrink_before are shortened (token-budget steps)."""
    if not history:
        return "(no earlier turns)"
    lines = []
    for i, turn in enumerate(history):
        role = turn.get("role")
        if role == "user":
            text = transcripts.get(i, turn.get("audio_text") or "")
            lines.append(f"[{i + 1}] User: {text}")
        elif role == "assistant":
            text = turn.get("text") or ""
            head = f"[{i + 1}] Assistant:" + (f" {text}" if text and i >= drop_text_before else "")
            lines.append(head)
            results = turn.get("tool_results") or []
            for j, call in enumerate(turn.get("tool_calls") or []):
                result = results[j] if j < len(results) else None
                if result is not None and i < shrink_before:
                    result = shrink_result(result)
                lines.append(f"    call {call.get('name')} {dumps(call.get('arguments') or {})}"
                             + (f" -> {dumps(result)}" if result is not None else ""))
    return "\n".join(lines)
