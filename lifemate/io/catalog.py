"""The split's tool catalog (`<split>_tools_catalog.json`), read at run time so unseen apps need no code change."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ASK_TOOL = "sys.ask_missing_info"


@dataclass(frozen=True)
class ParamInfo:
    name: str
    spec: dict
    required: bool

    @property
    def fuzzy(self) -> bool:
        return self.spec.get("x-match") == "fuzzy"

    @property
    def ref(self) -> str | None:
        return self.spec.get("x-ref")


class Catalog:
    def __init__(self, data: dict):
        self.data = data
        self.apps: list[dict] = list(data.get("apps", []))
        self.tools: dict[str, dict] = {}
        self.app_of: dict[str, str] = {}
        for app in self.apps:
            for tool in app.get("tools", []):
                self.tools[tool["name"]] = tool
                self.app_of[tool["name"]] = app["id"]
        self.app_by_id = {a["id"]: a for a in self.apps}

    @classmethod
    def load(cls, path: str | Path) -> "Catalog":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    # -- tool properties ---------------------------------------------------------------------
    def kind(self, name: str) -> str:
        return (self.tools.get(name) or {}).get("kind", "write")

    def params(self, name: str) -> list[ParamInfo]:
        spec = (self.tools.get(name) or {}).get("parameters") or {}
        required = set(spec.get("required") or [])
        return [ParamInfo(k, v, k in required) for k, v in (spec.get("properties") or {}).items()]

    def param_names(self, name: str) -> list[str]:
        return [p.name for p in self.params(name)]

    def required_params(self, name: str) -> list[str]:
        return [p.name for p in self.params(name) if p.required]

    def one_of_groups(self, name: str) -> list[list[str]]:
        spec = (self.tools.get(name) or {}).get("parameters") or {}
        return [list(g) for g in spec.get("x-one-of") or []]

    def fuzzy_params(self, name: str) -> set[str]:
        return {p.name for p in self.params(name) if p.fuzzy}

    def ref_params(self, name: str) -> dict[str, str]:
        """{parameter: referenced collection}, e.g. {"device_id": "smart_home.devices"}."""
        return {p.name: p.ref for p in self.params(name) if p.ref}

    def order_arguments(self, name: str, arguments: dict) -> dict:
        """Arguments in catalog order, which is the order the decoding grammar enforces (training targets)."""
        order = self.param_names(name)
        known = {k: arguments[k] for k in order if k in arguments}
        known.update({k: v for k, v in arguments.items() if k not in known})
        return known

    # -- per sample --------------------------------------------------------------------------
    def installed_tools(self, installed_apps: dict) -> list[str]:
        """Tools a sample may call, in catalog order, plus sys.ask_missing_info."""
        allowed = {t for a in installed_apps.values() for t in a.get("tools", [])}
        names = [n for n in self.tools if n in allowed and n != ASK_TOOL]
        names += sorted(allowed - set(names) - {ASK_TOOL})  # tools missing from the catalog keep a stable order
        return names + [ASK_TOOL]

    def installed_app_ids(self, installed_apps: dict) -> list[str]:
        order = [a["id"] for a in self.apps if a["id"] in installed_apps]
        return order + sorted(set(installed_apps) - set(order))
