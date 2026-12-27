"""Discover named configurations without importing arbitrary strategy files."""
import json


def discover(module, factory):
    entries = {}
    for path in sorted(module.with_name("strategies").glob("*/strategy.json")):
        name = path.parent.name
        try:
            entries[name] = factory(name=name, **json.loads(path.read_text(encoding="utf-8")))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return entries
