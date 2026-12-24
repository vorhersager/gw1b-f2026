"""The model registry: one YAML file that names every model version the app can show.

    models:
      - id: gw-1b                      # letters, digits, . _ -   (the API path uses it)
        version: "1.0"                 # quoted, so YAML keeps it a string
        name: GW-1B, Fall 2026         # what the model picker shows
        default: true                  # at most one entry; without it the first entry is the default
        source:
          repo: GW1B/GW-1B-Base        # a Hugging Face model repository ...
          revision: v1.0               # ... at a tag (or a commit). A published version never changes.
          # path: ../some/folder       # instead of repo + revision: a local folder (development, tests)
        engine: llama                  # a key of server.engines.ENGINES
        metadata: {term: Fall 2026}    # free-form, passed to the page as it is

A model version is written id@version, e.g. gw-1b@1.0.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class RegistryError(ValueError):
    """The registry file is wrong; the message says which entry and why."""


@dataclass(frozen=True)
class Source:
    repo: str | None = None
    revision: str | None = None
    path: str | None = None            # absolute once loaded

    def public(self) -> dict[str, Any]:
        """What the page may know: where the files are published. A local path stays on the server."""
        return {"repo": self.repo, "revision": self.revision} if self.repo else {"local": True}


@dataclass(frozen=True)
class Entry:
    id: str
    version: str
    name: str
    source: Source
    engine: str
    default: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}"

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "version": self.version, "key": self.key, "name": self.name, "default": self.default,
                "engine": self.engine, "source": self.source.public(), "metadata": self.metadata}


def default_path() -> str:
    """$GW1B_REGISTRY, or registry.yaml next to the server folder (app/registry.yaml)."""
    return os.environ.get("GW1B_REGISTRY") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                           "registry.yaml")


def load_registry(path: str | None = None, engines: set[str] | None = None) -> list[Entry]:
    """Read and check the registry. `engines`: the engine names the server has (None = do not check)."""
    path = os.path.abspath(path or default_path())
    try:
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f)
    except OSError as e:
        raise RegistryError(f"cannot read the registry {path}: {e.strerror}") from e
    except yaml.YAMLError as e:
        raise RegistryError(f"{path} is not valid YAML: {e}") from e
    items = doc.get("models") if isinstance(doc, dict) else None
    if not isinstance(items, list) or not items:
        raise RegistryError(f"{path}: expected a list `models:` with at least one entry")
    entries: list[Entry] = []
    seen: set[str] = set()
    for n, item in enumerate(items, 1):
        where = f"{path}, entry {n}"
        if not isinstance(item, dict):
            raise RegistryError(f"{where}: an entry is a mapping with id, version, name, source and engine")
        missing = [k for k in ("id", "version", "source", "engine") if item.get(k) in (None, "")]
        if missing:
            raise RegistryError(f"{where}: missing {', '.join(missing)}")
        if not isinstance(item["version"], str):
            raise RegistryError(f"{where}: put the version in quotes (version: \"{item['version']}\"), "
                                f"or YAML reads it as a number and 1.10 becomes 1.1")
        mid, version = str(item["id"]), item["version"]
        for label, value in (("id", mid), ("version", version)):
            if not NAME.match(value):
                raise RegistryError(f"{where}: {label} {value!r} may hold letters, digits, dots, dashes and "
                                    f"underscores, and starts with a letter or digit")
        where = f"{path}, {mid}@{version}"
        src = item["source"]
        if not isinstance(src, dict):
            raise RegistryError(f"{where}: source is a mapping with repo and revision, or with path")
        if src.get("path"):
            if src.get("repo") or src.get("revision"):
                raise RegistryError(f"{where}: source has either path or repo + revision, not both")
            source = Source(path=os.path.normpath(os.path.join(os.path.dirname(path), os.path.expanduser(str(src["path"])))))
        elif src.get("repo") and src.get("revision"):
            source = Source(repo=str(src["repo"]), revision=str(src["revision"]))
        else:
            raise RegistryError(f"{where}: source needs repo and revision (a tag such as v1.0), or path")
        engine = str(item["engine"])
        if engines is not None and engine not in engines:
            raise RegistryError(f"{where}: no engine named {engine!r}; this server has {', '.join(sorted(engines))}")
        meta = item.get("metadata") or {}
        if not isinstance(meta, dict):
            raise RegistryError(f"{where}: metadata is a mapping")
        entry = Entry(id=mid, version=version, name=str(item.get("name") or f"{mid} {version}"), source=source,
                      engine=engine, default=bool(item.get("default", False)), metadata=meta)
        if entry.key in seen:
            raise RegistryError(f"{where}: listed twice. A changed model is a new version")
        seen.add(entry.key)
        entries.append(entry)
    defaults = [e.key for e in entries if e.default]
    if len(defaults) > 1:
        raise RegistryError(f"{path}: only one entry can be the default, found {', '.join(defaults)}")
    if not defaults:                                         # the first entry opens
        first = entries[0]
        entries[0] = Entry(first.id, first.version, first.name, first.source, first.engine, True, first.metadata)
    return entries
