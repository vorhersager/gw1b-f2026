"""The registry file: what a correct one gives, and what each mistake is told."""
import pytest

from server.registry import RegistryError, load_registry

GOOD = """
models:
  - id: gw-1b
    version: "1.0"
    name: GW-1B, Fall 2026
    default: true
    source: {repo: GW1B/GW-1B-Base, revision: v1.0}
    engine: llama
    metadata: {term: Fall 2026}
  - id: gw-1b
    version: "2.0"
    source: {repo: GW1B/GW-1B-Base, revision: v2.0}
    engine: llama
  - id: gw-3b
    version: "1.0"
    source: {path: ../models/gw-3b}
    engine: llama
"""


def write(tmp_path, text):
    p = tmp_path / "registry.yaml"
    p.write_text(text)
    return str(p)


def test_good_registry(tmp_path):
    entries = load_registry(write(tmp_path, GOOD), {"llama"})
    assert [e.key for e in entries] == ["gw-1b@1.0", "gw-1b@2.0", "gw-3b@1.0"]
    assert [e.default for e in entries] == [True, False, False]
    first, _, local = entries
    assert first.name == "GW-1B, Fall 2026" and first.metadata == {"term": "Fall 2026"}
    assert first.source.public() == {"repo": "GW1B/GW-1B-Base", "revision": "v1.0"}
    assert entries[1].name == "gw-1b 2.0"                                   # no name given
    assert local.source.path == str(tmp_path.parent / "models" / "gw-3b")   # relative to the registry file
    assert local.source.public() == {"local": True}                         # a server path is not for the page


def test_first_entry_is_the_default_when_none_says_so(tmp_path):
    entries = load_registry(write(tmp_path, GOOD.replace("    default: true\n", "")), {"llama"})
    assert [e.default for e in entries] == [True, False, False]


def test_the_shipped_registry_is_valid():
    entries = load_registry(engines={"llama"})                               # app/registry.yaml
    assert entries[0].key == "gw-1b@1.0" and entries[0].default
    assert entries[0].source.repo == "GW1B/GW-1B-Base" and entries[0].source.revision == "v1.0"


@pytest.mark.parametrize("change, says", [
    (("version: \"2.0\"", "version: \"1.0\""), "listed twice"),
    (("version: \"2.0\"", "version: 2.0"), "in quotes"),
    (("    source: {repo: GW1B/GW-1B-Base, revision: v2.0}\n", ""), "missing source"),
    (("revision: v2.0", "path: x"), "not both"),
    (("{repo: GW1B/GW-1B-Base, revision: v2.0}", "{repo: GW1B/GW-1B-Base}"), "needs repo and revision"),
    (("engine: llama\n  - id: gw-3b", "engine: mamba\n  - id: gw-3b"), "no engine named 'mamba'"),
    (("id: gw-3b", "id: gw 3b"), "may hold letters"),
    (("    version: \"2.0\"\n", "    version: \"2.0\"\n    default: true\n"), "only one entry can be the default"),
])
def test_mistakes_are_named(tmp_path, change, says):
    assert change[0] in GOOD
    with pytest.raises(RegistryError, match=says):
        load_registry(write(tmp_path, GOOD.replace(*change)), {"llama"})


def test_missing_or_empty_file(tmp_path):
    with pytest.raises(RegistryError, match="cannot read"):
        load_registry(str(tmp_path / "nope.yaml"))
    with pytest.raises(RegistryError, match="at least one entry"):
        load_registry(write(tmp_path, "models: []\n"))
