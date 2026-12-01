"""Build the FINAL test index from Omar's pinned benchmark versions, and prove it matches RQ 4.1.

The provisional index (Seth's build_test_index.py) loads whatever version of each benchmark is
current today. RQ 4.1's scores come from pinned versions. Flags are joined to those scores on
(task, lm-eval doc_id), so the question lists must be identical. This script:

1. loads every benchmark at Omar's pinned revision, from Omar's own dataset caches, OFFLINE
   (it can never download a newer version);
2. checks each benchmark against Omar's evaluation_inputs.json and stops on any mismatch:
   dataset, subset, split and revision equal his; the data really came from the pinned cache
   (every cache file path contains the revision); question counts equal his (or are at least
   his count for benchmarks he used a first-N prefix of: HellaSwag and the MMLU subjects);
3. optionally checks every question's content fingerprint (gw1b.rq41_records.digest, the
   function RQ 4.1 records use) against RQ 4.1 records.jsonl files, question by question;
4. only if everything passes: builds the index with Seth's own text extraction and 13-gram
   hashing (reused, not copied), so the rule is identical to the SFT scan.

Writes <out>/index.npz, <out>/test_items.json (as build_test_index.py) and <out>/check_report.json,
the written proof of alignment. On any failure only check_report.json is written and it exits 1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

OVERLAP_DIR = Path(__file__).resolve().parent.parent / "rq42_sft" / "overlap"
sys.path.insert(0, str(OVERLAP_DIR))


# ----------------------------------------------------------------------------- pure checks
def expected_tasks(evaluation_inputs: dict, task_revisions: dict, prefix_tasks: set[str]) -> tuple[dict, list[str]]:
    """Omar's expectations per task, plus any inconsistency between his two files."""
    homes = evaluation_inputs["caches"]
    sub = homes.get("datasets_subdirectory", "datasets")
    expected, problems = {}, []
    groups = [("study5_tasks", homes["study5_hf_home"]), ("mmlu_prepared_tasks", homes["mmlu_hf_home"])]
    for key, home in groups:
        for e in evaluation_inputs.get(key, []):
            name = e["task"]
            full = key == "study5_tasks" and name not in prefix_tasks
            expected[name] = {"dataset": e["dataset"], "subset": e["subset"], "split": e["split"],
                              "count": int(e["count"]), "revision": e["revision"], "full": full,
                              "cache_dir": str(Path(home) / sub), "group": key}
    if set(expected) != set(task_revisions):
        problems.append(f"task lists differ: only in evaluation_inputs {sorted(set(expected) - set(task_revisions))}, "
                        f"only in task_revisions {sorted(set(task_revisions) - set(expected))}")
    for name, e in expected.items():
        if name in task_revisions and task_revisions[name] != e["revision"]:
            problems.append(f"{name}: revision differs between Omar's two files")
    return expected, problems


def check_task(name: str, exp: dict, act: dict) -> list[str]:
    """Compare what was loaded with what Omar used. Returns a list of problems (empty = match)."""
    p = []
    for field in ("dataset", "subset", "split", "revision"):
        a, e = act.get(field), exp.get(field)
        if (a or None) != (e or None):
            p.append(f"{name}: {field} is {a!r}, Omar used {e!r}")
    files = act.get("cache_files") or []
    if not files:
        p.append(f"{name}: no cache files, so the data was not loaded from Omar's cache")
    elif not all(exp["revision"] in f and os.path.realpath(f).startswith(os.path.realpath(exp["cache_dir"]))
                 for f in files):
        p.append(f"{name}: data files are not all in {exp['cache_dir']} at revision {exp['revision'][:10]}")
    n, want = act.get("count", -1), exp["count"]
    if exp["full"] and n != want:
        p.append(f"{name}: {n} questions, Omar used the full split of {want}")
    if not exp["full"] and n < want:
        p.append(f"{name}: only {n} questions, Omar used the first {want}")
    return p


def check_records(records_lines, get_doc, digest) -> dict:
    """Compare each RQ 4.1 record's content_hash with the digest of our question at the same doc_id."""
    out = {}
    for line in records_lines:
        if not line.strip():
            continue
        r = json.loads(line)
        task, eid = r["task"], int(r["example_id"])
        s = out.setdefault(task, {"checked": 0, "matched": 0, "mismatched": [], "missing": []})
        s["checked"] += 1
        doc = get_doc(task, eid)
        if doc is None:
            s["missing"].append(eid)
        elif digest(doc) == r["content_hash"]:
            s["matched"] += 1
        else:
            s["mismatched"].append(eid)
    return out


# ----------------------------------------------------------------------------- loading (Pegasus)
def load_pinned(expected: dict):
    """Load every task at its pinned revision from Omar's cache, offline. Returns {name: task}."""
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml
    manager = TaskManager()
    specs = []
    for name, e in expected.items():
        cfg = dict(load_yaml(manager.task_index[name].yaml_path))  # complete installed template
        cfg["dataset_kwargs"] = {**(cfg.get("dataset_kwargs") or {}),
                                 "revision": e["revision"], "cache_dir": e["cache_dir"]}
        specs.append(cfg)
    loaded = manager.load(specs)
    if loaded["groups"] or set(loaded["tasks"]) != set(expected):
        raise SystemExit("lm-eval returned groups or a different task list")
    return loaded["tasks"]


def describe(task) -> dict:
    cfg = task.config
    split = cfg.test_split if task.has_test_docs() else cfg.validation_split
    raw = task.dataset[split]
    return {"dataset": cfg.dataset_path, "subset": cfg.dataset_name, "split": split,
            "revision": (cfg.dataset_kwargs or {}).get("revision"),
            "cache_files": [f["filename"] for f in getattr(raw, "cache_files", [])],
            "count": len(task.eval_docs)}


def build_index(tasks: dict, tok, out: Path) -> list:
    """Run Seth's own extraction and index builder on the pinned tasks (one rule for every scan).

    Seth's lm_eval_items() asks lm-eval for tasks by name; we answer with the pinned ones.
    """
    import lm_eval.tasks as lm_tasks
    import build_test_index as seth
    lm_tasks.get_task_dict = lambda names, manager=None: {n: tasks[n] for n in names}
    items = list(seth.lm_eval_items(sorted(tasks)))
    seth.build(items, tok, out)
    return items


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evaluation-inputs", required=True, help="Omar's evaluation_inputs.json")
    ap.add_argument("--task-revisions", required=True, help="Omar's task_revisions.json")
    ap.add_argument("--tokenizer", required=True, help="class .model file (same as Team 1's shards)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", nargs="*", default=[], help="RQ 4.1 records.jsonl files for the per-question check")
    ap.add_argument("--prefix-tasks", default="hellaswag",
                    help="Study 5 tasks Omar used only the first N questions of (MMLU is always first N)")
    a = ap.parse_args(argv)

    os.environ["HF_DATASETS_OFFLINE"] = "1"   # never download: only Omar's pinned files
    os.environ["HF_HUB_OFFLINE"] = "1"
    ev_path, rev_path = Path(a.evaluation_inputs), Path(a.task_revisions)
    expected, problems = expected_tasks(json.loads(ev_path.read_text()), json.loads(rev_path.read_text()),
                                        set(filter(None, a.prefix_tasks.split(","))))
    tasks = load_pinned(expected)

    per_task = {}
    for name, exp in sorted(expected.items()):
        act = describe(tasks[name])
        issues = check_task(name, exp, act)
        problems += issues
        per_task[name] = {"expected": {k: exp[k] for k in ("dataset", "subset", "split", "revision", "count", "full")},
                          "loaded_count": act["count"], "problems": issues}

    from gw1b.rq41_records import digest
    docs = {name: t.eval_docs for name, t in tasks.items()}
    get_doc = lambda t, i: docs[t][i] if t in docs and 0 <= i < len(docs[t]) else None  # noqa: E731
    records = {}
    for rp in a.records:
        with open(rp, encoding="utf-8") as f:
            res = check_records(f, get_doc, digest)
        records[rp] = res
        for task, s in res.items():
            if s["mismatched"] or s["missing"]:
                problems.append(f"{rp}: {task} {len(s['mismatched'])} mismatched, {len(s['missing'])} missing")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"ok": not problems, "problems": problems,
              "omar_files": {"evaluation_inputs.json": sha256(ev_path), "task_revisions.json": sha256(rev_path)},
              "tokenizer_sha256": sha256(Path(a.tokenizer)), "offline": True,
              "rule": "same version + subset + split + lm-eval doc_id as RQ 4.1; first-N tasks join on their first N",
              "tasks": per_task, "records_check": records}
    if problems:
        (out / "check_report.json").write_text(json.dumps(report, indent=1))
        for line in problems:
            print("MISMATCH", line)
        raise SystemExit(f"{len(problems)} problem(s); no index written. See {out}/check_report.json")

    from gw1b.tokenizer import Tokenizer
    items = build_index(tasks, Tokenizer(a.tokenizer), out)
    report["total_items"] = len(items)
    (out / "check_report.json").write_text(json.dumps(report, indent=1))
    checked = sum(s["checked"] for r in records.values() for s in r.values())
    print(f"ALL CHECKS PASSED: {len(expected)} tasks, {len(items)} questions; "
          f"{checked} questions matched RQ 4.1 records one by one. Wrote {out}")


if __name__ == "__main__":
    main()
