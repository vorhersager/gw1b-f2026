# Team 4 — Pretraining contamination scan (scan A)

Checks every question of the seven suite benchmarks against all of Team 1's pretraining shards
(272 files, 26.72B tokens) and reports which questions appear in the training data.

**Rule.** A question is *flagged* if any run of 13 tokens in a row (a 13-gram) from the question
also appears in the shards. The share of the question's 13-grams found (`frac_matched`) is
reported too, so a stricter threshold can be applied later without rescanning. Overlap is a
warning, not proof of memorization.

The test index and the 13-gram hash are Seth's (`team4/rq42_sft/overlap/`), the same ones the
SFT scan uses, so the team has one definition of overlap and one index.

## Files

| File | What it does |
| --- | --- |
| `scan_shards.py` | Scans one slice of the shards (`--part K/N`); writes `hits.partK.npz` and `summary.partK.json` |
| `merge_flags.py` | Checks every part finished with the same index, then writes `flags.jsonl`, `summary.json`, `top_matches.txt` |
| `build_pinned_index.py` | Builds the FINAL index from Omar's pinned benchmark versions and caches (offline), checks it against his `evaluation_inputs.json` (and, question by question, against RQ 4.1 `records.jsonl` files); writes `check_report.json` as proof |
| `test_scan_shards.py` | 13 tests on fake data in the real formats: planted copy, chunk edge, clean shard, short question, brute-force agreement, dropped hashes, refusals, positive control passes / fails on a tokenizer mismatch, pinned-index checks, per-question record check, pinned tasks reach Seth's extraction |
| `planted_check.py` | Positive control on REAL data: plants two real benchmark questions in a copy of a real shard; the scan must find them |
| `submit_scan.sh` | Submits the N parts as `gw1b run --cpu` jobs |

## Steps (run from the root of your clone of the team fork, on Pegasus)

```bash
export C=$GW1B_SCRATCH/users/$USER/contamination
TOK=<tokenizer .model path from Team 1's manifest.json>
TASKS=<the seven suite tasks, comma-separated, exactly as lm-eval names them>
```

**1. Build the FINAL test index from Omar's pinned versions** (CPU job; reads his caches offline):
```bash
O=$C/omar-handoff          # your copy of Omar's dataset_revisions/task_revisions/evaluation_inputs .json
P=/scratch/gw1b-class/users/g37693783/rq41_outputs/real-pilot-20261028-fb664b0
gw1b run --cpu --cpus 4 --mem 16G --time 2:00:00 --name contam-index-final -- \
  team4/contamination/build_pinned_index.py --evaluation-inputs $O/evaluation_inputs.json \
  --task-revisions $O/task_revisions.json --tokenizer "$TOK" --out $C/index-final \
  --records $P/step-1000/records.jsonl
```
Expect `ALL CHECKS PASSED: 65 tasks, … questions; 1500 questions matched RQ 4.1 records one by one`.
Any `MISMATCH` line means the question lists differ: no index is written; read `$C/index-final/check_report.json`.
Use `$C/index-final` as `--index`/`INDEX` in every later step. (Seth's `build_test_index.py`, which loads
today's versions, was only used for the provisional index.)

**2. Run the tests** (seconds; CPU job, never on the login node):
```bash
gw1b run --cpu --time 0:20:00 --name contam-tests -m pytest -q team4/contamination/test_scan_shards.py
```
Expect `13 passed`.

**2b. Positive control on real data** (must pass before the full scan; a few minutes of CPU):
```bash
SHARD1=$(ls /scratch/gw1b-class/teams/team1/data/fineweb-edu-100BT-34f-bpe32k/train/*.bin | head -1)
gw1b run --cpu --cpus 2 --mem 8G --time 0:30:00 --name contam-plant team4/contamination/planted_check.py \
  make --tokenizer "$TOK" --shard "$SHARD1" --out $C/planted
```
When it finishes, scan and merge that one file, then check:
```bash
gw1b run --cpu --cpus 2 --mem 4G --time 0:20:00 --name contam-plant-scan team4/contamination/scan_shards.py \
  --index $C/index-final --shards "$C/planted/planted_000000.bin" --out $C/planted/hits
# after that job ends:
gw1b run --cpu --cpus 2 --mem 8G --time 0:20:00 --name contam-plant-merge team4/contamination/merge_flags.py \
  --index $C/index-final --hits $C/planted/hits --out $C/planted/merged
# after that job ends (reads two small files):
gw1b run --cpu --time 0:10:00 --name contam-plant-check team4/contamination/planted_check.py \
  check --planted $C/planted/planted.json --flags $C/planted/merged/flags.jsonl
```
Expect two `PASS` lines and `POSITIVE CONTROL PASSED`. A `FAIL` means the index and the shards
disagree (tokenizer, text extraction or task names): stop and fix that first, because the full
scan would report "clean" without being able to see anything.

**3. Time one real shard:**
```bash
gw1b run --cpu --cpus 2 --mem 4G --time 0:30:00 --name contam-timing team4/contamination/scan_shards.py \
  --index $C/index-final --shards "/scratch/gw1b-class/teams/team1/data/fineweb-edu-100BT-34f-bpe32k/train/*.bin" \
  --out $C/timing --limit-files 1
```
Off-cluster this took ~21 s and ~0.7 GB for a 98M-token shard. If Pegasus is much slower, raise `NPARTS`.

**4. Submit the full scan** (8 jobs by default, ~12 min each at the measured speed):
```bash
INDEX=$C/index-final OUT=$C/hits bash team4/contamination/submit_scan.sh
squeue -u $USER
```

**4b. Also scan the class data** that the 100M models were trained on (Team 3's 100M runs and the
RQ 4.2 pilot use `/scratch/gw1b-class/data/fineweb-edu-10B`, not Team 1's shards). Same index, other shards:
```bash
SHARDS="/scratch/gw1b-class/data/fineweb-edu-10B/train/*.bin" NPARTS=4 \
  INDEX=$C/index-final OUT=$C/hits-10B bash team4/contamination/submit_scan.sh
```

**5. Merge** once every part has finished (`--after a:b:c` on `gw1b run` waits for several jobs):
```bash
gw1b run --cpu --cpus 2 --mem 16G --time 0:30:00 --name contam-merge -- team4/contamination/merge_flags.py \
  --index $C/index-final --hits $C/hits --out $C/merged --tokenizer "$TOK"
gw1b run --cpu --cpus 2 --mem 16G --time 0:30:00 --name contam-merge-10B -- team4/contamination/merge_flags.py \
  --index $C/index-final --hits $C/hits-10B --out $C/merged-10B --tokenizer "$TOK"
```

**6. Review stock phrasing.** Open `$C/merged/top_matches.txt`. If a frequent 13-gram is generic
wording rather than a leaked question, put its hash (third column) in `$C/drop.txt`, one per
line, write down why, and rerun step 5 with `--drop-hashes $C/drop.txt`.
In the Dec 1 run all of the 20 most frequent matches were stock phrasing ("the 1960s and 1970s",
"0,000,000,000", "1, 2, 3, 4, 5", a run of "#"). They inflate the "any match" count but cannot reach
half of a question, so we report the ≥50% count and did not need a drop list.

## Outputs

`flags.jsonl`: one line per question, in lm-eval order, so it joins RQ 4.1's per-question records on `(task, doc_id)`:
```json
{"task": "arc_easy", "doc_id": 17, "n_ngrams": 24, "matched_ngrams": 3, "frac_matched": 0.125,
 "n_hits": 5, "flagged": true, "short": false, "shards": ["train_000041.bin"],
 "example": {"shard": "train_000041.bin", "pos": 81234567}}
```
`summary.json`: per benchmark: items, short (under 13 tokens, undetectable), flagged, flagged at ≥50% of 13-grams, flagged %.

## Results (Dec 1, 2026)

Final index: 65 tasks, 37,390 questions, all checks against RQ 4.1 passed (1,500 pilot questions matched
one by one). Positive control on the final index: PASS (93% and 88% of planted 13-grams found).
Outputs on Pegasus (readable by the class group):
`/scratch/gw1b-class/users/g47825684/contamination/merged/` (Team 1 data) and `.../merged-10B/` (class data).

**Reporting rule:** a question counts as contaminated when `frac_matched >= 0.5` (at least half of its
13-grams appear in the training data). "Any match" is reported only alongside, because single matches
are mostly stock phrases.

| Benchmark | Questions | Too short | ≥50%, class 10B data | ≥50%, Team 1 data | Any match, Team 1 |
|---|---|---|---|---|---|
| SciQ | 1,000 | 8 | 141 (14.1%) | 247 (24.7%) | 499 (49.9%) |
| MMLU (57 subjects) | 14,042 | 0 | 108 (0.8%) | 279 (2.0%) | 2,062 (14.7%) |
| HellaSwag | 10,042 | 0 | 50 (0.5%) | 69 (0.7%) | 364 (3.6%) |
| ARC-Easy | 2,376 | 233 | 17 (0.7%) | 17 (0.7%) | 67 (2.8%) |
| PIQA | 1,838 | 272 | 5 (0.3%) | 10 (0.5%) | 35 (1.9%) |
| ARC-Challenge | 1,172 | 64 | 4 (0.3%) | 5 (0.4%) | 31 (2.6%) |
| LAMBADA | 5,153 | 0 | 0 | 0 | 25 (0.5%) |
| OpenBookQA | 500 | 215 | 0 | 0 | 0 |
| WinoGrande | 1,267 | 0 | 0 | 0 | 0 |

SciQ's flagged items match nearly in full (top items 91–92% of 13-grams): its support passages are
textbook-style text that FineWeb-Edu contains. MMLU's ≥50% flags are concentrated in history subjects
(US 100, world 41, European 35 on Team 1 data), whose questions quote well-known documents.
HellaSwag covers the full validation split; RQ 4.1 Study 5 scored doc_id 0–1999.

## Limits to report

- Questions under 13 tokens cannot be detected (`short` in the summary).
- The production run trains on 23B of the 26.72B tokens; `shards` in each flag allows narrowing to shards actually trained on.
- Copies with different wording, spacing or formatting are missed: the rule needs 13 identical tokens in a row.
- Documents are packed with an end-of-text token between them, so a 13-gram can span two documents; a chance match of 13 tokens is very unlikely.
