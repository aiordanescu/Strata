#!/usr/bin/env python3
"""Pick the same 60 LiveCodeBench v6 problems as Jason Titus's looped-Qwen4 scorecard (stdlib only).

    python3 lcb_select.py test6.jsonl lcb60_full.jsonl lcb60.jsonl

test6.jsonl is livecodebench/code_generation_lite's v6 file. The selection repeats jasontitus/loopedqwen
scripts/vllm_eval_v4_six_arm.py (MIT) exactly: random.Random(42), problems grouped by difficulty in sorted order, each
group shuffled, round(60 * share) taken, first 60 kept. lcb60_full.jsonl keeps the tests (for lcb_grade.py);
lcb60.jsonl is the slim copy the generation step needs.
"""
import json, random, sys

src, full, slim = sys.argv[1:4]
allrows = [json.loads(l) for l in open(src) if l.strip()]
rng = random.Random(42)
by_diff = {}
for row in allrows:
    by_diff.setdefault(str(row.get("difficulty", "medium")).lower(), []).append(row)
pick = []
for _, rows in sorted(by_diff.items()):
    rc = list(rows)
    rng.shuffle(rc)
    pick.extend(rc[:max(1, round(60 * len(rc) / len(allrows)))])
pick = pick[:60]
with open(full, "w") as f:
    for r in pick:
        f.write(json.dumps(r) + "\n")
with open(slim, "w") as f:
    for r in pick:
        f.write(json.dumps({k: r.get(k) for k in ("question_id", "difficulty", "platform", "question_content",
                                                  "starter_code")}) + "\n")
diff = {}
for r in pick:
    diff[r["difficulty"]] = diff.get(r["difficulty"], 0) + 1
print(len(allrows), "problems in v6;", len(pick), "picked", diff, "first ids", [r["question_id"] for r in pick[:5]])
