#!/usr/bin/env python3
"""Grade lcb_gen.py output against the LiveCodeBench tests (stdlib only). Runs model-written code: use a container.

    docker run --rm --network none -v "$PWD":/w -w /w python:3.12-slim \
        python3 lcb_grade.py lcb60_full.jsonl lcb/tt3.jsonl [more.jsonl ...]

Grading is jasontitus/loopedqwen scripts/eval_public_coding.py's extract_code + grade_livecodebench (MIT, Jason Titus),
copied so the result compares with his scorecard: the last ```python block of the answer, every public and private
test, 12 s for the whole problem (3 s per stdin case), and only answers that finished with "stop" can pass.
Writes <gen>.graded.json and prints one line per arm.
"""
import base64, json, pickle, re, subprocess, sys, tempfile, time, zlib
from pathlib import Path

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
LCB_IMPORTS = (
    "from typing import *\n"
    "import math, sys, os, re, json, bisect, heapq, collections, itertools, functools\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from functools import lru_cache, cache, cmp_to_key\n"
    "from itertools import accumulate, combinations, permutations, product, groupby\n"
    "sys.setrecursionlimit(200000)\n"
)


def extract_code(body):  # the part after </think>; an OpenAI-style server already returns only that as content
    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    s = body.strip()
    return s if ("def " in s or "class Solution" in s or "import " in s or "input(" in s) else None


def decode_lcb_tests(item):
    tests = list(json.loads(item["public_test_cases"]))
    priv_raw = item["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw.encode("utf-8")))))
    tests.extend(priv)
    return tests


def _norm_stdout(s):
    return [line.strip() for line in s.strip().splitlines() if line.strip()]


def grade_livecodebench(item, code, timeout_s=12.0):
    if not code:
        return False
    tests = decode_lcb_tests(item)
    if not tests:
        return False
    if tests[0].get("testtype", "stdin") == "functional":
        meta = json.loads(item["metadata"]) if isinstance(item["metadata"], str) else (item["metadata"] or {})
        fn_name = meta.get("func_name")
        if not fn_name:
            return False
        runner = (LCB_IMPORTS + code + "\n\n"
                  + "import json as _json, sys as _sys\n"
                  + "_cases = _json.loads(_sys.stdin.read())\n"
                  + "_sol = Solution() if 'Solution' in globals() else None\n"
                  + f"_fn = getattr(_sol, {fn_name!r}, globals().get({fn_name!r}))\n"
                  + "assert _fn is not None\n"
                  + "for _tc in _cases:\n"
                  + "    _args = [_json.loads(_l) for _l in _tc['input'].splitlines() if _l.strip()]\n"
                  + "    _exp = _json.loads(_tc['output'])\n"
                  + "    _got = _fn(*_args)\n"
                  + "    if isinstance(_got, tuple): _got = list(_got)\n"
                  + "    assert _got == _exp, f'{_got!r} != {_exp!r}'\n")
        try:
            proc = subprocess.run([sys.executable, "-c", runner], input=json.dumps(tests), capture_output=True,
                                  text=True, timeout=timeout_s)
            return proc.returncode == 0
        except Exception:
            return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(LCB_IMPORTS + code + "\n")
        script_path = tf.name
    try:
        deadline = time.perf_counter() + timeout_s
        for tc in tests:
            rem = deadline - time.perf_counter()
            if rem <= 0.1:
                return False
            proc = subprocess.run([sys.executable, script_path], input=tc["input"], capture_output=True, text=True,
                                  timeout=min(3.0, rem))
            if proc.returncode != 0 or _norm_stdout(proc.stdout) != _norm_stdout(tc["output"]):
                return False
        return True
    except Exception:
        return False
    finally:
        Path(script_path).unlink(missing_ok=True)


items = {r["question_id"]: r for r in (json.loads(l) for l in open(sys.argv[1]))}
for gen in sys.argv[2:]:
    rows = [json.loads(l) for l in open(gen)]
    out = []
    for r in rows:
        ok = r["finish"] == "stop" and grade_livecodebench(items[r["question_id"]], extract_code(r["content"]))
        out.append({k: r[k] for k in ("label", "i", "passes", "question_id", "difficulty", "finish",
                                      "completion_tokens", "reasoning_tokens", "tok_s", "elapsed_s")} | {"ok": bool(ok)})
    json.dump(out, open(gen.rsplit(".jsonl", 1)[0] + ".graded.json", "w"), indent=1)
    for passes in sorted({r["passes"] for r in out}, key=lambda p: p or 0):
        a = [r for r in out if r["passes"] == passes]
        bd = {d: f"{sum(r['ok'] for r in a if r['difficulty'] == d)}/{sum(1 for r in a if r['difficulty'] == d)}"
              for d in ("easy", "medium", "hard")}
        tps = [r["tok_s"] for r in a if r["tok_s"]]
        print("GRADED " + json.dumps({
            "file": gen, "label": a[0]["label"], "passes": passes, "pass": sum(r["ok"] for r in a), "n": len(a),
            "by_difficulty": bd, "capped": sum(r["finish"] == "length" for r in a),
            "mean_tokens": round(sum(r["completion_tokens"] or 0 for r in a) / len(a)),
            "mean_tok_s": round(sum(tps) / len(tps), 1) if tps else None,
            "hours": round(sum(r["elapsed_s"] for r in a) / 3600, 2)}))
