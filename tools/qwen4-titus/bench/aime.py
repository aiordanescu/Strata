#!/usr/bin/env python3
"""AIME 2025 (MathArena/aime_2025, 30 problems, integer answers 0-999): stock vs looped on ONE Strata server started
with --loop-adapter (stdlib only).

Each problem runs once per arm, interleaved, with the same seed: loop_passes=1 (the exact stock single-pass bypass)
and loop_passes=T (the loaded --loop-passes).  Thinking on, the model card's thinking sampling (temperature 1.0,
top_p 0.95, top_k 20), thinking_budget BUDGET, max_tokens BUDGET + 2048.  Graded on the last integer of the answer
(after "ANSWER:" when present).  Resumable: rows already in OUT.json are skipped.

Usage: aime.py CONFIG.json aime25.jsonl T OUT.json [BUDGET=16384] [ARMS=1,T]
"""
import json, os, re, sys, time, urllib.request

cfg_path, data_path, T, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
BUDGET = int(sys.argv[5]) if len(sys.argv) > 5 else 16384
ARMS = [int(a) for a in sys.argv[6].split(",")] if len(sys.argv) > 6 else [1, T]
cfg = json.load(open(cfg_path))
KEY, MODEL = cfg.get("api_key", ""), cfg.get("model_name", "qwen4")
BASE = os.environ.get("BASE", "http://127.0.0.1:8081/v1")
PROMPT = ("Solve the following competition math problem. The answer is an integer from 0 to 999. Reason it through, "
          "then give the final answer on the last line in the form 'ANSWER: <integer>'.\n\n{q}")


def ask(q, passes, seed):
    body = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT.format(q=q)}], "max_tokens": BUDGET + 2048,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed, "loop_passes": passes, "thinking_budget": BUDGET}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        j = json.load(r)
    return j, time.time() - t


def num(s):
    s = (s or "").replace(",", "")
    m = re.findall(r"ANSWER:\s*\**\s*(-?\d+)", s) or re.findall(r"\\boxed\{(-?\d+)\}", s) or re.findall(r"-?\d+", s)
    return int(m[-1]) if m else None


rows = [json.loads(l) for l in open(data_path)]
res = json.load(open(out_path)) if os.path.exists(out_path) else []
done = {(x["i"], x["passes"]) for x in res}
for i, r in enumerate(rows):
    for passes in ARMS:
        if (i, passes) in done:
            continue
        j, wall = ask(r["problem"], passes, 2000 + i)
        msg, t, u = j["choices"][0]["message"], j.get("timings", {}), j.get("usage", {})
        pred = num(msg.get("content"))
        res.append({"i": i, "passes": passes, "gold": int(r["answer"]), "pred": pred, "ok": pred == int(r["answer"]),
                    "completion_tokens": u.get("completion_tokens"),
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "finish": j["choices"][0].get("finish_reason"), "decode_tps": t.get("predicted_per_second"),
                    "wall_s": round(wall, 1)})
        print(json.dumps(res[-1]), flush=True)
        json.dump(res, open(out_path, "w"), indent=1)

for passes in ARMS:
    a = [x for x in res if x["passes"] == passes]
    if not a:
        continue
    acc = sum(x["ok"] for x in a)
    capped = sum(1 for x in a if x["finish"] == "length" or (x["reasoning_tokens"] or 0) >= BUDGET - 8)
    mt = sum(x["completion_tokens"] or 0 for x in a) / len(a)
    tps = sum(x["decode_tps"] or 0 for x in a) / len(a)
    print(f"loop_passes={passes}: {acc}/{len(a)} correct, {capped} capped, mean completion tokens {mt:.0f}, "
          f"mean decode {tps:.1f} tok/s, total wall {sum(x['wall_s'] for x in a):.0f} s")
