#!/usr/bin/env python3
"""LiveCodeBench v6 (Titus's 60-problem slice) generation step against an OpenAI-compatible server (stdlib only).

    Talus (loop passes fixed at server start, one arm per run):
        python3 lcb_gen.py --url http://127.0.0.1:8081 --label tt3 --out lcb/tt3.jsonl
    Strata (loop passes per request, both arms interleaved on one server):
        python3 lcb_gen.py --url http://127.0.0.1:8081 --label strata --passes 1,3 --key-config RUNCONFIG.json \
            --out lcb/strata.jsonl

Same protocol as jasontitus/loopedqwen scripts/vllm_eval_v4_six_arm.py's `livecodebench_v6` suite: his prompt, thinking
on at reasoning effort xhigh, temperature 0.6, top_p 0.95, top_k 20, seed 42 + i, max_tokens 28672. Only writes the
model's answers; lcb_grade.py runs them against the tests. Resumable: rows already in the output are skipped.
"""
import argparse, json, pathlib, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8081")
ap.add_argument("--label", required=True)
ap.add_argument("--passes", default="", help="Strata only: comma list of loop_passes values to send per request")
ap.add_argument("--key-config", default="", help="Strata run config holding api_key and model_name")
ap.add_argument("--max-tokens", type=int, default=28672)
ap.add_argument("--effort", default="xhigh")
ap.add_argument("--problems", default=str(pathlib.Path(__file__).with_name("lcb60.jsonl")))
ap.add_argument("--out", required=True)
a = ap.parse_args()

headers = {"Content-Type": "application/json"}
model = None
if a.key_config:
    cfg = json.load(open(a.key_config))
    model = cfg.get("model_name")
    if cfg.get("api_key"):
        headers["Authorization"] = "Bearer " + cfg["api_key"]
arms = [int(p) for p in a.passes.split(",")] if a.passes else [None]


def prompt(item):  # build_lcb_prompt in jasontitus/loopedqwen scripts/eval_public_coding.py (MIT)
    starter = (item.get("starter_code") or "").strip()
    if starter:
        return ("Solve the following programming problem in Python 3. "
                "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
                f"### Problem\n{item['question_content']}\n\n"
                f"### Starter Code\n```python\n{starter}\n```")
    return ("Solve the following competitive programming problem in Python 3, reading from standard input "
            "and writing to standard output. Return only a single ```python code block.\n\n"
            f"### Problem\n{item['question_content']}")


items = [json.loads(l) for l in open(a.problems)]
outp = pathlib.Path(a.out)
outp.parent.mkdir(parents=True, exist_ok=True)
done = set()
if outp.exists():
    for line in outp.read_text().splitlines():
        r = json.loads(line)
        done.add((r["i"], r["passes"]))
with outp.open("a") as f:
    for i, it in enumerate(items):
        for passes in arms:
            if (i, passes) in done:
                continue
            body = {"messages": [{"role": "user", "content": prompt(it)}], "max_tokens": a.max_tokens,
                    "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 42 + i, "reasoning_effort": a.effort}
            if model:
                body["model"] = model
            if passes is not None:
                body["loop_passes"] = passes
            req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=10800) as resp:
                    d = json.load(resp)
            except Exception as e:  # leave the row out so a rerun retries it
                print(a.label, i, passes, "ERROR", repr(e), flush=True)
                time.sleep(20)
                continue
            el = time.time() - t0
            u, tm = d.get("usage", {}), d.get("timings", {})
            rec = {"label": a.label, "i": i, "passes": passes, "question_id": it["question_id"],
                   "difficulty": it["difficulty"], "finish": d["choices"][0].get("finish_reason"),
                   "completion_tokens": u.get("completion_tokens"),
                   "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   "tok_s": tm.get("predicted_per_second"), "elapsed_s": round(el, 1),
                   "content": d["choices"][0]["message"].get("content") or ""}
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(a.label, i, passes, rec["finish"], rec["completion_tokens"], rec["tok_s"], rec["elapsed_s"], flush=True)
print("GEN_DONE", a.label, len(outp.read_text().splitlines()), "rows")
