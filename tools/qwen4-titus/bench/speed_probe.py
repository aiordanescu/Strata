#!/usr/bin/env python3
"""Speed probe for a Strata OpenAI-compatible server (stdlib only): prose and code decode (sampled and greedy), a ~2.5K and a ~36K prompt with a needle, draft acceptance, experts on the card.

Usage: speed_probe.py CONFIG.json LABEL OUT.json [--base http://127.0.0.1:8082/v1]
Env: BENCH_EXTRA (JSON merged into every request, e.g. {"loop_passes": 3}), BENCH_PROMPTS (default prompt_2k,prompt_32k).
The API key is read from CONFIG.json and never printed.
"""
import glob, json, os, random, re, subprocess, sys, time, urllib.request

cfg_path, label, out_path = sys.argv[1:4]
base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "http://127.0.0.1:8082/v1"
CFG = json.load(open(cfg_path))
KEY, MODEL = CFG.get("api_key", ""), CFG.get("model_name", "qwen4")
EXTRA = json.loads(os.environ.get("BENCH_EXTRA", "{}"))
OFF = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}


def post(body, timeout=1800):
    body = {**body, **EXTRA}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode()[:500]}, time.time() - t
    return j, time.time() - t


def mem():
    out = {}
    for f in glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"):
        out["vram_used_mib"] = int(open(f).read()) // 1048576
    m = dict(l.split(":", 1) for l in open("/proc/meminfo"))
    kb = lambda k: int(m[k].split()[0])
    out["ram_used_gib"] = round((kb("MemTotal") - kb("MemAvailable")) / 1048576, 1)
    try:
        pid = subprocess.check_output(["pgrep", "-f", "strata-q4-lite --serve"]).split()[0].decode()
        st = dict(l.split(":", 1) for l in open(f"/proc/{pid}/status"))
        out["engine_rss_gib"] = round(int(st["VmRSS"].split()[0]) / 1048576, 1)
    except Exception:
        pass
    return out


def summary(j, wall):
    if "error" in j:
        return {"error": j}
    t = j.get("timings", {})
    msg = j["choices"][0]["message"]
    return {"wall_s": round(wall, 2), "prompt_n": t.get("prompt_n"), "prompt_tps": t.get("prompt_per_second"), "gen_n": t.get("predicted_n"),
            "decode_tps": t.get("predicted_per_second"), "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
            "content": (msg.get("content") or "")[:400]}


def long_text(n_chars, seed):
    rnd = random.Random(seed)
    files = sorted(glob.glob("/usr/lib/python3*/*.py"))
    rnd.shuffle(files)
    buf, size = [], 0
    for f in files:
        try:
            s = open(f, errors="ignore").read()
        except Exception:
            continue
        buf.append(f"# ===== file {os.path.basename(f)} =====\n" + s)
        size += len(s)
        if size > n_chars:
            break
    return "".join(buf)[:n_chars]


def engine_log_facts():
    out = {}
    try:
        txt = open(CFG["log"], errors="ignore").read()
    except Exception:
        return out
    m = re.findall(r"experts: (\d+) in VRAM \(([\d.]+) GiB\), (\d+) in pinned host memory", txt)
    if m:
        out["experts_vram"], out["experts_vram_gib"], out["experts_host"] = int(m[-1][0]), float(m[-1][1]), int(m[-1][2])
    m = re.findall(r"floor (\d+) MiB", txt)
    if m:
        out["floor_mib"] = int(m[-1])
    m = re.findall(r"MTP: weights (\d+) MiB \(fp32\), experts (\d+) MiB, scratch \+ KV (\d+) MiB", txt)
    if m:
        out["mtp_mib"] = sum(int(x) for x in m[-1])
    return out


R = {"label": label, "engine": engine_log_facts(), "mem_idle": mem(), "tests": {}}
PROSE = ["Story #{n}: write a 450-word short story about a lighthouse keeper and a stray cat. No title.",
         "Essay #{n}: explain in about 450 words how tides work and why there are two high tides a day."]
CODE = ["Task #{n}: write a Python module with an LRU cache class (type hints, docstrings) and pytest unit tests for it. Code only.",
        "Task #{n}: write a C program that reads integers from stdin into a dynamic array, sorts them with its own quicksort, and prints the median. Code only."]
SEEDS = [11, 22]
for kind, prompts in (("prose", PROSE), ("code", CODE)):
    for i, p in enumerate(prompts):
        # sampled, as the server's clients run it (the model card's non-thinking sampling)
        j, w = post({"model": MODEL, "messages": [{"role": "user", "content": p.format(n=1000 + i)}], "max_tokens": 600, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                     "seed": SEEDS[i], **OFF})
        R["tests"][f"{kind}_sampled_{i}"] = summary(j, w)
        # greedy
        j, w = post({"model": MODEL, "messages": [{"role": "user", "content": p.format(n=2000 + i)}], "max_tokens": 600, "temperature": 0, "seed": 1, **OFF})
        R["tests"][f"{kind}_greedy_{i}"] = summary(j, w)

PROMPTS = os.environ.get("BENCH_PROMPTS", "prompt_2k,prompt_32k").split(",")
for name, chars in [x for x in (("prompt_2k", 7000), ("prompt_32k", 138000)) if x[0] in PROMPTS]:
    nonce = random.randint(10**8, 10**9)
    code = random.randint(1000, 9999)
    body = long_text(chars, 12345 if name == "prompt_2k" else 67890)   # the same text for every configuration; the nonce in front defeats the cache
    mid = len(body) // 2
    body = body[:mid] + f"\n# NOTE: the secret vault code is {code}.\n" + body[mid:]
    j, w = post({"model": MODEL, "messages": [{"role": "user", "content": f"Session {nonce}.\n```\n{body}\n```\nWhat is the secret vault code mentioned in a comment above? Reply with only the number."}],
                 "max_tokens": 64, **OFF})
    s = summary(j, w)
    s["needle_ok"] = str(code) in (s.get("content") or "")
    s["mem_after"] = mem()
    R["tests"][name] = s

R["mem_end"] = mem()
T = R["tests"]
def avg(keys, f):
    v = [T[k][f] for k in keys if T.get(k) and T[k].get(f)]
    return round(sum(v) / len(v), 2) if v else None
def acc(keys):
    a = sum(T[k].get("draft_acc") or 0 for k in keys if T.get(k)); n = sum(T[k].get("draft_n") or 0 for k in keys if T.get(k))
    return round(100.0 * a / n, 1) if n else None
dk = [k for k in T if k.startswith(("prose", "code"))]
R["summary"] = {"prose_sampled_tps": avg([k for k in T if k.startswith("prose_sampled")], "decode_tps"), "prose_greedy_tps": avg([k for k in T if k.startswith("prose_greedy")], "decode_tps"),
                "code_sampled_tps": avg([k for k in T if k.startswith("code_sampled")], "decode_tps"), "code_greedy_tps": avg([k for k in T if k.startswith("code_greedy")], "decode_tps"),
                "prompt_2k_tps": (T.get("prompt_2k") or {}).get("prompt_tps"), "prompt_32k_tps": (T.get("prompt_32k") or {}).get("prompt_tps"),
                "needles": [T[k].get("needle_ok") for k in T if k.startswith("prompt_")],
                "drafts_accepted_pct": acc(dk), "drafts_accepted_pct_prose": acc([k for k in dk if k.startswith("prose")]), "drafts_accepted_pct_code": acc([k for k in dk if k.startswith("code")]),
                **R["engine"], "vram_used_mib_end": R["mem_end"].get("vram_used_mib"), "ram_used_gib": R["mem_end"].get("ram_used_gib"), "engine_rss_gib": R["mem_end"].get("engine_rss_gib")}
json.dump(R, open(out_path, "w"), indent=1)
for k, v in T.items():
    print(k, {x: v.get(x) for x in ("prompt_n", "prompt_tps", "gen_n", "decode_tps", "draft_n", "draft_acc", "needle_ok", "error")}, (v.get("content") or "")[:70].replace("\n", " "))
print("SUMMARY", label, json.dumps(R["summary"]))
