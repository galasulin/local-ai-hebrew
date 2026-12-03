"""Ollama benchmark on this machine: TTFT (streaming), generation tokens/sec, prompt tokens/sec, load time, VRAM.
Talks only to http://127.0.0.1:11434. Prints JSON lines + a summary."""
import json, subprocess, time, urllib.request, statistics, sys
URL = "http://127.0.0.1:11434"
MODELS = ["qwen3.5:9b", "qwen2.5-coder:7b"]
PROMPTS = {
  "he_summary": "סכם בשלוש נקודות קצרות, בעברית, למה כדאי לגבות שרת SQL כל לילה ולבדוק שחזור פעם בחודש.",
  "en_code": "Write a PowerShell function that lists Windows services set to Automatic that are not running, with name and display name. Code only.",
}
def post(path, body, stream=False):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)
def vram():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    u, t, g = [x.strip() for x in out.split(",")]; return int(u), int(t), int(g)
def ps():
    with urllib.request.urlopen(URL + "/api/ps", timeout=30) as r: return json.loads(r.read())
def unload(m):
    post("/api/generate", {"model": m, "keep_alive": 0}).read(); time.sleep(3)
rows = []
base_vram = None
for m in MODELS:
    for other in MODELS: unload(other)
    base_vram = vram()[0]
    for pk, prompt in PROMPTS.items():
        for run in range(1, 4):
            body = {"model": m, "prompt": prompt, "stream": True, "options": {"temperature": 0.2, "num_predict": 300, "seed": 7}}
            if m.startswith("qwen3"): body["think"] = False
            t0 = time.perf_counter(); ttft = None; final = None; peak = 0
            with post("/api/generate", body, stream=True) as r:
                for line in r:
                    if not line.strip(): continue
                    d = json.loads(line)
                    if ttft is None and d.get("response"): ttft = time.perf_counter() - t0
                    if d.get("done"): final = d
                    if len(rows) % 1 == 0 and d.get("response") and (time.perf_counter() - t0) % 1 < 0.05: peak = max(peak, vram()[0])
            wall = time.perf_counter() - t0
            used, total, util = vram(); peak = max(peak, used)
            p = ps()["models"]; info = next((x for x in p if x["name"] == m), {})
            row = {"model": m, "prompt": pk, "run": run, "ttft_s": round(ttft, 3), "wall_s": round(wall, 2),
                   "gen_tokens": final["eval_count"], "gen_tok_s": round(final["eval_count"] / (final["eval_duration"] / 1e9), 1),
                   "prompt_tokens": final.get("prompt_eval_count"), "prompt_tok_s": round(final["prompt_eval_count"] / (final["prompt_eval_duration"] / 1e9), 1) if final.get("prompt_eval_duration") else None,
                   "load_s": round(final.get("load_duration", 0) / 1e9, 2), "vram_used_mib": peak, "vram_idle_mib": base_vram, "vram_total_mib": total,
                   "model_size_vram_gib": round(info.get("size_vram", 0) / 2**30, 2), "model_size_gib": round(info.get("size", 0) / 2**30, 2),
                   "quant": info.get("details", {}).get("quantization_level"), "params": info.get("details", {}).get("parameter_size"), "ctx": info.get("context_length")}
            rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
    unload(m)
print("SUMMARY")
for m in MODELS:
    for pk in PROMPTS:
        r = [x for x in rows if x["model"] == m and x["prompt"] == pk]
        warm = [x for x in r if x["run"] > 1]
        print(json.dumps({"model": m, "prompt": pk, "gen_tok_s_median": statistics.median(x["gen_tok_s"] for x in r),
              "ttft_cold_s": r[0]["ttft_s"], "ttft_warm_median_s": statistics.median(x["ttft_s"] for x in warm),
              "vram_peak_mib": max(x["vram_used_mib"] for x in r), "vram_idle_mib": r[0]["vram_idle_mib"],
              "model_in_vram_gib": r[-1]["model_size_vram_gib"], "model_total_gib": r[-1]["model_size_gib"], "quant": r[-1]["quant"], "params": r[-1]["params"], "ctx": r[-1]["ctx"]}, ensure_ascii=False))
