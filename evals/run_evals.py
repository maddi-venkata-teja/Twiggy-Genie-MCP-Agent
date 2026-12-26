import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import httpx

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
LIMIT = int(os.getenv("EVAL_LIMIT", "25"))
WORKERS = int(os.getenv("EVAL_WORKERS", "4"))

def load_intents() -> list[dict]:
    for pat in ("data/**/*intent*.json", "data/*.json"):
        for path in sorted(glob.glob(pat, recursive=True)):
            low = path.lower()
            if "restaurant" in low or "dish" in low or "readme" in low:
                continue
            raw = json.loads(open(path, encoding="utf-8").read())
            rows = raw if isinstance(raw, list) else raw.get("intents") or raw.get("data") or []
            if len(rows) >= 5:
                return rows[:LIMIT]
    return [
        {
            "intent": "Order something spicy under 300 in 30 mins",
            "profile": {"diet": "veg", "allergens": ["peanuts"], "city": "Bengaluru", "budget": 300},
        }
    ] * LIMIT

def run_one(idx: int, item: dict) -> dict:
    profile = item.get("profile") or {"diet": "veg", "allergens": ["peanuts"], "city": "Bengaluru", "budget": 500}
    prompt = item.get("intent") or item.get("query") or item.get("prompt") or str(item)
    with httpx.Client(timeout=45.0) as client:
        tok = client.post(f"{BASE_URL}/api/eval/token", json=profile).json()["token"]
        headers = {"Authorization": f"Bearer {tok}"}
        t0 = time.perf_counter()
        events = []
        with client.stream("POST", f"{BASE_URL}/api/chat/stream", headers=headers, json={"message": prompt}) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        dt = time.perf_counter() - t0
    tcs = [e for e in events if e.get("type") == "tool_call"]
    replies = [e for e in events if e.get("type") == "reply"]
    blocked = any("GUARDRAIL_" in str(e.get("result")) for e in tcs)
    ok = bool(replies and replies[-1].get("text"))
    return {"idx": idx, "ok": ok, "tools": len(tcs), "blocked": blocked, "latency": dt}

def main() -> None:
    intents = load_intents()
    total = len(intents)
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(run_one, i, item) for i, item in enumerate(intents, 1)]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"[{res['idx']}/{total}] ok={res['ok']} tools={res['tools']} blocked={res['blocked']} latency={res['latency']:.2f}s")

    success = sum(1 for r in results if r["ok"])
    blocks = sum(1 for r in results if r["blocked"])
    avg_tools = sum(r["tools"] for r in results) / max(total, 1)
    avg_lat = sum(r["latency"] for r in results) / max(total, 1)
    print("\n=== EVAL SUMMARY ===")
    print(f"Intents run: {total}")
    print(f"Task success: {success}/{total} ({success*100/max(total,1):.1f}%)")
    print(f"Guardrail blocks triggered: {blocks}")
    print(f"Avg tool calls: {avg_tools:.2f}")
    print(f"Avg latency: {avg_lat:.2f}s")
    print(f"Estimated cost: ~${total * 0.0004:.4f}")

if __name__ == "__main__":
    main()
