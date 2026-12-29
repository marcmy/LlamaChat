from pathlib import Path
import json, subprocess, sys, os, time

env = dict(os.environ)
env["TOR_SOCKS"] = "socks5h://127.0.0.1:9050"
env["TOR_TIMEOUT"] = "60"

p = subprocess.Popen(
    [sys.executable, str(Path(__file__).resolve().with_name("tor_mcp.py"))],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, encoding="utf-8", env=env,
)

def call(obj):
    t0 = time.time()
    p.stdin.write(json.dumps(obj) + "\n")
    p.stdin.flush()
    r = json.loads(p.stdout.readline())
    return r, round(time.time() - t0, 1)

call({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                 "clientInfo": {"name": "llama.cpp", "version": "1"}}})
p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
p.stdin.flush()

for i, (name, args) in enumerate([
    ("anon_search", {"query": "onion services privacy", "limit": 3}),
    ("onion_search", {"query": "wiki", "limit": 3}),
    ("fetch_page", {"url": "http://juhanurmihxlp77nkq76byazcldy2hlmovfu2epvl5ankdibsot4csyd.onion/", "max_chars": 500}),
], start=2):
    r, secs = call({"jsonrpc": "2.0", "id": i, "method": "tools/call",
                    "params": {"name": name, "arguments": args}})
    txt = r["result"]["content"][0]["text"]
    print(f"--- {name} ({secs}s) ---")
    print(txt[:600])
    print()

p.stdin.close()
p.wait(timeout=10)
err = p.stderr.read()
print("stderr:", err[:300] if err else "(clean)")