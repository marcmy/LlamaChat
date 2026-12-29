from pathlib import Path
import json, subprocess, sys, os

env = dict(os.environ)
env["TOR_SOCKS"] = ""          # no Tor running here -> direct, just to validate parsing
env["TOR_TIMEOUT"] = "30"

p = subprocess.Popen(
    [sys.executable, str(Path(__file__).resolve().with_name("tor_mcp.py"))],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, encoding="utf-8", env=env,
)

def call(obj):
    p.stdin.write(json.dumps(obj) + "\n")
    p.stdin.flush()
    return json.loads(p.stdout.readline())

print("init:", call({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                     "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                "clientInfo": {"name": "llama.cpp", "version": "1"}}})["result"]["serverInfo"])
p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
p.stdin.flush()

tools = call({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
print("tools:", [t["name"] for t in tools])

r = call({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
          "params": {"name": "onion_search", "arguments": {"query": "anonymous email", "limit": 3}}})
print("onion_search:", r["result"]["content"][0]["text"][:700])

r = call({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
          "params": {"name": "anon_search", "arguments": {"query": "tor hidden services", "limit": 3}}})
print("anon_search:", r["result"]["content"][0]["text"][:700])

r = call({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
          "params": {"name": "fetch_page", "arguments": {"url": "https://ahmia.fi/about/", "max_chars": 400}}})
print("fetch_page:", r["result"]["content"][0]["text"][:500])

p.stdin.close()
p.wait(timeout=10)
err = p.stderr.read()
print("stderr:", err[:400] if err else "(clean)")