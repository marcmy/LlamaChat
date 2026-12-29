from pathlib import Path
import json, os, subprocess, sys

cfg = json.load(open(Path(__file__).resolve().parent / "mcp.json", encoding="utf-8"))["mcpServers"]
name, tool, args = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
s = cfg[name]
p = subprocess.Popen([s["command"]] + s["args"], cwd=s.get("cwd"),
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                     env={**os.environ, **s.get("env", {})})

def send(o):
    p.stdin.write(json.dumps(o) + "\n"); p.stdin.flush()

send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                 "clientInfo": {"name": "t", "version": "1"}}})
p.stdout.readline()
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
      "params": {"name": "describe", "arguments": {"name": tool}}})
print("SCHEMA:", p.stdout.readline()[:900])
send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
      "params": {"name": "execute", "arguments": {"name": tool, "input": args}}})
r = json.loads(p.stdout.readline())
res = r.get("result", r)
print("RESULT:", "".join(c.get("text", "") for c in res.get("content", []))[:1800])
p.kill()