from pathlib import Path
import json, os, subprocess, sys

cfg = json.load(open(Path(__file__).resolve().parent / "mcp.json", encoding="utf-8"))["mcpServers"]
key = sys.argv[1]
s = cfg[key]
p = subprocess.Popen([s["command"]] + s["args"], cwd=s.get("cwd"),
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                     env={**os.environ, **s.get("env", {})})

def send(o):
    p.stdin.write(json.dumps(o) + "\n"); p.stdin.flush()

def call(i, tool, args):
    send({"jsonrpc": "2.0", "id": i, "method": "tools/call",
          "params": {"name": tool, "arguments": args}})
    r = json.loads(p.stdout.readline())
    res = r.get("result", r)
    return "".join(c.get("text", "") for c in res.get("content", []))

send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                 "clientInfo": {"name": "t", "version": "1"}}})
p.stdout.readline()
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
out = call(2, "search", {"query": "*"})
print("CATALOG:", out)
for i, (tool, args) in enumerate(json.loads(sys.argv[2]), start=3):
    if isinstance(args, str):
        args = json.loads(args)
    if tool in ("search", "describe", "page"):
        print("EXEC", tool, "->", call(i, tool, args)[:900])
    else:
        print("EXEC", tool, "->", call(i, "execute", {"name": tool, "input": args})[:900])
p.kill()