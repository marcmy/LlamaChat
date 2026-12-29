from pathlib import Path
import json, os, subprocess, sys

cfg = json.load(open(Path(__file__).resolve().parent / "mcp.json", encoding="utf-8"))["mcpServers"]
name = sys.argv[1]
call = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
s = cfg[name]
p = subprocess.Popen([s["command"]] + s["args"], cwd=s.get("cwd"),
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, text=True, encoding="utf-8",
                     env={**os.environ, **s.get("env", {})})

def send(o):
    p.stdin.write(json.dumps(o) + "\n"); p.stdin.flush()

send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"protocolVersion": "2024-11-05",
                 "capabilities": {},
                 "clientInfo": {"name": "t", "version": "1"}}})
print("INIT:", p.stdout.readline()[:200].strip())
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
line = p.stdout.readline()
tools = [t["name"] for t in json.loads(line)["result"]["tools"]]
print("TOOLS:", tools)
if call:
    send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": call})
    print("CALL:", p.stdout.readline()[:3000])
p.kill()
err = p.stderr.read()
if err.strip():
    print("STDERR:", err[-1500:])