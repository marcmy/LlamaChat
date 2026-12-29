from pathlib import Path
import json, os, subprocess, sys, time

cfg = json.load(open(Path(__file__).resolve().parent / "mcp.json", encoding="utf-8"))["mcpServers"]["tor"]
p = subprocess.Popen([cfg["command"]] + cfg["args"], cwd=cfg.get("cwd"),
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                     env={**os.environ, **cfg.get("env", {})})

def send(o):
    p.stdin.write(json.dumps(o) + "\n"); p.stdin.flush()

def call(i, tool, args, cap=1200):
    t = time.time()
    send({"jsonrpc": "2.0", "id": i, "method": "tools/call",
          "params": {"name": tool, "arguments": args}})
    line = p.stdout.readline()
    dt = time.time() - t
    try:
        r = json.loads(line)
    except Exception:
        return dt, "UNPARSEABLE: " + line[:300]
    res = r.get("result", r)
    if "error" in r:
        return dt, "ERROR " + json.dumps(r["error"])[:400]
    txt = "".join(c.get("text", "") for c in res.get("content", []))
    return dt, txt[:cap]

send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                 "clientInfo": {"name": "t", "version": "1"}}})
p.stdout.readline()
send({"jsonrpc": "2.0", "method": "notifications/initialized"})

calls = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [
    ["onion-search:get_sources", {"queries": ["tor onion service directory"]}],
    ["onion-search:get_sources", {"queries": ["pastebin onion"]}],
]
i = 2
for tool, args in calls:
    dt, out = call(i, "execute", {"name": tool, "input": args})
    print("=== %s  %.1fs" % (tool, dt))
    print(out.replace("\n", " ")[:900])
    print()
    i += 1
p.kill()