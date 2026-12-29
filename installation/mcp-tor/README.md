# tor-mcp — anonymous web + .onion search for llama.cpp

Three MCP tools, all traffic through Tor (SOCKS5 on 127.0.0.1:9050):

| tool (as the model sees it) | what it does |
| --- | --- |
| `tor_anon_search` | clearnet search through Tor. DuckDuckGo (html endpoint, falls back to the lite endpoint), or `engine: mojeek` / `startpage` |
| `tor_onion_search` | searches Ahmia, the index of Tor hidden services. Returns onion address, title, description, last-seen |
| `tor_fetch_page` | fetches any http/https/.onion URL through Tor and returns readable text |

## Files
- `tor_mcp.py` — the MCP server (stdio JSON-RPC, needs `requests[socks]`)
- `mcp.json` — llama.cpp MCP config (Cursor-compatible format)
- `start-tor.bat` — runs Tor with `%USERPROFILE%\scoop\persist\tor\torrc`
- `test_mcp.py` / `test_tor.py` — hand-rolled JSON-RPC smoke tests

## Setup
```
scoop install tor
pip install "requests[socks]"
start-tor.bat                      # leave running; wait for "Bootstrapped 100%"
```

## Run llama.cpp
```
llama-server -m model.gguf --jinja -c 32768 ^
  --mcp-servers-config path\to\your\mcp.json ^
  --host 127.0.0.1
```
Tools appear in Llama Chat's MCP servers page and in `GET /tools` as
`tor_anon_search`, `tor_onion_search`, `tor_fetch_page`.

## Notes
- `socks5h` not `socks5`: hostname resolution must happen inside Tor or `.onion`
  addresses will not resolve.
- llama.cpp spawns the server once at startup to list tools, then kills it and
  respawns it per call, so keep Tor running as a daemon and raise `timeout_ms`
  (default 30000 is too short for a cold Tor circuit).
- Ahmia's anti-bot field name changes between requests (`012679`, `4bad66`, ...);
  the server re-reads the homepage each search.
- Ahmia matches whole words and its index is small — short queries work, long
  phrases usually return nothing (the server retries with the first word).
- JS-heavy onion sites come back mostly empty; plain requests cannot run JS.
- Ahmia redacts repeated/banned words in titles with emoji, so titles look spammy.