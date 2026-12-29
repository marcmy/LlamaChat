#!/usr/bin/env python3
"""
tor-mcp: a dead-simple stdio MCP server for anonymous web + onion research.

Tools exposed to the model (prefixed with the server name by llama.cpp):
  anon_search   - search the clearnet through Tor (DuckDuckGo / Mojeek / Startpage)
  onion_search  - search Ahmia's index of .onion hidden services
  fetch_page    - fetch any http/https/.onion URL through Tor, return readable text

Env:
  TOR_SOCKS       SOCKS proxy for all traffic, default socks5h://127.0.0.1:9050
                  (the 'h' matters: hostname resolution happens inside Tor, which
                  is the only way .onion addresses resolve)
  TOR_STRICT      1 = never fall back to a direct connection (default 1)
  AHMIA_BASE      default https://ahmia.fi  (or the onion mirror, see below)
  USER_AGENT      default a plain Firefox UA

No third-party deps beyond requests[socks]. Speak to it on stdin/stdout, one
JSON-RPC message per line.
"""

import html as htmllib
import ipaddress
import json
import os
import re
import sys
import urllib.parse

TOR_SOCKS = os.environ.get("TOR_SOCKS", "socks5h://127.0.0.1:9050")
TOR_STRICT = os.environ.get("TOR_STRICT", "1") != "0"
AHMIA_BASE = os.environ.get("AHMIA_BASE", "https://ahmia.fi").rstrip("/")
UA = os.environ.get(
    "USER_AGENT",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0",
)
MAX_FETCH_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 5
ALLOWED_CONTENT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml+xml")

try:
    import requests

    HAVE_REQUESTS = True
except Exception:  # pragma: no cover
    HAVE_REQUESTS = False

TIMEOUT = int(os.environ.get("TOR_TIMEOUT", "45"))


# --------------------------------------------------------------------------- #
# plumbing
# --------------------------------------------------------------------------- #
def _validate_target_url(raw_url: str) -> str:
    text = (raw_url or "").strip()
    if not text:
        raise ValueError("URL cannot be empty")
    if "://" not in text:
        text = "http://" + text
    parsed = urllib.parse.urlparse(text)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {scheme!r}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("URL is missing hostname")
    if host in ("localhost", "metadata.google.internal") or host.endswith(".localhost"):
        raise ValueError(f"Blocked local hostname: {host}")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError(f"Blocked non-public IP address: {host}")
    except ValueError as exc:
        if str(exc).startswith("Blocked non-public IP"):
            raise
    return text


def _new_tor_session():
    if TOR_STRICT and not TOR_SOCKS.lower().startswith("socks5h://"):
        raise RuntimeError(f"TOR_STRICT requires socks5h:// proxy, got {TOR_SOCKS!r}")
    s = requests.Session()
    # TR-001: never honor NO_PROXY / HTTP_PROXY / .netrc from environment
    s.trust_env = False
    s.proxies = {"http": TOR_SOCKS, "https": TOR_SOCKS}
    s.headers["User-Agent"] = UA
    return s


def _fetch_with_meta(url, **kw):
    """GET through a fresh Tor session with redirect, IP, Content-Type, and byte-cap checks."""
    if not HAVE_REQUESTS:
        raise RuntimeError("requests not installed: pip install 'requests[socks]'")
    timeout = kw.pop("timeout", TIMEOUT)
    kw.pop("allow_redirects", None)
    cur_url = _validate_target_url(url)
    with _new_tor_session() as sess:
        for _ in range(MAX_REDIRECTS + 1):
            with sess.get(cur_url, timeout=timeout, allow_redirects=False, stream=True, **kw) as r:
                if r.status_code in (301, 302, 303, 307, 308):
                    loc = r.headers.get("Location")
                    if not loc:
                        raise RuntimeError(f"Redirect HTTP {r.status_code} missing Location")
                    cur_url = _validate_target_url(urllib.parse.urljoin(cur_url, loc))
                    continue
                r.raise_for_status()
                ctype = (r.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype and not any(ctype.startswith(p) for p in ALLOWED_CONTENT_TYPES):
                    raise ValueError(f"Disallowed Content-Type: {ctype}")
                chunks = []
                total = 0
                for chunk in r.iter_content(chunk_size=16384):
                    if not chunk:
                        continue
                    room = MAX_FETCH_BYTES - total
                    if room <= 0:
                        break
                    chunks.append(chunk[:room])
                    total += min(len(chunk), room)
                raw_bytes = b"".join(chunks)
                enc = r.encoding or "utf-8"
                try:
                    text = raw_bytes.decode(enc, errors="replace")
                except LookupError:
                    text = raw_bytes.decode("utf-8", errors="replace")
                return text, cur_url
        raise RuntimeError(f"Exceeded max redirects ({MAX_REDIRECTS})")


def fetch(url, **kw):
    """GET through Tor. Raises instead of silently leaking a direct request."""
    text, _final_url = _fetch_with_meta(url, **kw)
    return text


def to_text(raw, limit=8000):
    raw = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</tr>|</h[1-6]>", "\n", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = htmllib.unescape(raw)
    raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
    raw = re.sub(r"\n\s*\n+", "\n\n", raw)
    return raw.strip()[:limit]


def ddg_parse(raw):
    """Parse both html.duckduckgo.com and lite.duckduckgo.com markup."""
    out = []
    for block in re.findall(
        r'<div class="result results_links.*?(?=<div class="result results_links|<div class="nav-links)',
        raw, re.S,
    ):
        m = re.search(r'<a\b[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        s = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        if m:
            out.append({"title": to_text(m.group(2), 200), "url": ddg_unwrap(m.group(1)),
                        "snippet": to_text(s.group(1), 400) if s else ""})
    if out:
        return out
    # lite endpoint: <a rel="nofollow" href="//duckduckgo.com/l/?uddg=.." class='result-link'>
    rows = re.findall(r"<a\b[^>]*class='result-link'[^>]*>(.*?)</a>.*?<td class='result-snippet'>(.*?)</td>",
                      raw, re.S)
    links = re.findall(r"<a\b[^>]*href=\"([^\"]+)\"[^>]*class='result-link'[^>]*>(.*?)</a>", raw, re.S)
    snips = [to_text(s, 400) for _, s in rows]
    for n, (href, title) in enumerate(links):
        out.append({"title": to_text(title, 200), "url": ddg_unwrap(href),
                    "snippet": snips[n] if n < len(snips) else ""})
    return out


def ddg_unwrap(href):
    """html.duckduckgo.com wraps hits in /l/?uddg=<real>&rut=..."""
    if href.startswith("//"):
        href = "https:" + href
    q = urllib.parse.urlparse(href).query
    uddg = urllib.parse.parse_qs(q).get("uddg")
    return uddg[0] if uddg else href


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #
def anon_search(query, engine="duckduckgo", limit=8):
    limit = max(1, min(int(limit), 20))
    out = []
    if engine == "mojeek":
        raw = fetch("https://www.mojeek.com/search?q=" + urllib.parse.quote(query))
        for block in re.findall(r'<li class="r[ "].*?</li>', raw, re.S)[:limit]:
            m = re.search(r'<a href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
            s = re.search(r'<p class="s">([^<]*)</p>', block, re.S)
            if m:
                out.append(
                    {
                        "title": to_text(m.group(2), 200),
                        "url": m.group(1),
                        "snippet": to_text(s.group(1), 400) if s else "",
                    }
                )
    elif engine == "startpage":
        raw = fetch("https://www.startpage.com/sp/search?query=" + urllib.parse.quote(query))
        for block in re.findall(r'<div class="wgl [^"]*".*?</div>\s*</div>', raw, re.S)[:limit]:
            m = re.search(r'href="(https?://[^"]+)"', block)
            t = re.search(r'<span class="wgl-t[^"]*"[^>]*>(.*?)</span>', block, re.S)
            if m:
                out.append(
                    {
                        "title": to_text(t.group(1), 200) if t else "",
                        "url": m.group(1),
                        "snippet": to_text(block, 400),
                    }
                )
    else:  # duckduckgo: html endpoint first, lite endpoint as fallback (html 403s on Tor exits)
        q = urllib.parse.quote(query)
        try:
            out = ddg_parse(fetch("https://html.duckduckgo.com/html/?q=" + q))[:limit]
        except Exception:
            out = []
        if not out:
            out = ddg_parse(fetch("https://lite.duckduckgo.com/lite/?q=" + q))[:limit]
    if not out:
        return f"no results for {query!r} on {engine}"
    return json.dumps({"engine": engine, "results": out}, ensure_ascii=False, indent=1)


def onion_search(query, limit=10):
    """Ahmia - the main indexed search engine for Tor hidden services."""
    limit = max(1, min(int(limit), 30))
    home = fetch(AHMIA_BASE + "/")
    tok = re.search(r'name="([0-9a-zA-Z]+)" value="([0-9a-fA-F]+)"', home)
    url = AHMIA_BASE + "/search/?q=" + urllib.parse.quote(query)
    if tok:  # Ahmia wants its hidden anti-bot field echoed back
        url += f"&{tok.group(1)}={tok.group(2)}"
    raw = fetch(url)
    out = []
    for block in re.findall(r'<li class="result">.*?</li>', raw, re.S)[:limit]:
        m = re.search(r'<h4>\s*<a\b[^>]*?href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        c = re.search(r"<cite>([^<]+)</cite>", block)
        s = re.search(r"<p>(.*?)</p>", block, re.S)
        seen = re.search(r'data-timestamp="([^"]+)"', block)
        if not m:
            continue
        target = m.group(1)
        if "redirect_url=" in target:
            target = urllib.parse.parse_qs(
                urllib.parse.urlparse(target).query
            ).get("redirect_url", [target])[0]
        out.append(
            {
                "onion": c.group(1).strip() if c else "",
                "title": to_text(m.group(2), 200),
                "snippet": to_text(s.group(1), 400) if s else "",
                "last_seen": seen.group(1) if seen else "",
                "url": target,
            }
        )
    if not out and " " in query.strip():
        # Ahmia matches whole words in titles/descriptions and its index is small:
        # a long phrase usually returns nothing, so fall back to the first word.
        return onion_search(query.split()[0], limit)
    if not out:
        return f"Ahmia returned nothing for {query!r}"
    return json.dumps({"index": AHMIA_BASE, "results": out}, ensure_ascii=False, indent=1)


def fetch_page(url, max_chars=8000):
    safe_url = _validate_target_url(url)
    safe_max = max(200, min(int(max_chars), 50000))
    raw, final_url = _fetch_with_meta(safe_url)
    body = to_text(raw, safe_max)
    return json.dumps(
        {"url": safe_url, "final_url": final_url, "text": body},
        ensure_ascii=False,
        indent=1,
    )


TOOLS = {
    "anon_search": (
        "Search the public web anonymously through the Tor network. "
        "Returns title, url and snippet for each hit. engine: duckduckgo (default), mojeek or startpage.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "search terms"},
                "engine": {
                    "type": "string",
                    "enum": ["duckduckgo", "mojeek", "startpage"],
                    "default": "duckduckgo",
                },
                "limit": {"type": "integer", "default": 8, "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
        },
    ),
    "onion_search": (
        "Search Ahmia, the index of Tor hidden services, for .onion addresses. "
        "Returns the onion address, title, description and when the service was last seen. "
        "Use this to find .onion sites, then fetch_page them.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "what to look for in the hidden service index"},
                "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 30},
            },
            "required": ["query"],
        },
    ),
    "fetch_page": (
        "Fetch a page through Tor and return its readable text. Works for normal http/https "
        "URLs and for .onion addresses (pass the bare address or the full http:// URL). "
        "JavaScript-heavy pages come back mostly empty.",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL or bare .onion address"},
                "max_chars": {"type": "integer", "default": 8000},
            },
            "required": ["url"],
        },
    ),
}

HANDLERS = {"anon_search": anon_search, "onion_search": onion_search, "fetch_page": fetch_page}


# --------------------------------------------------------------------------- #
# JSON-RPC / MCP over stdio
# --------------------------------------------------------------------------- #
def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def result(rid, payload):
    send({"jsonrpc": "2.0", "id": rid, "result": payload})


def error(rid, code, msg):
    send({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": msg}})


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        method, rid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        try:
            if method == "initialize":
                result(
                    rid,
                    {
                        "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "tor-mcp", "version": "1.0.0"},
                    },
                )
            elif method == "ping":
                result(rid, {})
            elif method == "tools/list":
                result(
                    rid,
                    {
                        "tools": [
                            {"name": n, "description": d, "inputSchema": s} for n, (d, s) in TOOLS.items()
                        ]
                    },
                )
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                if name not in HANDLERS:
                    error(rid, -32602, f"unknown tool {name}")
                    continue
                try:
                    text = HANDLERS[name](**args)
                    result(rid, {"content": [{"type": "text", "text": text}], "isError": False})
                except Exception as e:
                    result(
                        rid,
                        {
                            "content": [{"type": "text", "text": f"{name} failed: {type(e).__name__}: {e}"}],
                            "isError": True,
                        },
                    )
            elif method and method.startswith("notifications/"):
                pass
            elif rid is not None:
                error(rid, -32601, f"method not found: {method}")
        except Exception as e:  # never die on a bad message
            if rid is not None:
                error(rid, -32603, str(e))


if __name__ == "__main__":
    main()