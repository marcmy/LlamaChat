"""Pure helpers for the stateful interactive Tor Browser MCP server.

No Playwright import at module load time so unit tests run instantly and
mcp-tor-browser/server.py stays well under llama-server's 10s MCP warmup cap.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import urllib.parse
from pathlib import Path
from typing import Any

DEFAULT_SOCKS_HOST = os.environ.get("TOR_SOCKS_HOST", "127.0.0.1")
DEFAULT_SOCKS_PORT = int(os.environ.get("TOR_SOCKS_PORT", "9050"))
DEFAULT_CONTROL_HOST = os.environ.get("TOR_CONTROL_HOST", "127.0.0.1")
DEFAULT_CONTROL_PORT = int(os.environ.get("TOR_CONTROL_PORT", "9051"))
DEFAULT_COOKIE_PATH = os.environ.get(
    "TOR_COOKIE_PATH",
    str(Path(__file__).resolve().parent.parent / "tor-runtime" / "data" / "control_auth_cookie"),
)

FORBIDDEN_SCHEMES = (
    "file:",
    "javascript:",
    "data:",
    "about:",
    "chrome:",
    "moz-extension:",
    "view-source:",
    "ftp:",
)

TOR_FIREFOX_PREFS: dict[str, Any] = {
    "network.proxy.socks_remote_dns": True,
    "network.proxy.failover_direct": False,
    "network.trr.mode": 5,
    "network.dns.disableIPv6": True,
    "network.dns.blockDotOnion": False,
    "network.http.speculative-parallel-limit": 0,
    "network.predictor.enabled": False,
    "media.peerconnection.enabled": False,
    "media.peerconnection.ice.proxy_only": True,
    "network.prefetch-next": False,
    "network.dns.disablePrefetch": True,
    "geo.enabled": False,
    "dom.battery.enabled": False,
    "privacy.resistFingerprinting": True,
    "webgl.disabled": True,
}


def _check_public_host(parsed: urllib.parse.ParseResult) -> None:
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("Invalid URL (missing host).")
    if host in ("localhost", "metadata.google.internal") or host.endswith(".localhost"):
        raise ValueError(f"Blocked local/loopback hostname: {host}")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError(f"Blocked private/loopback/link-local IP: {host}")
    except ValueError as exc:
        if str(exc).startswith("Blocked private"):
            raise


def normalize_url(raw: str) -> str:
    """Validate and normalize a target URL, blocking dangerous/local schemes and non-public IPs."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("URL cannot be empty.")

    lower = text.lower()
    for scheme in FORBIDDEN_SCHEMES:
        if lower.startswith(scheme):
            raise ValueError(f"Blocked URL scheme: {scheme}")

    if "://" in text:
        parsed = urllib.parse.urlparse(text)
        if parsed.scheme.lower() not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r} (only http/https allowed)")
        if not parsed.netloc:
            raise ValueError(f"Invalid URL (missing host): {raw!r}")
        _check_public_host(parsed)
        return text

    host_part = text.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host_only = host_part.split(":", 1)[0].lower()
    if not host_only:
        raise ValueError(f"Invalid URL (missing host): {raw!r}")

    scheme = "http" if host_only.endswith(".onion") else "https"
    candidate = f"{scheme}://{text}"
    parsed = urllib.parse.urlparse(candidate)
    if not parsed.netloc:
        raise ValueError(f"Invalid URL: {raw!r}")
    _check_public_host(parsed)
    return candidate


def check_tor_socks(
    host: str = DEFAULT_SOCKS_HOST,
    port: int = DEFAULT_SOCKS_PORT,
    timeout_s: float = 2.0,
) -> bool:
    """Return True if the Tor SOCKS5 port accepts TCP connections."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _read_control_line(sock: socket.socket, max_bytes: int = 4096) -> str:
    chunks: list[bytes] = []
    total = 0
    while total < max_bytes:
        ch = sock.recv(1)
        if not ch:
            break
        chunks.append(ch)
        total += 1
        if ch == b"\n":
            break
    return b"".join(chunks).decode("ascii", errors="replace").strip()


def send_tor_newnym(
    host: str = DEFAULT_CONTROL_HOST,
    port: int = DEFAULT_CONTROL_PORT,
    cookie_path: str = DEFAULT_COOKIE_PATH,
    timeout_s: float = 5.0,
) -> tuple[bool, str]:
    """Authenticate to Tor ControlPort and request a fresh circuit (SIGNAL NEWNYM)."""
    auth_cmd = 'AUTHENTICATE ""\r\n'
    cpath = Path(cookie_path) if cookie_path else None
    if cpath and cpath.is_file():
        try:
            if cpath.stat().st_size > 256:
                return (False, "Control cookie file exceeds safe size limit (256 B)")
            cookie_hex = cpath.read_bytes().hex()
            if cookie_hex:
                auth_cmd = f"AUTHENTICATE {cookie_hex}\r\n"
        except OSError as exc:
            return (False, f"Failed to read control cookie: {exc}")

    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            sock.sendall(auth_cmd.encode("ascii"))
            auth_reply = _read_control_line(sock)
            if not auth_reply.startswith("250"):
                return (False, f"ControlPort AUTHENTICATE rejected: {auth_reply or 'empty reply'}")

            sock.sendall(b"SIGNAL NEWNYM\r\n")
            nym_reply = _read_control_line(sock)
            try:
                sock.sendall(b"QUIT\r\n")
            except OSError:
                pass

            if not nym_reply.startswith("250"):
                return (False, f"SIGNAL NEWNYM rejected: {nym_reply or 'empty reply'}")
            return (True, "NEWNYM accepted")
    except OSError as exc:
        return (False, f"ControlPort {host}:{port} unavailable: {exc}")


def html_to_clean_markdown(html: str, offset: int = 0, max_chars: int = 12000) -> dict[str, Any]:
    """Strip scripts/styles/svg, convert HTML to link-preserving Markdown, and paginate."""
    from bs4 import BeautifulSoup
    import markdownify

    raw = html or ""
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    md = markdownify.markdownify(str(soup))
    md = re.sub(r"\r\n?", "\n", md)
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md).strip()

    safe_offset = max(0, int(offset))
    safe_max = max(500, min(100000, int(max_chars)))
    total_chars = len(md)
    chunk = md[safe_offset : safe_offset + safe_max]
    next_offset = safe_offset + len(chunk)
    truncated = next_offset < total_chars

    out: dict[str, Any] = {
        "markdown": chunk,
        "offset": safe_offset,
        "returned_chars": len(chunk),
        "total_chars": total_chars,
        "truncated": truncated,
    }
    if truncated:
        out["next_offset"] = next_offset
    return out
