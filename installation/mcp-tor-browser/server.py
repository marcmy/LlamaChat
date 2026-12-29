"""Stateful interactive Tor Browser MCP server (Playwright Firefox over Tor SOCKS5).

Uses mcp 1.30.0 low-level Server decorators (@server.list_tools / @server.call_tool)
and lazy-imports Playwright only on first browser call so llama-server warmup stays < 1s.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import json
import sys
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types

import tor_helpers as th

# ---------------------------------------------------------------------------
# JS Helpers for DOM Ref Tagging & Set-of-Mark Screenshot Overlay
# ---------------------------------------------------------------------------

JS_COLLECT_ELEMENTS = r"""
([maxElements, filterText]) => {
  // Clear stale refs before restamping
  for (const el of document.querySelectorAll('[data-tor-ref]')) {
    el.removeAttribute('data-tor-ref');
  }
  const selector = [
    'a[href]',
    'button',
    'input',
    'textarea',
    'select',
    '[role="button"]',
    '[role="link"]',
    '[role="textbox"]',
    '[role="combobox"]',
    '[role="tab"]',
    '[role="menuitem"]',
    '[contenteditable="true"]'
  ].join(',');

  const filter = (filterText || '').trim().toLowerCase();
  const candidates = document.querySelectorAll(selector);
  const results = [];
  let ref = 1;

  for (const el of candidates) {
    if (results.length >= maxElements) break;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) {
      continue;
    }
    const rect = el.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1) continue;

    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || '';
    const text = (el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('title') || '')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 120);
    const href = tag === 'a' ? (el.getAttribute('href') || '').slice(0, 200) : '';
    const inputType = tag === 'input' ? (el.getAttribute('type') || 'text') : '';
    const placeholder = el.getAttribute('placeholder') || '';
    const val = (tag === 'input' || tag === 'textarea' || tag === 'select') && inputType.toLowerCase() !== 'password'
      ? String(el.value || '').slice(0, 100)
      : '';
    const disabled = Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');

    if (filter) {
      const hay = `${text} ${href} ${placeholder} ${role} ${tag}`.toLowerCase();
      if (!hay.includes(filter)) continue;
    }

    el.setAttribute('data-tor-ref', String(ref));
    const entry = { ref, tag, text, disabled };
    if (role) entry.role = role;
    if (href) entry.href = href;
    if (inputType) entry.type = inputType;
    if (placeholder) entry.placeholder = placeholder;
    if (val) entry.value = val;
    results.push(entry);
    ref++;
  }
  return results;
}
"""

JS_ADD_ANNOTATIONS = r"""
() => {
  const old = document.getElementById('__tor_mcp_overlay__');
  if (old) old.remove();

  const container = document.createElement('div');
  container.id = '__tor_mcp_overlay__';
  container.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647;';

  const vw = window.innerWidth;
  const vh = window.innerHeight;
  for (const el of document.querySelectorAll('[data-tor-ref]')) {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1) continue;
    if (rect.bottom < 0 || rect.right < 0 || rect.top > vh || rect.left > vw) continue;

    const badge = document.createElement('div');
    badge.textContent = el.getAttribute('data-tor-ref');
    badge.style.cssText = [
      'position:fixed',
      `left:${Math.max(0, Math.round(rect.left))}px`,
      `top:${Math.max(0, Math.round(rect.top))}px`,
      'background:#dc2626',
      'color:#fff',
      'font:bold 11px/14px monospace',
      'padding:1px 4px',
      'border-radius:3px',
      'border:1px solid #fff',
      'box-shadow:0 1px 2px rgba(0,0,0,0.6)'
    ].join(';');
    container.appendChild(badge);
  }
  document.documentElement.appendChild(container);
}
"""

JS_REMOVE_ANNOTATIONS = r"""
() => {
  const old = document.getElementById('__tor_mcp_overlay__');
  if (old) old.remove();
}
"""

# ---------------------------------------------------------------------------
# Stateful Playwright-over-Tor Session Manager
# ---------------------------------------------------------------------------

TOR_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; rv:140.0) Gecko/20100101 Firefox/140.0"


class TorBrowserSession:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._pages: list[Any] = []
        self._active_idx: int = 0

    def _prune_pages(self) -> None:
        self._pages = [p for p in self._pages if not p.is_closed()]
        if not self._pages:
            self._active_idx = 0
        elif self._active_idx >= len(self._pages):
            self._active_idx = len(self._pages) - 1

    def _on_new_page(self, page: Any) -> None:
        if page not in self._pages:
            self._pages.append(page)

    async def _create_context(self) -> Any:
        context = await self._browser.new_context(
            viewport={"width": 1280, "height": 800},
            locale="en-US",
            timezone_id="UTC",
            ignore_https_errors=False,
            service_workers="block",
            accept_downloads=False,
            user_agent=TOR_USER_AGENT,
        )
        await context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
        )
        context.on("page", self._on_new_page)
        return context

    async def _ensure_browser(self) -> None:
        if not th.check_tor_socks(th.DEFAULT_SOCKS_HOST, th.DEFAULT_SOCKS_PORT):
            raise RuntimeError(
                f"Tor SOCKS5 proxy is not listening on {th.DEFAULT_SOCKS_HOST}:{th.DEFAULT_SOCKS_PORT}. "
                "Launch via start-router.ps1 or start tor.exe first."
            )

        if self._browser is None or not self._browser.is_connected():
            from playwright.async_api import async_playwright

            if self._pw is None:
                self._pw = await async_playwright().start()

            self._browser = await self._pw.firefox.launch(
                headless=True,
                proxy={
                    "server": f"socks5://{th.DEFAULT_SOCKS_HOST}:{th.DEFAULT_SOCKS_PORT}",
                },
                firefox_user_prefs=th.TOR_FIREFOX_PREFS,
            )
            self._context = None
            self._pages = []
            self._active_idx = 0

        if self._context is None:
            self._context = await self._create_context()

    async def _ensure_page(self) -> Any:
        await self._ensure_browser()
        self._prune_pages()
        if not self._pages:
            page = await self._context.new_page()
            if page not in self._pages:
                self._pages.append(page)
            self._active_idx = len(self._pages) - 1
        return self._pages[self._active_idx]

    async def _locate(self, page: Any, ref: Any = None, selector: Any = None, text: Any = None) -> Any:
        if ref is not None:
            return page.locator(f'[data-tor-ref="{int(ref)}"]').first
        if selector:
            return page.locator(str(selector)).first
        if text:
            return page.get_by_text(str(text)).first
        raise ValueError("Specify at least one of: ref, selector, or text.")

    async def goto(self, url: str, wait_until: str = "domcontentloaded", timeout_s: int = 45) -> dict[str, Any]:
        async with self._lock:
            target = th.normalize_url(url)
            page = await self._ensure_page()
            safe_wait = wait_until if wait_until in ("domcontentloaded", "load", "networkidle") else "domcontentloaded"
            safe_timeout = max(5, min(120, int(timeout_s))) * 1000
            resp = await page.goto(target, wait_until=safe_wait, timeout=safe_timeout)
            await page.wait_for_timeout(500)
            title = await page.title()
            text_preview = await page.evaluate(
                "() => (document.body ? document.body.innerText : '').replace(/\\s+/g, ' ').trim().slice(0, 400)"
            )
            return {
                "url": page.url,
                "title": title,
                "status": resp.status if resp is not None else None,
                "tab_index": self._active_idx,
                "tab_count": len(self._pages),
                "preview": text_preview,
            }

    async def elements(self, max_elements: int = 100, filter_text: str = "") -> dict[str, Any]:
        async with self._lock:
            page = await self._ensure_page()
            safe_max = max(1, min(200, int(max_elements)))
            items = await page.evaluate(JS_COLLECT_ELEMENTS, [safe_max, str(filter_text or "")])
            return {
                "url": page.url,
                "title": await page.title(),
                "count": len(items),
                "elements": items,
            }

    async def extract(self, selector: str | None = None, offset: int = 0, max_chars: int = 12000) -> dict[str, Any]:
        async with self._lock:
            page = await self._ensure_page()
            if selector:
                html = await page.locator(str(selector)).first.evaluate("el => el.outerHTML")
            else:
                html = await page.evaluate(
                    """() => {
                      const main = document.querySelector('main, article, [role="main"]');
                      return main ? main.innerHTML : (document.body ? document.body.innerHTML : document.documentElement.outerHTML);
                    }"""
                )
            parsed = th.html_to_clean_markdown(html, offset=offset, max_chars=max_chars)
            return {
                "url": page.url,
                "title": await page.title(),
                **parsed,
            }

    async def screenshot(
        self, full_page: bool = False, annotate: bool = False, quality: int = 75
    ) -> list[types.TextContent | types.ImageContent]:
        async with self._lock:
            page = await self._ensure_page()
            safe_quality = max(30, min(95, int(quality)))
            if annotate:
                await page.evaluate(JS_COLLECT_ELEMENTS, [120, ""])
                await page.evaluate(JS_ADD_ANNOTATIONS)
            try:
                raw_bytes = await page.screenshot(
                    type="jpeg",
                    quality=safe_quality,
                    full_page=bool(full_page),
                )
            finally:
                if annotate:
                    try:
                        await page.evaluate(JS_REMOVE_ANNOTATIONS)
                    except Exception:
                        pass

            metrics = await page.evaluate(
                "() => ({ scroll_y: Math.round(window.scrollY), scroll_height: Math.round(document.documentElement.scrollHeight), vw: window.innerWidth, vh: window.innerHeight })"
            )
            meta = {
                "url": page.url,
                "title": await page.title(),
                "viewport": [metrics["vw"], metrics["vh"]],
                "scroll_y": metrics["scroll_y"],
                "scroll_height": metrics["scroll_height"],
                "annotated": bool(annotate),
                "jpeg_bytes": len(raw_bytes),
            }
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            return [
                types.TextContent(type="text", text=json.dumps(meta)),
                types.ImageContent(type="image", data=b64, mimeType="image/jpeg"),
            ]

    async def click(
        self,
        ref: int | None = None,
        selector: str | None = None,
        text: str | None = None,
        button: str = "left",
        double_click: bool = False,
    ) -> dict[str, Any]:
        async with self._lock:
            page = await self._ensure_page()
            self._prune_pages()
            before_count = len(self._pages)
            locator = await self._locate(page, ref=ref, selector=selector, text=text)
            await locator.scroll_into_view_if_needed(timeout=15000)
            safe_btn = button if button in ("left", "right", "middle") else "left"
            if double_click:
                await locator.dblclick(button=safe_btn, timeout=15000)
            else:
                await locator.click(button=safe_btn, timeout=15000)
            try:
                await page.wait_for_load_state("domcontentloaded", timeout=10000)
            except Exception:
                pass
            await page.wait_for_timeout(400)
            self._prune_pages()
            switched = False
            if len(self._pages) > before_count:
                self._active_idx = len(self._pages) - 1
                page = self._pages[self._active_idx]
                switched = True
            return {
                "url": page.url,
                "title": await page.title(),
                "switched_to_new_tab": switched,
                "tab_index": self._active_idx,
            }

    async def type_text(
        self,
        text: str,
        ref: int | None = None,
        selector: str | None = None,
        clear: bool = True,
        press_enter: bool = False,
    ) -> dict[str, Any]:
        async with self._lock:
            page = await self._ensure_page()
            content = str(text or "")
            if ref is not None or selector:
                locator = await self._locate(page, ref=ref, selector=selector)
                await locator.scroll_into_view_if_needed(timeout=15000)
                if clear:
                    await locator.fill(content, timeout=15000)
                else:
                    await locator.click(timeout=15000)
                    await page.keyboard.type(content)
            else:
                if clear:
                    await page.keyboard.press("Control+a")
                    await page.keyboard.press("Backspace")
                await page.keyboard.type(content)

            if press_enter:
                await page.keyboard.press("Enter")
                try:
                    await page.wait_for_load_state("domcontentloaded", timeout=10000)
                except Exception:
                    pass
                await page.wait_for_timeout(500)

            return {
                "url": page.url,
                "title": await page.title(),
                "typed_chars": len(content),
                "pressed_enter": bool(press_enter),
            }

    async def press(self, key: str) -> dict[str, Any]:
        async with self._lock:
            page = await self._ensure_page()
            await page.keyboard.press(str(key))
            await page.wait_for_timeout(200)
            return {"key": str(key), "url": page.url, "title": await page.title()}

    async def select_option(
        self,
        ref: int | None = None,
        selector: str | None = None,
        value: str | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            page = await self._ensure_page()
            locator = await self._locate(page, ref=ref, selector=selector)
            if value is not None:
                selected = await locator.select_option(value=str(value), timeout=15000)
            elif label is not None:
                selected = await locator.select_option(label=str(label), timeout=15000)
            else:
                raise ValueError("Provide either value or label for select.")
            return {"selected": selected, "url": page.url, "title": await page.title()}

    async def scroll(self, direction: str, amount: int = 600) -> dict[str, Any]:
        async with self._lock:
            page = await self._ensure_page()
            d = str(direction or "down").lower()
            amt = max(50, min(5000, int(amount)))
            if d == "top":
                await page.evaluate("window.scrollTo(0, 0)")
            elif d == "bottom":
                await page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
            elif d == "up":
                await page.evaluate(f"window.scrollBy(0, -{amt})")
            else:
                await page.evaluate(f"window.scrollBy(0, {amt})")
            await page.wait_for_timeout(250)
            return await page.evaluate(
                "() => ({ scroll_y: Math.round(window.scrollY), scroll_height: Math.round(document.documentElement.scrollHeight), viewport_height: window.innerHeight })"
            )

    async def navigate(self, action: str) -> dict[str, Any]:
        async with self._lock:
            page = await self._ensure_page()
            act = str(action or "").lower()
            if act == "back":
                await page.go_back(wait_until="domcontentloaded", timeout=30000)
            elif act == "forward":
                await page.go_forward(wait_until="domcontentloaded", timeout=30000)
            elif act == "reload":
                await page.reload(wait_until="domcontentloaded", timeout=30000)
            else:
                raise ValueError(f"Invalid navigate action: {action!r} (expected back, forward, or reload)")
            await page.wait_for_timeout(300)
            return {"action": act, "url": page.url, "title": await page.title()}

    async def tabs(self, action: str, index: int | None = None, url: str | None = None) -> dict[str, Any]:
        async with self._lock:
            await self._ensure_browser()
            self._prune_pages()
            act = str(action or "list").lower()

            if act == "new":
                page = await self._context.new_page()
                if page not in self._pages:
                    self._pages.append(page)
                self._active_idx = len(self._pages) - 1
                if url:
                    await page.goto(th.normalize_url(url), wait_until="domcontentloaded", timeout=45000)
                    await page.wait_for_timeout(300)
            elif act == "switch":
                if index is None or not (0 <= int(index) < len(self._pages)):
                    raise ValueError(f"Invalid tab index: {index!r}")
                self._active_idx = int(index)
                await self._pages[self._active_idx].bring_to_front()
            elif act == "close":
                if not self._pages:
                    return {"tabs": [], "active_index": 0}
                target_idx = self._active_idx if index is None else int(index)
                if not (0 <= target_idx < len(self._pages)):
                    raise ValueError(f"Invalid tab index: {index!r}")
                await self._pages[target_idx].close()
                self._prune_pages()
            elif act != "list":
                raise ValueError(f"Invalid tabs action: {action!r}")

            items = []
            for idx, p in enumerate(self._pages):
                try:
                    t = await p.title()
                except Exception:
                    t = ""
                items.append({"index": idx, "active": idx == self._active_idx, "url": p.url, "title": t})
            return {"active_index": self._active_idx, "tabs": items}

    async def new_identity(self, verify_tor: bool = True) -> dict[str, Any]:
        async with self._lock:
            # Wipe cookies, storage, and cached state by closing the context
            if self._context is not None:
                try:
                    await self._context.close()
                except Exception:
                    pass
                self._context = None
                self._pages = []
                self._active_idx = 0

            newnym_ok, newnym_msg = th.send_tor_newnym(
                host=th.DEFAULT_CONTROL_HOST,
                port=th.DEFAULT_CONTROL_PORT,
                cookie_path=th.DEFAULT_COOKIE_PATH,
            )
            await self._ensure_browser()
            result: dict[str, Any] = {
                "context_reset": True,
                "newnym_ok": newnym_ok,
                "newnym_message": newnym_msg,
            }

            if verify_tor:
                page = await self._context.new_page()
                if page not in self._pages:
                    self._pages.append(page)
                self._active_idx = len(self._pages) - 1
                try:
                    await page.goto("https://check.torproject.org/api/ip", wait_until="domcontentloaded", timeout=45000)
                    raw = await page.evaluate("() => document.body ? document.body.innerText : ''")
                    parsed = json.loads(raw)
                    result["is_tor"] = bool(parsed.get("IsTor", False))
                    result["exit_ip"] = parsed.get("IP")
                except Exception as exc:
                    result["is_tor"] = False
                    result["verify_error"] = str(exc)

            return result

    async def close(self) -> dict[str, Any]:
        async with self._lock:
            if self._context is not None:
                try:
                    await self._context.close()
                except Exception:
                    pass
                self._context = None
            if self._browser is not None:
                try:
                    await self._browser.close()
                except Exception:
                    pass
                self._browser = None
            if self._pw is not None:
                try:
                    await self._pw.stop()
                except Exception:
                    pass
                self._pw = None
            self._pages = []
            self._active_idx = 0
            return {"closed": True}


SESSION = TorBrowserSession()

# ---------------------------------------------------------------------------
# Tool Definitions (13 tools: 7 read-only + 6 interactive/lifecycle)
# ---------------------------------------------------------------------------

TOOLS: list[types.Tool] = [
    types.Tool(
        name="goto",
        description=(
            "Navigate the persistent Tor Firefox browser to any http/https or .onion URL. "
            "Keeps cookies, JS state, and tabs across calls. Use elements/extract/screenshot "
            "to inspect the page, then click/type to interact."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "http(s) URL or bare .onion / domain."},
                "wait_until": {"type": "string", "enum": ["domcontentloaded", "load", "networkidle"]},
                "timeout_s": {"type": "integer", "minimum": 5, "maximum": 120},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="elements",
        description=(
            "List visible interactive DOM elements (links, buttons, inputs, selects) on the active "
            "Tor browser page and stamp each with a numeric ref for reliable click/type/select calls."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "max_elements": {"type": "integer", "minimum": 1, "maximum": 200},
                "filter_text": {"type": "string", "description": "Optional case-insensitive filter."},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="extract",
        description="Extract the rendered page (or a CSS selector) as clean link-preserving Markdown with pagination.",
        inputSchema={
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "Optional CSS selector to scope extraction."},
                "offset": {"type": "integer", "minimum": 0},
                "max_chars": {"type": "integer", "minimum": 500, "maximum": 100000},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="screenshot",
        description=(
            "Capture a JPEG screenshot of the active Tor browser page. Set annotate=true to overlay "
            "numbered red ref badges matching tor_browser_elements."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "full_page": {"type": "boolean"},
                "annotate": {"type": "boolean"},
                "quality": {"type": "integer", "minimum": 30, "maximum": 95},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="click",
        description="Click an element in the Tor browser by ref (preferred, from elements/screenshot), CSS selector, or visible text.",
        inputSchema={
            "type": "object",
            "properties": {
                "ref": {"type": "integer"},
                "selector": {"type": "string"},
                "text": {"type": "string"},
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "double_click": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="type",
        description="Type text into an input/textarea targeted by ref or CSS selector (or the focused element).",
        inputSchema={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "ref": {"type": "integer"},
                "selector": {"type": "string"},
                "clear": {"type": "boolean"},
                "press_enter": {"type": "boolean"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="press",
        description="Press a keyboard key or shortcut in the Tor browser (e.g. 'Enter', 'Escape', 'Tab', 'PageDown', 'Control+a').",
        inputSchema={
            "type": "object",
            "properties": {
                "key": {"type": "string"},
            },
            "required": ["key"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="select",
        description="Select an option inside a <select> dropdown by value or visible label.",
        inputSchema={
            "type": "object",
            "properties": {
                "ref": {"type": "integer"},
                "selector": {"type": "string"},
                "value": {"type": "string"},
                "label": {"type": "string"},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="scroll",
        description="Scroll the active Tor browser page (down, up, top, or bottom).",
        inputSchema={
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["down", "up", "top", "bottom"]},
                "amount": {"type": "integer", "minimum": 50, "maximum": 5000},
            },
            "required": ["direction"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="navigate",
        description="Navigate browser history (back, forward, or reload).",
        inputSchema={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["back", "forward", "reload"]},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="tabs",
        description="Manage Tor browser tabs: list, new (optionally with url), switch (index), or close (index).",
        inputSchema={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "new", "switch", "close"]},
                "index": {"type": "integer", "minimum": 0},
                "url": {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="new_identity",
        description=(
            "Wipe cookies/storage/cache by resetting the browser context, send SIGNAL NEWNYM to Tor "
            "ControlPort for a fresh circuit, and optionally verify exit status via check.torproject.org."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "verify_tor": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    ),
    types.Tool(
        name="close",
        description="Shut down the headless Tor Firefox browser to free RAM when done browsing.",
        inputSchema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    ),
]

server = Server("mcp-tor-browser")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return TOOLS


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent | types.ImageContent]:
    args = arguments or {}
    if name == "goto":
        res = await SESSION.goto(
            url=args["url"],
            wait_until=args.get("wait_until", "domcontentloaded"),
            timeout_s=args.get("timeout_s", 45),
        )
    elif name == "elements":
        res = await SESSION.elements(
            max_elements=args.get("max_elements", 100),
            filter_text=args.get("filter_text", ""),
        )
    elif name == "extract":
        res = await SESSION.extract(
            selector=args.get("selector"),
            offset=args.get("offset", 0),
            max_chars=args.get("max_chars", 12000),
        )
    elif name == "screenshot":
        return await SESSION.screenshot(
            full_page=bool(args.get("full_page", False)),
            annotate=bool(args.get("annotate", False)),
            quality=int(args.get("quality", 75)),
        )
    elif name == "click":
        res = await SESSION.click(
            ref=args.get("ref"),
            selector=args.get("selector"),
            text=args.get("text"),
            button=args.get("button", "left"),
            double_click=bool(args.get("double_click", False)),
        )
    elif name == "type":
        res = await SESSION.type_text(
            text=args["text"],
            ref=args.get("ref"),
            selector=args.get("selector"),
            clear=bool(args.get("clear", True)),
            press_enter=bool(args.get("press_enter", False)),
        )
    elif name == "press":
        res = await SESSION.press(key=args["key"])
    elif name == "select":
        res = await SESSION.select_option(
            ref=args.get("ref"),
            selector=args.get("selector"),
            value=args.get("value"),
            label=args.get("label"),
        )
    elif name == "scroll":
        res = await SESSION.scroll(
            direction=args["direction"],
            amount=args.get("amount", 600),
        )
    elif name == "navigate":
        res = await SESSION.navigate(action=args["action"])
    elif name == "tabs":
        res = await SESSION.tabs(
            action=args["action"],
            index=args.get("index"),
            url=args.get("url"),
        )
    elif name == "new_identity":
        res = await SESSION.new_identity(verify_tor=bool(args.get("verify_tor", True)))
    elif name == "close":
        res = await SESSION.close()
    else:
        raise ValueError(f"Unknown tool: {name}")

    return [types.TextContent(type="text", text=json.dumps(res))]


def _atexit_cleanup() -> None:
    try:
        asyncio.run(SESSION.close())
    except Exception:
        pass


atexit.register(_atexit_cleanup)


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        try:
            await server.run(read_stream, write_stream, server.create_initialization_options())
        finally:
            await SESSION.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
