"""Element search, inspection, direct actions and waiting on top of UI Automation.

Element references are bound to a window handle, its process id and that process's
start time, plus the element's own role, automation id and name. Every action
re-verifies that identity immediately before the side effect.
"""

from __future__ import annotations

import collections
import itertools
import os
import queue
import random
import re
import string
import threading
import time
from typing import Any, Callable

from cu_errors import ToolError
from uia_actions import ACTION_PATTERN, ACTIONS, WAIT_STATES
from uia_driver import (
    PATTERNS,
    ROLES,
    ComDriver,
    Node,
    ProviderDenied,
    ProviderFailure,
    ProviderTimeout,
    StaleElement,
)
import win32_backend as wb
import winapi as wa

MAX_REFS = 1500
MAX_STUCK_WORKERS = 3
VERIFY_S = 1.5
MAX_VALUE_CHARS = 20000

_ROLE_IDS = {name.lower(): rid for rid, name in ROLES.items()}
_ROLE_ALIASES: dict[str, tuple[str, ...]] = {
    "textbox": ("Edit", "Document"),
    "text field": ("Edit", "Document"),
    "textfield": ("Edit", "Document"),
    "input": ("Edit", "Document", "ComboBox"),
    "field": ("Edit", "Document", "ComboBox"),
    "dropdown": ("ComboBox",),
    "link": ("Hyperlink",),
    "tab": ("Tab", "TabItem"),
    "switch": ("Button", "CheckBox"),
    "toggle": ("Button", "CheckBox"),
    "radio": ("RadioButton",),
    "label": ("Text",),
    "menu item": ("MenuItem",),
    "list item": ("ListItem", "DataItem"),
    "button": ("Button", "SplitButton"),
}

_CONTAINER_ROLES = {"ComboBox", "List", "Tree", "Tab", "DataGrid", "Menu"}
_VALUE_ROLES = {"Edit", "ComboBox", "Document", "Spinner"}
_OPTION_ROLES = [_ROLE_IDS[r] for r in ("listitem", "treeitem", "tabitem", "menuitem", "dataitem", "radiobutton")]
_BROWSERS = {
    "chrome",
    "msedge",
    "msedgewebview2",
    "electron",
    "firefox",
    "brave",
    "opera",
    "vivaldi",
    "chromium",
    "arc",
    "zen",
    "librewolf",
    "waterfox",
    "floorp",
}


def _norm(text: str) -> str:
    return " ".join((text or "").split()).casefold()


def _short(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _lines(text: str) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")


# ---------------------------------------------------------------------------
# Worker: one COM thread, bounded calls, and no late side effects
# ---------------------------------------------------------------------------


class Job:
    """One unit of work. commit() is the only gate to a side effect.

    After the caller gives up, commit() refuses, so a slow job can never act later.
    """

    def __init__(self, fn: Callable[[Any, "Job"], Any]) -> None:
        self.fn = fn
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.cancelled = False
        self.committed = False
        self.app_blocked = False  # the app is still inside the call that performed the action
        self.result: Any = None
        self.error: BaseException | None = None

    def commit(self) -> None:
        with self.lock:
            if self.cancelled:
                raise ToolError("operation_timeout", "Cancelled before anything was changed.")
            self.committed = True


class _Worker(threading.Thread):
    def __init__(self, driver_factory: Callable[[], Any]) -> None:
        super().__init__(name="uia-worker", daemon=True)
        self.jobs: queue.Queue[Job | None] = queue.Queue()
        self.factory = driver_factory
        self.start()

    def run(self) -> None:
        driver = None
        while True:
            job = self.jobs.get()
            if job is None:
                break
            try:
                if driver is None:
                    driver = self.factory()
                job.result = job.fn(driver, job)
            except BaseException as exc:  # reported to the caller
                job.error = exc
            job.done.set()
        if driver is not None:
            try:
                driver.close()
            except Exception:
                pass


class _Entry:
    __slots__ = ("ref", "node", "win")

    def __init__(self, ref: str, node: Node, win: dict[str, Any]) -> None:
        self.ref, self.node, self.win = ref, node, win

    @property
    def hwnd(self) -> int:
        return int(self.win["hwnd"])


class UiaService:
    def __init__(self, driver_factory: Callable[[], Any] = ComDriver) -> None:
        self._factory = driver_factory
        self._lock = threading.Lock()
        self._worker: _Worker | None = None
        self._stuck: list[_Worker] = []
        self._refs: collections.OrderedDict[str, _Entry] = collections.OrderedDict()
        self._by_key: dict[tuple[Any, ...], str] = {}
        # The salt keeps refs from an earlier server process from matching new ones.
        self._salt = "".join(random.choices(string.ascii_lowercase, k=3))
        self._count = itertools.count(1)
        self._last_tree: dict[int, list[tuple[str, str]]] = {}  # hwnd -> (label, full state)

    # -- worker -----------------------------------------------------------

    def run(self, fn: Callable[[Any, Job], Any], timeout: float) -> Any:
        job = Job(fn)
        with self._lock:
            self._stuck = [w for w in self._stuck if w.is_alive()]
            if self._worker is None or not self._worker.is_alive():
                if len(self._stuck) >= MAX_STUCK_WORKERS:
                    raise ToolError(
                        "operation_timeout",
                        f"{len(self._stuck)} earlier UI Automation calls are still blocked by unresponsive apps.",
                        next_step="Wait for the app to respond or ask the user to close it.",
                    )
                self._worker = _Worker(self._factory)
            worker = self._worker
            worker.jobs.put(job)
        if not job.done.wait(timeout):
            with job.lock:
                job.cancelled = True
                committed = job.committed
            with self._lock:
                if self._worker is worker:
                    self._worker = None
                    self._stuck.append(worker)
                    worker.jobs.put(None)  # exits by itself once the blocked call returns
            if committed:
                raise ToolError("outcome_unknown", f"The app did not answer within {timeout:.0f}s after the action was sent.")
            raise ToolError("operation_timeout", f"UI Automation did not answer within {timeout:.0f}s.")
        if job.error is not None:
            raise self._as_tool_error(job.error, job.committed)
        return job.result

    @staticmethod
    def _as_tool_error(exc: BaseException, committed: bool) -> BaseException:
        if isinstance(exc, ProviderDenied):
            return ToolError("permission_denied", "Windows denied access to this control. The app may run as administrator.")
        if committed and isinstance(exc, (StaleElement, ProviderTimeout, OSError)):
            return ToolError("outcome_unknown", "The app stopped answering after the action was sent.")
        if isinstance(exc, StaleElement):
            return ToolError("element_stale", "The element no longer exists.")
        if isinstance(exc, ProviderTimeout):
            return ToolError("operation_timeout", "The app did not answer in time.")
        if isinstance(exc, ProviderFailure):
            code = "element_disabled" if exc.disabled else "unsupported_pattern"
            return ToolError(code, f"The app rejected the request ({exc}).")
        return exc

    # -- references -------------------------------------------------------

    def _remember(self, node: Node, win: dict[str, Any]) -> _Entry:
        key = (win["hwnd"], win["pid"], win["started"], node.runtime_id, node.role, node.aid) if node.runtime_id else None
        with self._lock:
            ref = self._by_key.get(key) if key else None
            entry = self._refs.get(ref) if ref else None
            if entry:
                entry.node, entry.win = node, win
                self._refs.move_to_end(entry.ref)
                return entry
            entry = _Entry(f"{self._salt}{next(self._count)}", node, win)
            self._refs[entry.ref] = entry
            if key:
                self._by_key[key] = entry.ref
            if len(self._refs) > MAX_REFS:
                for _ in range(MAX_REFS // 5):
                    self._refs.popitem(last=False)
                self._by_key = {k: r for k, r in self._by_key.items() if r in self._refs}
            return entry

    def _entry(self, ref: str) -> _Entry:
        with self._lock:
            entry = self._refs.get(str(ref).strip())
        if entry is None:
            raise ToolError("element_stale", f"Unknown or expired ref {ref!r}. Refs do not survive a server restart.")
        return entry

    @staticmethod
    def _window(hwnd: int) -> dict[str, Any]:
        if not wa.is_window(hwnd):
            raise ToolError("window_unavailable", f"Window {hwnd} no longer exists.")
        if wa.is_hung(hwnd):
            raise ToolError("window_unavailable", f"Window {hwnd} is not responding.")
        return wa.identity(hwnd)

    def _verify_window(self, entry: _Entry) -> dict[str, Any]:
        now = self._window(entry.hwnd)
        if (now["pid"], now["started"]) != (entry.win["pid"], entry.win["started"]):
            raise ToolError("window_unavailable", f"Handle {entry.hwnd} now belongs to a different application.")
        entry.win = now
        return now

    def _live(self, drv: Any, entry: _Entry) -> tuple[Node, bool]:
        """Return the current element, re-resolving it once when it was recreated."""
        self._verify_window(entry)
        old = entry.node
        try:
            node = drv.refresh(old)
            if (node.role, node.aid) == (old.role, old.aid):
                return node, False
        except (StaleElement, ProviderFailure):
            pass
        if not (old.name or old.aid):
            raise ToolError("element_stale", "The element is gone and has no name or id to find it again.")
        role = [_ROLE_IDS[old.role.lower()]]
        same = [
            n
            for n in drv.find(drv.root(entry.hwnd), name=old.name or None, exact=True, aid=old.aid or None, roles=role)
            if _norm(n.name) == _norm(old.name)
        ]
        if len(same) != 1:
            raise ToolError("element_stale", f"{old.role} {_short(old.name or old.aid, 60)!r} is gone or no longer unique.")
        return same[0], True

    # -- description ------------------------------------------------------

    @staticmethod
    def actions_for(node: Node) -> list[str]:
        p, acts = node.patterns, []
        if "invoke" in p:
            acts.append("invoke")
        if "toggle" in p:
            acts.append("set_checked")
        if "value" in p and not node.readonly and not node.password:
            acts.append("set_value")
        if "range" in p and not node.number_readonly:
            acts.append("set_number")
        if "selection_item" in p:
            acts.append("select")
        if node.role in _CONTAINER_ROLES and (p & {"expand", "selection"} or (node.role == "ComboBox" and "set_value" in acts)):
            acts.append("choose")
        if "expand" in p and node.expand != 3:
            acts.append("collapse" if node.expand == 1 else "expand")
        if node.can_scroll:
            acts.append("scroll")
        if "scroll_item" in p and node.offscreen:
            acts.append("scroll_into_view")
        if "window" in p:
            acts.append("set_window")
        return acts

    @staticmethod
    def state_of(node: Node) -> dict[str, Any]:
        """Only states that apply; defaults (enabled, visible, not focused) are omitted."""
        p, s = node.patterns, {}
        if "toggle" in p:
            s["checked"] = {0: False, 1: True}.get(node.toggle, "mixed")
        if "selection_item" in p:
            s["selected"] = node.selected
        if "expand" in p and node.expand != 3:
            s["expanded"] = node.expand == 1
        if "range" in p:
            s["number"] = round(node.number, 4)
        if not node.enabled:
            s["enabled"] = False
        if node.offscreen:
            s["visible"] = False
        if node.focused:
            s["focused"] = True
        if node.password:
            s["password"] = True
        elif node.readonly:
            s["read_only"] = True
        return s

    @staticmethod
    def _value(drv: Any, node: Node, limit: int) -> str | None:
        if node.password or "value" not in node.patterns:
            return None
        try:
            return _short(drv.value(node), limit) if limit else drv.value(node)
        except (ProviderFailure, StaleElement):
            return None

    @staticmethod
    def _center(node: Node) -> list[int] | None:
        left, top, w, h = node.rect
        return [left + w // 2, top + h // 2] if w > 0 and h > 0 else None

    def _item(self, drv: Any, entry: _Entry, *, searched: int | None = None, value: bool = True) -> dict[str, Any]:
        node = entry.node
        out: dict[str, Any] = {"ref": entry.ref, "role": node.role}
        if node.name:
            out["name"] = _short(node.name, 100)
        if node.aid:
            out["id"] = _short(node.aid, 60)
        if value and node.role in _VALUE_ROLES:
            val = self._value(drv, node, 120)
            if val:
                out["value"] = val
        out.update(self.state_of(node))
        acts = self.actions_for(node)
        if acts:
            out["actions"] = acts
        if searched is not None and entry.hwnd != searched:
            out["hwnd"] = entry.hwnd
        return out

    @staticmethod
    def modal_for(hwnd: int) -> dict[str, Any] | None:
        """The enabled dialog that blocks a disabled window, if any."""
        if wa.is_enabled(hwnd):
            return None
        for w in wa.related_windows(hwnd):
            if wa.is_enabled(w) and wa.title(w):
                return {"hwnd": w, "title": _short(wa.title(w), 80)}
        return None

    # -- search -----------------------------------------------------------

    @staticmethod
    def _role_ids(role: str | None) -> list[int] | None:
        if not role:
            return None
        key = role.strip().lower().replace("_", " ")
        names = _ROLE_ALIASES.get(key) or ((key,) if key in _ROLE_IDS else None)
        if names is None:
            raise ToolError("invalid_argument", f"Unknown role {role!r}. Examples: Button, Edit, CheckBox, ComboBox, ListItem, TabItem.")
        return [_ROLE_IDS[n.lower()] for n in names]

    def _search(
        self,
        drv: Any,
        hwnd: int,
        *,
        name: str | None = None,
        exact: bool = False,
        aid: str | None = None,
        roles: list[int] | None = None,
        container: str | None = None,
        enabled: bool | None = None,
        visible: bool | None = None,
        selected: bool | None = None,
        action: str | None = None,
    ) -> list[_Entry]:
        if container:
            box = self._entry(container)
            node, _ = self._live(drv, box)
            roots = [(box.win, node)]
        else:
            # Popups first, so a dialog's controls are bound to the dialog's own handle.
            handles = [*wa.related_windows(hwnd), hwnd]
            roots = [(self._window(h), None) for h in handles if h == hwnd or not wa.is_hung(h)]
        pattern = "selection_item" if selected is not None else ACTION_PATTERN.get(action or "")
        want = _norm(name or "")
        hits: list[_Entry] = []
        seen: set[tuple[int, ...]] = set()
        for win, root in roots:
            try:
                top = root or drv.root(win["hwnd"])
                found = drv.find(top, name=name, exact=exact, aid=aid, roles=roles, pattern=pattern)
                if action == "set_window" and "window" in top.patterns:
                    found = [top, *found]
            except StaleElement:
                if win["hwnd"] == hwnd:
                    raise
                continue
            for n in found:
                if n.runtime_id and n.runtime_id in seen:
                    continue
                if enabled is not None and n.enabled != enabled:
                    continue
                if visible is not None and n.offscreen == visible:
                    continue
                if selected is not None and n.selected != selected:
                    continue
                if action and action not in self.actions_for(n):
                    if not (action == "focus" and n.focusable):
                        continue
                seen.add(n.runtime_id)
                hits.append(self._remember(n, win))
        # Exact names first, then usable controls; the sort is stable, so tree order breaks ties.
        hits.sort(key=lambda e: (bool(want) and _norm(e.node.name) != want, e.node.offscreen, e.node.role == "Text", not e.node.enabled))
        return hits

    def find(self, hwnd: int, *, limit: int = 8, **crit: Any) -> dict[str, Any]:
        role = crit.pop("role", None)
        action = crit.get("action")
        if action and action not in ACTIONS:
            raise ToolError("invalid_argument", f"Unknown action {action!r}. Use one of: {', '.join(ACTIONS)}.")
        if not any((crit.get("name"), crit.get("aid"), role, action, crit.get("selected") is not None)):
            raise ToolError("invalid_argument", "Give at least one of name, automation_id, role, action or selected.")
        cap = int(wb.clamp(limit, 1, 40))

        def work(drv: Any, _job: Job) -> dict[str, Any]:
            hits = self._search(drv, hwnd, roles=self._role_ids(role), **crit)
            out: dict[str, Any] = {"hwnd": hwnd, "total": len(hits)}
            out["elements"] = [self._item(drv, e, searched=hwnd) for e in hits[:cap]]
            modal = self.modal_for(hwnd)
            if modal:
                out["blocked_by_modal"] = modal
            if not hits:
                out["next"] = "Try a shorter name, drop filters, or read computer_ui_tree once."
                if crit.get("name"):  # labels differ from what is drawn: Calculator's 4 is named "Four"
                    others = self._search(drv, hwnd, roles=self._role_ids(role), **{**crit, "name": None, "action": action or (None if role else "invoke")})
                    names = list(dict.fromkeys(_short(e.node.name, 40) for e in others if e.node.name))
                    if names:
                        out["available_names"] = names[:40]
                        out["next"] = "No control has that name. Search again with one from available_names."
            return out

        self._window(hwnd)
        return self.run(work, 12.0)

    def window_of(self, ref: str) -> int:
        return self._entry(ref).hwnd

    def locate(self, ref: str) -> dict[str, Any]:
        """Current on-screen position of an element, for a crop or a physical click."""
        entry = self._entry(ref)

        def work(drv: Any, _job: Job) -> dict[str, Any]:
            was = entry.node.name
            entry.node, _ = self._live(drv, entry)
            node = entry.node
            if _norm(was) != _norm(node.name) and node.role not in ("Edit", "Document"):
                raise ToolError("element_stale", f"This {node.role} changed from {_short(was, 60)!r} to {_short(node.name, 60)!r}.")
            center = self._center(node)
            if node.offscreen or center is None:
                raise ToolError("element_not_found", "The element is not visible on screen.",
                                next_step="Use element_action scroll_into_view, or open the panel that contains it.")  # fmt: skip
            left, top, w, h = node.rect
            return {"hwnd": entry.hwnd, "center": center, "rect": {"left": left, "top": top, "width": w, "height": h}, "name": node.name}

        return self.run(work, 8.0)

    # -- inspection -------------------------------------------------------

    def inspect(self, ref: str, *, text: bool = False, max_chars: int = 2000, offset: int = 0) -> dict[str, Any]:
        limit = int(wb.clamp(max_chars, 50, 8000))
        entry = self._entry(ref)

        def work(drv: Any, _job: Job) -> dict[str, Any]:
            was = entry.node.name
            node, again = self._live(drv, entry)
            entry.node = node
            out = self._item(drv, entry, value=False)
            val = self._value(drv, node, 0)
            if val and not text:
                out["value"] = val[:limit]
                if len(val) > limit:
                    out["value_length"] = len(val)
            if "range" in node.patterns:
                out["min"], out["max"] = node.number_min, node.number_max
            if node.focusable:
                out["actions"] = [*out.get("actions", []), "focus"]
            out["patterns"] = sorted(node.patterns)
            out["rect_px"] = list(node.rect)
            out["framework"] = node.framework
            out["window"] = {k: entry.win[k] for k in ("hwnd", "process", "title")}
            if self._foreground_only(node):
                out["foreground_only"] = True
            if again:
                out["re_resolved"] = True
            if _norm(was) != _norm(node.name):
                out["previous_name"] = _short(was, 100)
            if text:
                if node.password:
                    raise ToolError("permission_denied", "Password fields are never read.")
                if "text" in node.patterns:
                    out.update(drv.text(node, limit, max(0, offset)))
                elif val is not None:
                    out["text"] = val[offset : offset + limit]
                    out["truncated"] = len(val) > offset + limit
                else:
                    raise ToolError("unsupported_pattern", f"This {node.role} exposes no text.", actions=self.actions_for(node))
            return out

        return self.run(work, 10.0)

    def tree(
        self,
        hwnd: int,
        *,
        ref_bounds: dict[str, Any],
        max_depth: int = 4,
        max_elements: int = 120,
        interactive_only: bool = True,
        container: str | None = None,
        detail: bool = False,
        changes_only: bool = False,
        budget_s: float = 4.5,
        against: list[tuple[str, str]] | None = None,
        remember: bool = True,
    ) -> dict[str, Any]:
        """against: compare with this earlier list of states instead of with the last outline the model asked for."""
        win = self._window(hwnd)

        def work(drv: Any, _job: Job) -> dict[str, Any]:
            deadline = time.monotonic() + budget_s
            if container:
                box = self._entry(container)
                root, _ = self._live(drv, box)
            else:
                root = drv.root(hwnd)
            pending: collections.deque[tuple[Node, int, str | None]] = collections.deque([(root, 0, None)])
            elements: list[dict[str, Any]] = []
            seen: list[tuple[str, str]] = []
            visited, late = 0, False
            while pending and len(elements) < max_elements and visited < max_elements * 12:
                if time.monotonic() > deadline:
                    late = True
                    break
                node, depth, parent = pending.popleft()
                visited += 1
                own = parent
                shown = depth > 0 and node.rect[2] > 0 and node.rect[3] > 0 and not node.offscreen
                if shown and self._listed(node, interactive_only):
                    entry = self._remember(node, win)
                    own = entry.ref
                    item = self._item(drv, entry)
                    item = {"ref": item.pop("ref"), "type": item.pop("role"), **item}
                    center = self._center(node)
                    item["center_norm"] = wb.px_to_norm(*center, ref_bounds)
                    if detail:
                        item["center_px"] = center
                        item["rect_px"] = list(node.rect)
                        item["patterns"] = sorted(node.patterns)
                        if parent:
                            item["parent"] = parent
                    # Compared by content: older toolkits hand out new runtime ids on every read.
                    state = repr({k: v for k, v in item.items() if k not in ("ref", "parent", "center_px", "center_norm", "rect_px")})
                    seen.append((f"{node.role} {_short(node.name or node.aid, 60)}".strip(), state))
                    elements.append(item)
                if depth < max_depth:
                    try:
                        pending.extend((c, depth + 1, own) for c in drv.children(node))
                    except (StaleElement, ProviderFailure, ProviderTimeout):
                        pass
            out: dict[str, Any] = {"window": _short(root.name or win["title"], 140), "hwnd": hwnd, "process": win["process"]}
            truncated = bool(pending)
            earlier = against if against is not None else self._last_tree.get(hwnd) if changes_only else None
            if earlier is not None:
                old = collections.Counter(state for _, state in earlier)
                fresh = []
                for item, (_, state) in zip(elements, seen):
                    if old[state] > 0:
                        old[state] -= 1
                    else:
                        fresh.append(item)
                elements = fresh
                labels = {label for label, _ in seen}
                gone = [label for label, _ in earlier if label not in labels]
                out["changes_only"] = True
                if gone and not truncated:
                    out["removed"] = gone[:40]
            if remember:
                self._last_tree[hwnd] = seen
            else:
                out["states"] = seen
            while len(self._last_tree) > 20:
                self._last_tree.pop(next(iter(self._last_tree)))
            out.update(element_count=len(elements), truncated=truncated, elements=elements)
            if late:
                out["note"] = "Stopped at the time limit. Use computer_find_elements for a specific control."
            popups = [{"hwnd": w, "title": _short(wa.title(w), 80)} for w in wa.related_windows(hwnd)[:5]]
            if popups:
                out["popups"] = popups
            modal = self.modal_for(hwnd)
            if modal:
                out["blocked_by_modal"] = modal
            return out

        return self.run(work, budget_s + 6.0)

    def outline(self, hwnd: int, *, max_elements: int, against: list[tuple[str, str]] | None, budget_s: float) -> dict[str, Any]:
        """The controls of a window for the look after an action, with their states under 'states'."""
        return self.tree(hwnd, ref_bounds=wb.get_monitor_bounds(1), max_depth=8, max_elements=max_elements, budget_s=budget_s,
                         against=against, remember=False)  # fmt: skip

    @staticmethod
    def _listed(node: Node, interactive_only: bool) -> bool:
        if node.role in wb.INTERACTIVE_UIA_TYPES:
            return True
        if interactive_only:
            return node.role == "Text" and bool(node.name)
        return bool(node.name or node.aid)

    # -- actions ----------------------------------------------------------

    @staticmethod
    def _foreground_only(node: Node) -> bool:
        """Classic Win32 menus are driven by real input inside Windows' own proxy."""
        return node.framework in ("", "Win32") and node.role in ("MenuItem", "MenuBar", "Menu")

    def _refuse_own_ui(self, drv: Any, node: Node, win: dict[str, Any]) -> None:
        """Background actions must never reach LlamaChat, where approvals are answered."""
        import urllib.parse

        if wb.is_own_chat(win):
            raise ToolError("permission_denied", "This control is part of LlamaChat, which the agent must not operate.")
        if wb._normalize_proc_name(win["process"]) not in _BROWSERS:
            return
        try:
            url = drv.page_url(node)
        except Exception:
            url = None
        # CU-002: fail closed on None OR empty/blank URL inside browsers
        if not url or not str(url).strip():
            raise ToolError("permission_denied", "The web page behind this control could not be identified.",
                            next_step="Use the browser tools for web pages.")  # fmt: skip
        raw_url = str(url).strip()
        if "://" not in raw_url:
            raw_url = f"http://{raw_url}"
        try:
            parsed = urllib.parse.urlparse(raw_url)
            host = (parsed.hostname or "").lower().rstrip(".")
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except Exception:
            raise ToolError("permission_denied", "The web page URL behind this control could not be parsed.")
        protected_ports = {
            int(p.strip())
            for p in os.environ.get("COMPUTER_PROTECTED_PORTS", "8080,8081").split(",")
            if p.strip().isdigit()
        }
        is_loopback = (
            host in ("localhost", "::1", "::", "0.0.0.0")
            or host.startswith("127.")
        )
        if is_loopback and port in protected_ports:
            raise ToolError("permission_denied", "This control is part of LlamaChat, which the agent must not operate.")

    @staticmethod
    def _windows_near(win: dict[str, Any]) -> set[int]:
        return {
            w
            for w in wa.top_level_windows()
            if wa.is_visible(w)
            and not wa.is_cloaked(w)
            and "tooltip" not in wa.class_name(w).lower()
            and (wa.window_pid(w) == win["pid"] or wa.same_window_family(w, win["hwnd"]))
        }

    def _resolve(self, drv: Any, *, ref: str | None, hwnd: int | None, name: str | None, aid: str | None,
                 role: str | None, action: str) -> tuple[_Entry, bool]:  # fmt: skip
        if ref:
            entry = self._entry(ref)
            old = entry.node.name
            node, again = self._live(drv, entry)
            entry.node = node
            if hwnd and int(hwnd) != entry.hwnd:
                raise ToolError("target_ambiguous", f"ref {ref} belongs to window {entry.hwnd}, not {hwnd}.")
            if name and _norm(name) != _norm(node.name):
                raise ToolError("state_mismatch", f"ref {ref} is now {node.role} {_short(node.name, 60)!r}, not {name!r}.")
            # A list can reuse one element for another item, so a silent rename is a new target.
            if not name and _norm(old) != _norm(node.name) and node.role not in ("Edit", "Document"):
                raise ToolError("element_stale", f"This {node.role} changed from {_short(old, 60)!r} to {_short(node.name, 60)!r}.",
                                next_step="If the new name is still the right target, repeat the call with that name.")  # fmt: skip
            return entry, again
        if not hwnd:
            raise ToolError("invalid_argument", "Give ref, or hwnd together with name or automation_id.")
        if action == "set_window" and not (name or aid):
            return self._remember(drv.root(hwnd), self._window(hwnd)), False
        if not (name or aid):
            raise ToolError("invalid_argument", "Give name or automation_id (or a ref) to identify the control.")
        roles = self._role_ids(role)
        hits = self._search(drv, hwnd, name=name, exact=True, aid=aid, roles=roles)
        if len(hits) > 1 and not role:  # a caption often repeats the name of the control it labels
            hits = [e for e in hits if e.node.role != "Text"] or hits
        usable = [e for e in hits if self._can(e.node, action)]
        if len(usable) == 1:
            return usable[0], False
        if len(hits) == 1:
            return hits[0], False
        if not hits and name:
            near = self._search(drv, hwnd, name=name, aid=aid, roles=roles)
            if near:
                raise ToolError("target_ambiguous", f"No control is named exactly {name!r}.",
                                candidates=[self._item(drv, e, value=False) for e in near[:5]])  # fmt: skip
        if not hits:
            raise ToolError("element_not_found", f"No control matches {name or aid!r} in window {hwnd}.", blocked_by_modal=self.modal_for(hwnd))
        raise ToolError("target_ambiguous", f"{len(usable or hits)} controls match {name or aid!r}.",
                        candidates=[self._item(drv, e, value=False) for e in (usable or hits)[:5]])  # fmt: skip

    def _can(self, node: Node, action: str) -> bool:
        acts = self.actions_for(node)
        if action == "invoke":
            return bool({"invoke", "select", "expand", "collapse"} & set(acts))
        if action in ("set_value", "set_number"):
            return bool({"set_value", "set_number"} & set(acts))
        if action in ("expand", "collapse"):
            return bool({"expand", "collapse"} & set(acts))
        if action == "focus":
            return node.focusable
        if action == "scroll_into_view":
            return "scroll_item" in node.patterns
        return action in acts

    def _commit(self, job: Job, entry: _Entry) -> None:
        """Last checks before a side effect. Nothing may be changed without passing here."""
        wb.check_emergency_stop()
        wb.check_failsafe()
        self._verify_window(entry)
        job.commit()

    def _poll(self, drv: Any, entry: _Entry, done: Callable[[Node], bool], timeout: float = VERIFY_S) -> bool:
        """Refresh the element until done() holds. Never repeats the action."""
        end = time.monotonic() + timeout
        while True:
            entry.node = drv.refresh(entry.node)
            if done(entry.node):
                return True
            if time.monotonic() >= end:
                return False
            time.sleep(0.06)

    def _snapshot(self, drv: Any, node: Node) -> dict[str, Any]:
        s = self.state_of(node)
        s.pop("focused", None)
        if node.role in _VALUE_ROLES:
            val = self._value(drv, node, 160)
            if val is not None:
                s["value"] = val
        return s

    def _observe(self, drv: Any, hwnd: int, target: str) -> dict[str, Any]:
        entry = self._refs.get(target)
        if entry:
            entry.node, _ = self._live(drv, entry)
        else:
            hits = self._search(drv, hwnd, aid=target) or self._search(drv, hwnd, name=target, exact=True)
            if len(hits) != 1:
                return {"error": "element_not_found" if not hits else "target_ambiguous"}
            entry = hits[0]
        item = self._item(drv, entry)
        return {k: v for k, v in item.items() if k not in ("actions", "hwnd")}

    def act(
        self,
        action: str,
        *,
        value: Any = None,
        ref: str | None = None,
        hwnd: int | None = None,
        name: str | None = None,
        aid: str | None = None,
        role: str | None = None,
        expected: str | None = None,
        observe: str | None = None,
        replace: bool = False,
    ) -> dict[str, Any]:
        if action not in ACTIONS:
            raise ToolError("invalid_argument", f"Unknown action {action!r}. Use one of: {', '.join(ACTIONS)}.")
        wb.check_emergency_stop()
        wb.check_failsafe()
        arg = _parse_value(action, value)

        def work(drv: Any, job: Job) -> dict[str, Any]:
            entry, again = self._resolve(drv, ref=ref, hwnd=hwnd, name=name, aid=aid, role=role, action=action)
            node, win = entry.node, entry.win
            self._refuse_own_ui(drv, node, win)
            if node.password and action != "focus":
                raise ToolError("permission_denied", "Password fields must be filled in by the user.")
            # A modal dialog disables its owner window, but many toolkits still report the controls inside as enabled.
            if (not node.enabled or not wa.is_enabled(entry.hwnd)) and action != "scroll_into_view":
                modal = self.modal_for(entry.hwnd)
                if modal:
                    raise ToolError("blocked_by_modal", "A dialog blocks this window.", dialog=modal)
                raise ToolError("element_disabled", f"{node.role} {_short(node.name, 60)!r} is disabled.")
            fg = wa.foreground()
            in_front = wa.same_window_family(fg, entry.hwnd)
            if (action == "focus" or self._foreground_only(node)) and not in_front:
                raise ToolError("requires_foreground", f"'{action}' on this {node.role} only works while its window is in front.",
                                hwnd=entry.hwnd)  # fmt: skip
            before = self._snapshot(drv, node)
            if expected is not None:
                current = before.get("value", before.get("checked", before.get("number", before.get("selected", node.name))))
                if _norm(str(current)) != _norm(str(expected)):
                    raise ToolError("state_mismatch", f"Current state is {current!r}, not {expected!r}.", ref=entry.ref)
            seen_before = self._observe(drv, entry.hwnd, observe) if observe else None
            near = self._windows_near(win)
            status, performed = self._perform(drv, job, entry, action, arg, replace)

            out: dict[str, Any] = {"ok": status != "unverified", "status": status, "ref": entry.ref, "role": node.role}
            if node.name:
                out["name"] = _short(node.name, 80)
            out["mode"] = "foreground" if in_front else "background"
            if performed != action:
                out["performed"] = performed
            if again:
                out["re_resolved"] = True
            if status == "already":
                out["state"] = before
                return out
            if status == "dispatched" and not job.app_blocked:
                self._settle(drv, entry, before, near, observe, seen_before)
            self._report(drv, out, entry, before, near, fg, read=not job.app_blocked)
            if job.app_blocked:
                out["automation_blocked"] = True
                out["next"] = ("This app cannot be read through UI Automation until its dialog closes. Capture the opened window "
                               "with computer_screenshot; answering it needs the foreground and physical input.")  # fmt: skip
            elif observe:
                out["observed"] = self._observe(drv, entry.hwnd, observe) if wa.is_window(entry.hwnd) else {"error": "window_unavailable"}
            if status == "unverified":
                out["next"] = "The action was sent but the expected state did not appear. Inspect it. Do not repeat blindly."
            return out

        return self.run(work, 15.0)

    def _settle(self, drv: Any, entry: _Entry, before: dict[str, Any], near: set[int], observe: str | None,
                seen_before: dict[str, Any] | None) -> None:  # fmt: skip
        """After invoke, wait briefly for any visible effect instead of a fixed delay."""
        name = entry.node.name
        end = time.monotonic() + 0.8
        while time.monotonic() < end:
            time.sleep(0.08)
            if not wa.is_window(entry.hwnd) or self._windows_near(entry.win) != near:
                return
            try:
                if observe:
                    if self._observe(drv, entry.hwnd, observe) != seen_before:
                        return
                    continue
                node = drv.refresh(entry.node)
                if node.name != name or self._snapshot(drv, node) != before:
                    return
            except (StaleElement, ProviderFailure, ToolError):
                return

    def _report(self, drv: Any, out: dict[str, Any], entry: _Entry, before: dict[str, Any], near: set[int], fg: int,
                *, read: bool) -> None:  # fmt: skip
        if not wa.is_window(entry.hwnd):
            out["window_closed"] = True
        elif read:
            try:
                entry.node = drv.refresh(entry.node)
                after = self._snapshot(drv, entry.node)
                if after != before:
                    out["before"], out["after"] = before, after
                elif after:
                    out["state"] = after
                if entry.node.name and _short(entry.node.name, 80) != out.get("name"):
                    out["new_name"] = _short(entry.node.name, 80)
            except (StaleElement, ProviderFailure):
                out["element_gone"] = True
            except ProviderTimeout:
                out["state_unknown"] = "The app did not answer after the action."
        opened = [w for w in self._windows_near(entry.win) if w not in near]
        if opened:
            out["opened"] = [{"hwnd": w, "title": _short(wa.title(w), 80)} for w in opened[:3]]
        now = wa.foreground()
        if now != fg:
            out["foreground_changed_to"] = now

    def _perform(self, drv: Any, job: Job, entry: _Entry, action: str, arg: Any, replace: bool) -> tuple[str, str]:
        """Do one action. Returns (status, what was actually performed)."""
        node = entry.node
        acts = self.actions_for(node)
        p = node.patterns

        # Equivalent patterns are chosen here so the model does not spend a turn on them.
        if action == "invoke" and "invoke" not in p:
            if "selection_item" in p and node.role in ("TabItem", "RadioButton", "ListItem", "TreeItem", "DataItem"):
                action = "select"
            elif "expand" in p and node.role in ("MenuItem", "SplitButton", "ComboBox") and node.expand != 3:
                action = "expand"
        elif action == "set_value" and "value" not in p and "range" in p:
            action, arg = "set_number", _parse_value("set_number", arg)
        elif action == "set_number" and "range" not in p and "value" in p:
            action, arg = "set_value", format(arg, "g")
        elif action == "select" and "selection_item" not in p and node.role in _CONTAINER_ROLES and arg:
            action = "choose"

        def need(ok: bool) -> None:
            if not ok:
                raise ToolError("unsupported_pattern", f"This {node.role} does not support {action!r}.", ref=entry.ref, actions=acts)

        def fire(op: str, value: Any = None) -> None:
            self._commit(job, entry)
            drv.do(entry.node, op, value)

        def verified(done: Callable[[Node], bool]) -> str:
            try:
                return "verified" if self._poll(drv, entry, done) else "unverified"
            except (StaleElement, ProviderFailure):
                return "unverified"

        if action == "invoke":
            need("invoke" in p)
            try:
                fire("invoke")
            except ProviderTimeout:
                # Some buttons do not return until the dialog they opened is closed.
                if self.modal_for(entry.hwnd) is None:
                    raise
                job.app_blocked = True
            return "dispatched", action

        if action == "set_checked":
            need("toggle" in p)
            goal = {True: 1, False: 0, "mixed": 2}[arg]
            if node.toggle == goal:
                return "already", action
            for _ in range(2):  # a three-state box may need a second step
                was = entry.node.toggle
                fire("toggle")
                if verified(lambda n: n.toggle == goal) == "verified":
                    return "verified", action
                if entry.node.toggle == was:
                    break  # nothing observed: do not send it again
            return "unverified", action

        if action == "set_value":
            need("value" in p and not node.readonly)
            now = drv.value(node)
            if _lines(now) == _lines(arg):
                return "already", action
            if now.strip() and node.role == "Document" and not replace:
                raise ToolError("state_mismatch", f"The document already holds {len(now)} characters. set_value replaces all of it.",
                                next_step="Use a new blank document, or pass replace=true if replacing is what the user wants.")  # fmt: skip
            fire("set_value", arg)
            return verified(lambda n: _lines(drv.value(n)) == _lines(arg)), action

        if action == "set_number":
            need("range" in p and not node.number_readonly)
            if not node.number_min <= arg <= node.number_max:
                raise ToolError("invalid_argument", f"{arg:g} is outside {node.number_min:g}..{node.number_max:g}.")
            if abs(node.number - arg) < 1e-6:
                return "already", action
            fire("set_number", arg)
            return verified(lambda n: abs(n.number - arg) < 1e-3), action

        if action == "select":
            need("selection_item" in p)
            if node.selected:
                return "already", action
            fire("select")
            return verified(lambda n: n.selected), action

        if action in ("expand", "collapse"):
            need("expand" in p and node.expand != 3)
            goal_state = 1 if action == "expand" else 0
            if node.expand == goal_state:
                return "already", action
            fire(action)
            return verified(lambda n: n.expand == goal_state), action

        if action == "choose":
            need(node.role in _CONTAINER_ROLES)
            return self._choose(drv, job, entry, str(arg)), action

        if action == "scroll_into_view":
            need("scroll_item" in p)
            if not node.offscreen:
                return "already", action
            fire("scroll_into_view")
            return verified(lambda n: not n.offscreen), action

        if action == "scroll":
            need("scroll" in p)
            fire("scroll", {"top": 0.0, "bottom": 100.0}.get(arg, arg))
            return "dispatched", action

        if action == "focus":
            need(node.focusable)
            if node.focused:
                return "already", action
            fire("focus")
            return verified(lambda n: n.focused), action

        need("window" in p)  # set_window
        near = self._windows_near(entry.win)
        fire("set_window", arg)
        end = time.monotonic() + VERIFY_S
        while time.monotonic() < end:
            time.sleep(0.08)
            if arg == "close":
                if not wa.is_window(entry.hwnd) or not wa.is_visible(entry.hwnd):
                    return "verified", action
                if self._windows_near(entry.win) - near:
                    return "dispatched", action  # usually a save prompt; reported under "opened"
            elif arg == "minimize" and wa.is_minimized(entry.hwnd):
                return "verified", action
            elif arg == "normal" and not wa.is_minimized(entry.hwnd):
                return "verified", action
            elif arg == "maximize" and wa.style(entry.hwnd) & 0x01000000:
                return "verified", action
        return "unverified", action

    def _choose(self, drv: Any, job: Job, entry: _Entry, option: str) -> str:
        """Pick an option by its exact name inside a dropdown, list, tree or tab strip."""
        want = _norm(option)
        combo = entry.node.role == "ComboBox"
        if combo and _norm(self._value(drv, entry.node, 0) or "") == want:
            return "already"

        def options() -> list[Node]:
            found = drv.find(entry.node, name=option, exact=True, roles=_OPTION_ROLES)
            if not found and combo:  # some dropdown lists live in their own popup window
                for w in wa.related_windows(entry.hwnd):
                    if not wa.title(w) and not wa.is_hung(w):
                        found += drv.find(drv.root(w), name=option, exact=True, roles=_OPTION_ROLES)
            uniq = {n.runtime_id or id(n): n for n in found if _norm(n.name) == want}
            return list(uniq.values())

        def pick_from(found: list[Node]) -> Node | None:
            if len(found) > 1:
                raise ToolError("target_ambiguous", f"{len(found)} options are named {option!r}.")
            return found[0] if found else None

        opened = False
        try:
            item = pick_from(options())
            if item is None and "expand" in entry.node.patterns and entry.node.expand == 0:
                self._commit(job, entry)
                drv.do(entry.node, "expand")
                opened = True
                self._poll(drv, entry, lambda n: n.expand == 1, 1.0)
                end = time.monotonic() + 1.0
                while item is None and time.monotonic() < end:
                    item = pick_from(options())
                    if item is None:
                        time.sleep(0.08)
            item = item or drv.item_by_name(entry.node, option)
            if item is None and combo and "expand" not in entry.node.patterns and "value" in entry.node.patterns and not entry.node.readonly:
                self._commit(job, entry)  # older dropdowns only accept the option as their value
                drv.do(entry.node, "set_value", option)
                if self._poll(drv, entry, lambda n: _norm(drv.value(n)) == want):
                    return "verified"
                raise ToolError("element_not_found", f"The dropdown did not accept {option!r}.", state=_short(drv.value(entry.node), 80))
            if item is None:
                names = [_short(n.name, 60) for n in drv.find(entry.node, roles=_OPTION_ROLES, cap=25) if n.name]
                raise ToolError("element_not_found", f"No option named {option!r}.", options=names[:25] or None,
                                next_step="Use one of the listed option names exactly.")  # fmt: skip
            if item.selected:
                return "already"
            op = "select" if "selection_item" in item.patterns else "invoke"
            if op not in ("select",) and "invoke" not in item.patterns:
                raise ToolError("unsupported_pattern", "The option cannot be selected directly.", actions=self.actions_for(item))
            self._commit(job, entry)
            drv.do(item, op)
            end = time.monotonic() + VERIFY_S
            while time.monotonic() < end:
                if combo and _norm(self._value(drv, entry.node, 0) or "") == want:
                    return "verified"
                try:
                    if drv.refresh(item).selected:
                        return "verified"
                except (StaleElement, ProviderFailure):
                    pass  # the list closed; the value check above decides
                time.sleep(0.08)
            return "unverified"
        finally:
            if opened:
                try:
                    entry.node = drv.refresh(entry.node)
                    if entry.node.expand == 1:
                        drv.do(entry.node, "collapse")
                except Exception:
                    pass

    # -- waiting ----------------------------------------------------------

    def wait_for(
        self,
        until: str,
        *,
        timeout: float,
        hwnd: int | None = None,
        ref: str | None = None,
        name: str | None = None,
        aid: str | None = None,
        role: str | None = None,
        text: str | None = None,
        window_title: str | None = None,
    ) -> dict[str, Any]:
        """Poll in the backend until a condition holds. Read-only."""
        started = time.monotonic()
        end = started + wb.clamp(timeout, 0.1, 45.0)
        roles = self._role_ids(role)
        if until not in WAIT_STATES:
            raise ToolError("invalid_argument", f"Unknown condition {until!r}. Use one of: {', '.join(WAIT_STATES)}.")
        on_window = until in ("window", "window_gone")
        if on_window and not (hwnd or window_title):
            raise ToolError("invalid_argument", "Give window_title or hwnd.")
        if not on_window and not (ref or (hwnd and (name or aid or role))):
            raise ToolError("invalid_argument", "Give ref, or hwnd with name, automation_id or role.")
        if until == "text" and not text:
            raise ToolError("invalid_argument", "Give the text to wait for.")
        last: dict[str, Any] | None = None

        def probe(drv: Any, _job: Job) -> tuple[bool, dict[str, Any] | None]:
            if ref:
                entry = self._entry(ref)
                try:
                    entry.node, _ = self._live(drv, entry)
                    hits = [entry]
                except ToolError as exc:
                    if exc.code in ("element_stale", "window_unavailable") and until == "gone":
                        return True, None
                    raise
            else:
                hits = self._search(drv, int(hwnd or 0), name=name, aid=aid, roles=roles)
            if until == "gone":
                return not hits, self._item(drv, hits[0]) if hits else None
            for e in hits:
                n = e.node
                val = (self._value(drv, n, 0) or "") if until == "text" else ""
                if {
                    "exists": True,
                    "enabled": n.enabled,
                    "disabled": not n.enabled,
                    "checked": "toggle" in n.patterns and n.toggle == 1,
                    "unchecked": "toggle" in n.patterns and n.toggle == 0,
                    "selected": n.selected,
                    "expanded": n.expand == 1,
                    "collapsed": "expand" in n.patterns and n.expand == 0,
                    "text": bool(text) and _norm(text) in _norm(f"{n.name} {val}"),
                }[until]:
                    return True, self._item(drv, e)
            return False, self._item(drv, hits[0]) if hits else None

        delay = 0.15
        while True:
            wb.check_emergency_stop()
            try:
                if on_window:
                    if hwnd:
                        info = wb._describe_window(hwnd) if wa.is_window(hwnd) and wa.is_visible(hwnd) else None
                    else:
                        info = wb.find_window(title=window_title)
                    met = bool(info) == (until == "window")
                    last = {k: info[k] for k in ("hwnd", "title", "process")} if info else None
                else:
                    met, last = self.run(probe, 8.0)
            except ToolError as exc:
                if exc.code == "window_unavailable" and until == "gone":
                    met, last = True, None
                elif exc.code == "operation_timeout" and time.monotonic() < end:
                    met = False
                else:
                    raise
            waited = round(time.monotonic() - started, 2)
            if met or time.monotonic() >= end:
                out: dict[str, Any] = {"met": met, "until": until, "waited_seconds": waited}
                if last:
                    out["window" if on_window else "element"] = last
                if not met:
                    out["next"] = "Condition not reached. Check for a dialog or error before waiting again."
                return out
            time.sleep(min(delay, max(0.0, end - time.monotonic())))
            delay = min(0.6, delay * 1.4)

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "worker_running": bool(self._worker and self._worker.is_alive()),
                "blocked_calls": sum(w.is_alive() for w in self._stuck),
                "known_refs": len(self._refs),
            }


def _parse_value(action: str, value: Any) -> Any:
    """Validate and normalize the action's value before anything is touched."""
    text = "" if value is None else str(value)
    if action == "set_checked":
        key = text.strip().lower()
        for goal, words in ((True, ("on", "true", "checked", "yes", "1")), (False, ("off", "false", "unchecked", "no", "0")), ("mixed", ("mixed",))):
            if key in words:
                return goal
        raise ToolError("invalid_argument", "set_checked needs value 'on' or 'off'.")
    if action == "set_number":
        try:
            num = float(text.replace(",", ".") if text.count(",") == 1 and "." not in text else text)
        except ValueError:
            num = float("nan")
        if num != num or num in (float("inf"), float("-inf")):
            raise ToolError("invalid_argument", "set_number needs a numeric value.")
        return num
    if action == "set_value":
        if value is None:
            raise ToolError("invalid_argument", "set_value needs value.")
        if len(text) > MAX_VALUE_CHARS:
            raise ToolError("invalid_argument", f"Text is longer than {MAX_VALUE_CHARS} characters.")
        if any(ord(c) < 32 and c not in "\r\n\t" for c in text):
            raise ToolError("invalid_argument", "Control characters are not allowed.")
        return text
    if action == "choose":
        if not text.strip():
            raise ToolError("invalid_argument", "choose needs value with the option's exact name.")
        return text
    if action == "scroll":
        key = text.strip().lower().rstrip("%") or "down"
        if key in ("up", "down", "left", "right", "top", "bottom"):
            return key
        try:
            return float(wb.clamp(float(key), 0.0, 100.0))
        except ValueError:
            raise ToolError("invalid_argument", "scroll needs up, down, left, right, top, bottom or a percentage.") from None
    if action == "set_window":
        key = text.strip().lower()
        key = {"restore": "normal", "maximized": "maximize", "minimized": "minimize"}.get(key, key)
        if key not in ("normal", "minimize", "maximize", "close"):
            raise ToolError("invalid_argument", "set_window needs normal, minimize, maximize or close.")
        return key
    return text


service = UiaService()
