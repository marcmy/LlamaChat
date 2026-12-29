"""Thin COM layer over the Windows UI Automation client API.

ComDriver runs only on the UI Automation worker thread. Everything above it works
with plain Node snapshots, so the action logic can be tested with a fake driver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
import threading
from typing import Any

import winapi as wa

COM_IMPORT_LOCK = threading.Lock()

# Provider calls end by themselves after this long, so a hung app cannot pin the worker.
CONNECTION_TIMEOUT_MS = 2000
TRANSACTION_TIMEOUT_MS = 4000

ROLES: dict[int, str] = {
    50000 + i: n
    for i, n in enumerate(
        (
            "Button Calendar CheckBox ComboBox Edit Hyperlink Image ListItem List Menu MenuBar MenuItem "
            "ProgressBar RadioButton ScrollBar Slider Spinner StatusBar Tab TabItem Text ToolBar ToolTip Tree "
            "TreeItem Custom Group Thumb DataGrid DataItem Document SplitButton Window Pane Header HeaderItem "
            "Table TitleBar Separator SemanticZoom AppBar"
        ).split()
    )
}

# pattern -> (pattern id, "is available" property id)
PATTERNS: dict[str, tuple[int, int]] = {
    "invoke": (10000, 30031),
    "selection": (10001, 30037),
    "value": (10002, 30043),
    "range": (10003, 30033),
    "scroll": (10004, 30034),
    "expand": (10005, 30028),
    "window": (10009, 30044),
    "selection_item": (10010, 30036),
    "text": (10014, 30040),
    "toggle": (10015, 30041),
    "scroll_item": (10017, 30035),
    "item_container": (10019, 30108),
    "virtualized": (10020, 30109),
}
_IFACE = {
    "invoke": "IUIAutomationInvokePattern",
    "value": "IUIAutomationValuePattern",
    "range": "IUIAutomationRangeValuePattern",
    "scroll": "IUIAutomationScrollPattern",
    "expand": "IUIAutomationExpandCollapsePattern",
    "window": "IUIAutomationWindowPattern",
    "selection_item": "IUIAutomationSelectionItemPattern",
    "text": "IUIAutomationTextPattern",
    "toggle": "IUIAutomationTogglePattern",
    "scroll_item": "IUIAutomationScrollItemPattern",
    "item_container": "IUIAutomationItemContainerPattern",
    "virtualized": "IUIAutomationVirtualizedItemPattern",
}

P_RUNTIME_ID, P_RECT, P_PID, P_TYPE, P_NAME = 30000, 30001, 30002, 30003, 30005
P_FOCUSED, P_FOCUSABLE, P_ENABLED, P_AID, P_CLASS = 30008, 30009, 30010, 30011, 30012
P_PASSWORD, P_HWND, P_OFFSCREEN, P_FRAMEWORK = 30019, 30020, 30022, 30024
P_VALUE_READONLY, P_RANGE, P_RANGE_READONLY, P_RANGE_MIN, P_RANGE_MAX = 30046, 30047, 30048, 30049, 30050
P_HSCROLL, P_VSCROLL, P_EXPAND, P_SELECTED, P_TOGGLE = 30057, 30058, 30070, 30079, 30086

_CACHED = [
    P_RUNTIME_ID, P_RECT, P_PID, P_TYPE, P_NAME, P_FOCUSED, P_FOCUSABLE, P_ENABLED, P_AID, P_CLASS,
    P_PASSWORD, P_HWND, P_OFFSCREEN, P_FRAMEWORK, P_VALUE_READONLY, P_RANGE, P_RANGE_READONLY,
    P_RANGE_MIN, P_RANGE_MAX, P_HSCROLL, P_VSCROLL, P_EXPAND, P_SELECTED, P_TOGGLE,
    *(avail for _, avail in PATTERNS.values()),
]  # fmt: skip


class StaleElement(Exception):
    """The element no longer exists in its application."""


class ProviderTimeout(Exception):
    """The application did not answer within the UI Automation timeout."""


class ProviderDenied(Exception):
    """Windows refused access, usually because the target runs elevated."""


class ProviderFailure(Exception):
    """The application rejected the call. `disabled` marks a disabled control."""

    def __init__(self, message: str, disabled: bool = False) -> None:
        super().__init__(message)
        self.disabled = disabled


@dataclass
class Node:
    """Point-in-time snapshot of one element. `el` is the live COM pointer."""

    el: Any
    role: str
    name: str = ""
    aid: str = ""
    cls: str = ""
    framework: str = ""
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # left, top, width, height
    runtime_id: tuple[int, ...] = ()
    pid: int = 0
    native_hwnd: int = 0
    enabled: bool = True
    offscreen: bool = False
    focused: bool = False
    focusable: bool = False
    password: bool = False
    patterns: frozenset[str] = field(default_factory=frozenset)
    readonly: bool = False
    toggle: int = 0
    expand: int = 0
    selected: bool = False
    number: float = 0.0
    number_min: float = 0.0
    number_max: float = 0.0
    number_readonly: bool = False
    can_scroll: bool = False


def _translate(exc: Exception) -> Exception:
    """Turn a COMError into one of the exceptions above."""
    hr = getattr(exc, "hresult", None)
    if hr is None:
        return exc
    code = hr & 0xFFFFFFFF
    if code in (0x80040201, 0x80010108, 0x800706BA, 0x80010012):
        return StaleElement(hex(code))
    if code in (0x80131505, 0x8001011F, 0x800705B4):
        return ProviderTimeout(hex(code))
    if code == 0x80070005:
        return ProviderDenied(hex(code))
    text = str(getattr(exc, "text", "") or "").strip()
    return ProviderFailure(f"{hex(code)} {text}".strip(), disabled=code == 0x80040200)


class ComDriver:
    def __init__(self) -> None:
        with COM_IMPORT_LOCK:
            sys.coinit_flags = 0  # type: ignore[attr-defined]  # multithreaded apartment
            import comtypes
            import comtypes.client
        self._comtypes = comtypes
        comtypes.CoInitializeEx(0)
        self.mod = comtypes.client.GetModule("UIAutomationCore.dll")
        self.auto = comtypes.client.CreateObject(
            "{e22ad333-b25f-460c-83d0-0581107395c9}", interface=self.mod.IUIAutomation2
        )
        # Pattern calls must never move focus on their own.
        self.auto.AutoSetFocus = 0
        self.auto.ConnectionTimeout = CONNECTION_TIMEOUT_MS
        self.auto.TransactionTimeout = TRANSACTION_TIMEOUT_MS
        self.view = self.auto.ControlViewCondition
        self.cache = self.auto.CreateCacheRequest()
        for prop in _CACHED:
            self.cache.AddProperty(prop)

    def close(self) -> None:
        self.cache = self.view = self.auto = None
        self._comtypes.CoUninitialize()

    def _call(self, fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except self._comtypes.COMError as exc:
            raise _translate(exc) from exc

    # -- reading ----------------------------------------------------------

    def _node(self, el: Any) -> Node:
        def get(prop: int) -> Any:
            try:
                return el.GetCachedPropertyValue(prop)
            except Exception:
                return None

        pats = frozenset(n for n, (_, avail) in PATTERNS.items() if get(avail))
        r = get(P_RECT) or (0, 0, 0, 0)
        try:
            rect = tuple(int(round(v)) for v in r)
        except (OverflowError, ValueError, TypeError):  # UIA reports infinity for empty rects
            rect = (0, 0, 0, 0)
        num = lambda p: float(get(p) or 0.0)  # noqa: E731
        return Node(
            el=el,
            role=ROLES.get(int(get(P_TYPE) or 0), "Custom"),
            name=str(get(P_NAME) or ""),
            aid=str(get(P_AID) or ""),
            cls=str(get(P_CLASS) or ""),
            framework=str(get(P_FRAMEWORK) or ""),
            rect=rect,  # type: ignore[arg-type]
            runtime_id=tuple(get(P_RUNTIME_ID) or ()),
            pid=int(get(P_PID) or 0),
            native_hwnd=int(get(P_HWND) or 0) & 0xFFFFFFFF,
            enabled=bool(get(P_ENABLED)),
            offscreen=bool(get(P_OFFSCREEN)),
            focused=bool(get(P_FOCUSED)),
            focusable=bool(get(P_FOCUSABLE)),
            password=bool(get(P_PASSWORD)),
            patterns=pats,
            readonly="value" in pats and bool(get(P_VALUE_READONLY)),
            toggle=int(get(P_TOGGLE) or 0),
            expand=int(get(P_EXPAND) or 0),
            selected="selection_item" in pats and bool(get(P_SELECTED)),
            number=num(P_RANGE),
            number_min=num(P_RANGE_MIN),
            number_max=num(P_RANGE_MAX),
            number_readonly=bool(get(P_RANGE_READONLY)),
            can_scroll="scroll" in pats and bool(get(P_HSCROLL) or get(P_VSCROLL)),
        )

    def root(self, hwnd: int) -> Node:
        return self._node(self._call(self.auto.ElementFromHandleBuildCache, hwnd, self.cache))

    def refresh(self, node: Node) -> Node:
        return self._node(self._call(node.el.BuildUpdatedCache, self.cache))

    def _array(self, arr: Any, cap: int) -> list[Node]:
        return [self._node(arr.GetElement(i)) for i in range(min(cap, arr.Length))] if arr else []

    def children(self, node: Node) -> list[Node]:
        return self._array(self._call(node.el.FindAllBuildCache, 2, self.view, self.cache), 1000)

    def find(
        self,
        node: Node,
        *,
        name: str | None = None,
        exact: bool = False,
        aid: str | None = None,
        roles: list[int] | None = None,
        pattern: str | None = None,
        cap: int = 200,
    ) -> list[Node]:
        a = self.auto
        cond = self.view

        def both(c: Any) -> None:
            nonlocal cond
            cond = a.CreateAndCondition(cond, c)

        if name:
            both(a.CreatePropertyConditionEx(P_NAME, name, 1 if exact else 3))
        if aid:
            both(a.CreatePropertyConditionEx(P_AID, aid, 1))
        if roles:
            any_role = a.CreatePropertyCondition(P_TYPE, roles[0])
            for r in roles[1:]:
                any_role = a.CreateOrCondition(any_role, a.CreatePropertyCondition(P_TYPE, r))
            both(any_role)
        if pattern:
            both(a.CreatePropertyCondition(PATTERNS[pattern][1], True))
        return self._array(self._call(node.el.FindAllBuildCache, 4, cond, self.cache), cap)

    def _pattern(self, node: Node, name: str) -> Any:
        raw = self._call(node.el.GetCurrentPattern, PATTERNS[name][0])
        if not raw:
            raise ProviderFailure(f"{name} pattern is no longer available")
        return raw.QueryInterface(getattr(self.mod, _IFACE[name]))

    def value(self, node: Node) -> str:
        return str(self._call(lambda: self._pattern(node, "value").CurrentValue) or "")

    def text(self, node: Node, limit: int, offset: int = 0) -> dict[str, Any]:
        """Document text, the current selection and the caret line, all bounded."""
        tp = self._pattern(node, "text")
        body = str(self._call(tp.DocumentRange.GetText, offset + limit + 1) or "")
        out: dict[str, Any] = {"text": body[offset : offset + limit], "truncated": len(body) > offset + limit}
        try:
            sel = tp.GetSelection()
            picked = "".join(str(sel.GetElement(i).GetText(500) or "") for i in range(min(3, sel.Length)))
            if picked:
                out["selected_text"] = picked[:500]
        except Exception:
            pass
        try:
            tp2 = node.el.GetCurrentPattern(10024)
            if tp2:
                active, rng = tp2.QueryInterface(self.mod.IUIAutomationTextPattern2).GetCaretRange()
                if active and rng:
                    rng.ExpandToEnclosingUnit(3)  # line
                    out["caret_line"] = str(rng.GetText(200) or "").rstrip("\r\n")
        except Exception:
            pass
        return out

    def page_url(self, node: Node) -> str:
        """URL of the web document that contains node, or ''."""
        walker, el = self.auto.ControlViewWalker, node.el
        for _ in range(60):
            if not el:
                return ""
            if el.CurrentControlType == 50030:
                raw = el.GetCurrentPattern(PATTERNS["value"][0])
                url = str(raw.QueryInterface(self.mod.IUIAutomationValuePattern).CurrentValue or "") if raw else ""
                if url:
                    return url
            el = walker.GetParentElement(el)
        return ""

    def item_by_name(self, node: Node, name: str) -> Node | None:
        """Look up a virtualized child that is not in the tree yet, and realize it."""
        if "item_container" not in node.patterns:
            return None
        try:
            found = self._pattern(node, "item_container").FindItemByProperty(None, P_NAME, name)
            if not found:
                return None
            raw = found.GetCurrentPattern(PATTERNS["virtualized"][0])
            if raw:
                raw.QueryInterface(self.mod.IUIAutomationVirtualizedItemPattern).Realize()
            return self._node(found.BuildUpdatedCache(self.cache))
        except Exception:
            return None

    # -- side effects -----------------------------------------------------

    def do(self, node: Node, op: str, arg: Any = None) -> None:
        call = self._call
        if op == "invoke" and node.framework == "WinForm" and node.native_hwnd and ".BUTTON." in node.cls.upper():
            # Windows Forms runs the click handler inside the UIA call. A handler that opens a
            # dialog would then block UI Automation for the whole app until the dialog closes.
            if not wa.is_enabled(node.native_hwnd):
                raise ProviderFailure("the button is disabled", disabled=True)
            if not wa.post_button_click(node.native_hwnd):
                raise ProviderDenied("BM_CLICK was refused")
        elif op == "invoke":
            call(self._pattern(node, "invoke").Invoke)
        elif op == "toggle":
            call(self._pattern(node, "toggle").Toggle)
        elif op == "set_value":
            call(self._pattern(node, "value").SetValue, str(arg))
        elif op == "set_number":
            call(self._pattern(node, "range").SetValue, float(arg))
        elif op == "select":
            call(self._pattern(node, "selection_item").Select)
        elif op == "expand":
            call(self._pattern(node, "expand").Expand)
        elif op == "collapse":
            call(self._pattern(node, "expand").Collapse)
        elif op == "scroll_into_view":
            call(self._pattern(node, "scroll_item").ScrollIntoView)
        elif op == "scroll":
            pat = self._pattern(node, "scroll")
            if isinstance(arg, (int, float)):
                call(pat.SetScrollPercent, -1.0, float(arg))
            else:
                h, v = {"up": (2, 0), "down": (2, 3), "left": (0, 2), "right": (3, 2)}[arg]
                call(pat.Scroll, h, v)
        elif op == "focus":
            call(node.el.SetFocus)
        elif op == "set_window":
            pat = self._pattern(node, "window")
            if arg == "close":
                call(pat.Close)
            else:
                call(pat.SetWindowVisualState, {"normal": 0, "maximize": 1, "minimize": 2}[arg])
        else:
            raise ValueError(op)
