"""MCP stdio server for Windows 11 desktop control: apps, UI Automation, window capture and input.

Uses mcp 2.x Server(on_list_tools=..., on_call_tool=...) for minimal overhead
and fast startup (< 0.5s). Heavy modules (mss, PIL, comtypes, winrt, shell
COM) are loaded lazily by the handler that needs them.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

import mcp.types as types
from mcp.server.lowlevel.server import Server
from mcp.server.stdio import stdio_server

from cu_errors import NEXT_STEP, ToolError
import uia_actions
import win32_backend as wb
import winapi as wa

SERVER_VERSION = "2.1.0"

# ---------------------------------------------------------------------------
# Tool Definitions (17 tools: 8 read-only + 9 that act)
#
# Descriptions are kept short on purpose: every selected tool costs context in a
# local model's prompt. Details belong in the computer-use skill.
# ---------------------------------------------------------------------------

STR: dict[str, Any] = {"type": "string"}
INT: dict[str, Any] = {"type": "integer"}
NUM: dict[str, Any] = {"type": "number"}
BOOL: dict[str, Any] = {"type": "boolean"}


def _p(base: dict[str, Any], description: str, **extra: Any) -> dict[str, Any]:
    return {**base, **extra, "description": description}


# The permission policy in the UI source is what enforces this. The list is published as the standard
# MCP hint so a test can prove both sides agree.
READ_ONLY = frozenset({
    "find_apps", "list_windows", "find_elements", "inspect_element", "ui_tree", "screenshot", "cursor_info", "wait",
})  # fmt: skip


def _tool(name: str, description: str, props: dict[str, Any], required: list[str] | None = None) -> types.Tool:
    schema: dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        schema["required"] = required
    hints = types.ToolAnnotations(readOnlyHint=name in READ_ONLY)
    return types.Tool(name=name, description=description, inputSchema=schema, annotations=hints)


FOCUS_GUARD_PROPS: dict[str, Any] = {
    "expected_hwnd": _p(INT, "Abort unless this window is in front."),
    "expected_process": _p(STR, "Abort unless this process is in front (e.g. notepad.exe)."),
    "expected_title_contains": _p(STR, "Abort unless the front window title contains this."),
    "screenshot_captured_at": _p(INT, "captured_at_ms of the observation this input relies on."),
    "max_screenshot_age_ms": {**INT, "minimum": 100, "maximum": 300000},
    "require_match_last_inspection": _p(BOOL, "Already the default."),
}

POINT_PROPS: dict[str, Any] = {
    "capture_id": _p(STR, "From screenshot: x,y are then 0..1000 across that image."),
    "monitor": _p(INT, "Monitor for 0..1000 coordinates (default 1 = primary)."),
    "pixel": _p(BOOL, "x,y are physical desktop pixels."),
}

OBSERVE_AFTER: dict[str, Any] = {
    **STR,
    "enum": ["none", "auto", "accessibility", "screenshot"],
    "description": "Also return what the window shows afterwards, instead of a second call. auto picks controls or a picture.",
}

REGION: dict[str, Any] = {
    "type": "object",
    "description": "Crop, 0..1000 of the chosen window or monitor.",
    "properties": {"x": NUM, "y": NUM, "width": NUM, "height": NUM},
    "required": ["x", "y", "width", "height"],
    "additionalProperties": False,
}

TOOLS: list[types.Tool] = [
    # --- Read-only (8) ---
    _tool(
        "find_apps",
        "Find installed, portable or running Windows applications by name. Returns id, name, running state, window "
        "handles and whether launch_app may start it. Omit query to page through all apps.",
        {
            "query": _p(STR, "App name, alias or part of it, e.g. calculator."),
            "running_only": BOOL,
            "limit": _p(INT, "Default 8.", minimum=1, maximum=50),
            "offset": _p(INT, "next_offset from the previous page.", minimum=0),
            "refresh": _p(BOOL, "Rescan after an install."),
        },
    ),
    _tool(
        "list_windows",
        "List open windows: hwnd, title, process, pid, rect_px [left, top, width, height], foreground/minimized state.",
        {
            "query": _p(STR, "Only titles or processes containing this."),
            "visible_only": _p(BOOL, "Default true."),
            "limit": _p(INT, "Default 40.", minimum=1, maximum=200),
            "monitor": _p(INT, "Also return rect_norm, 0..1000 of this monitor."),
        },
    ),
    _tool(
        "find_elements",
        "Find controls (buttons, fields, checkboxes, dropdowns, list items, tabs, text) in one window, including its open "
        "dialogs and menus. Returns a ref per control with its state and the actions element_action supports. Works on "
        "background windows. Prefer this over ui_tree and screenshots.",
        {
            "hwnd": _p(INT, "Window handle."),
            "window_title": _p(STR, "Instead of hwnd."),
            "name": _p(STR, "Label text, partial match."),
            "exact": _p(BOOL, "Match the whole name."),
            "role": _p(STR, "e.g. Button, Edit, CheckBox, ComboBox, ListItem, TabItem, MenuItem, Text."),
            "automation_id": STR,
            "container": _p(STR, "Search only inside this ref."),
            "action": {**STR, "enum": uia_actions.ACTIONS, "description": "Only controls supporting this action."},
            "enabled": BOOL,
            "visible": BOOL,
            "selected": BOOL,
            "limit": _p(INT, "Default 8.", minimum=1, maximum=40),
        },
    ),
    _tool(
        "inspect_element",
        "Read one control by ref: full value, state, supported actions, range limits, position. text=true reads "
        "document text (selected text too). Password fields are never read.",
        {
            "ref": STR,
            "text": _p(BOOL, "Read the text content."),
            "max_chars": _p(INT, "Default 2000.", minimum=50, maximum=8000),
            "offset": _p(INT, "Start of the text to return.", minimum=0),
        },
        ["ref"],
    ),
    _tool(
        "ui_tree",
        "Outline a window's controls with refs, states and actions. Use find_elements when you know what you are "
        "looking for; use this once to explore an unfamiliar window.",
        {
            "hwnd": _p(INT, "Default: the active window."),
            "window_title": STR,
            "container": _p(STR, "Only the subtree of this ref."),
            "changes_only": _p(BOOL, "Only what changed since the last ui_tree of this window."),
            "max_depth": _p(INT, "Default 4.", minimum=1, maximum=8),
            "max_elements": _p(INT, "Default 120.", minimum=10, maximum=300),
            "interactive_only": _p(BOOL, "Default true."),
            "detail": _p(BOOL, "Add pixel rects, patterns and parents."),
            "monitor": _p(INT, "Monitor for center_norm (default 1)."),
        },
    ),
    _tool(
        "screenshot",
        "JPEG of one application window (hwnd or window_title), a monitor, or a crop. A window is captured by itself, "
        "even when covered, without activating it. Returns capture_id for click/scroll coordinates. Use it for visual "
        "content; use find_elements to locate controls.",
        {
            "hwnd": _p(INT, "Capture exactly this window."),
            "window_title": _p(STR, "Instead of hwnd."),
            "area": _p(STR, "Default window.", enum=["window", "client"]),
            "ref": _p(STR, "Crop to this element."),
            "region": REGION,
            "monitor": _p(INT, "Without a window: 1 = primary (default), 0 = all, 2+ = others."),
            "max_width": _p(INT, "Default 1280.", minimum=320, maximum=2560),
            "quality": _p(INT, "Default 75.", minimum=30, maximum=95),
            "show_cursor": _p(BOOL, "Default true."),
            "method": _p(STR, "Default auto.", enum=["auto", "wgc", "printwindow", "desktop"]),
        },
    ),
    _tool(
        "cursor_info",
        "Cursor position, monitor layout and the active window.",
        {"monitor": INT, "diagnostics": _p(BOOL, "Add backend capabilities and health.")},
    ),
    _tool(
        "wait",
        "Wait for a condition instead of polling with screenshots: until a control exists, is gone, enabled, checked, "
        "shows text, or a window opens or closes. Without until: a plain pause.",
        {
            "until": {**STR, "enum": uia_actions.WAIT_STATES},
            "seconds": _p(NUM, "Pause (max 15, default 1) or time limit with until (max 45, default 10).", minimum=0.1, maximum=45),
            "hwnd": INT,
            "window_title": STR,
            "ref": STR,
            "name": _p(STR, "Control name."),
            "automation_id": STR,
            "role": STR,
            "text": _p(STR, "For until=text: text the control must show."),
        },
    ),
    # --- Actions (9) ---
    _tool(
        "launch_app",
        "Open an application found by find_apps, and wait for its real window. Returns the already open window unless "
        "new_instance=true. Accepts no paths, commands or arguments.",
        {
            "app": _p(STR, "App id, or its exact name."),
            "new_instance": BOOL,
            "focus": _p(BOOL, "Bring the window to the front (default false)."),
            "timeout": _p(INT, "Seconds to wait for the window (default 15).", minimum=2, maximum=40),
            "observe_after": OBSERVE_AFTER,
        },
        ["app"],
    ),
    _tool(
        "element_action",
        "Operate one control directly, without mouse or keyboard, also in background windows. The result is verified and "
        "shows before/after. set_value replaces the whole field. value: set_checked on|off; set_value text; set_number "
        "number; choose = option name in a dropdown, list, tree or tab strip; scroll up|down|top|bottom|percent; "
        "set_window normal|minimize|maximize|close.",
        {
            "action": {**STR, "enum": uia_actions.ACTIONS},
            "ref": _p(STR, "From find_elements or ui_tree."),
            "name": _p(STR, "Exact control name. Add it to ref to confirm the target, or use it with hwnd."),
            "hwnd": _p(INT, "Window, when no ref is given."),
            "automation_id": STR,
            "role": STR,
            "value": STR,
            "expected": _p(STR, "Refuse unless this is the current state or value."),
            "replace": _p(BOOL, "Allow set_value to overwrite a non-empty document."),
            "observe": _p(STR, "Ref, id or exact name of another control to return afterwards, e.g. a result field."),
            "observe_after": OBSERVE_AFTER,
        },
        ["action"],
    ),
    _tool(
        "focus_window",
        "Bring a window to the front and restore it if minimized. Needed before click, type_text and press_keys.",
        {"hwnd": _p(INT, "Window handle."), "title": _p(STR, "Title substring, instead of hwnd."), "observe_after": OBSERVE_AFTER},
    ),
    _tool(
        "click",
        "Physical mouse click in the active window, at an element ref or at x,y (0..1000). Use element_action instead "
        "when it supports the control. Failsafe: pointer in the top-left corner.",
        {
            "ref": _p(STR, "Click the centre of this element."),
            "x": NUM,
            "y": NUM,
            "button": _p(STR, "Default left.", enum=["left", "right", "middle"]),
            "clicks": _p(INT, "2 = double-click.", minimum=1, maximum=3),
            "observe_after": OBSERVE_AFTER,
            **POINT_PROPS,
            **FOCUS_GUARD_PROPS,
        },
    ),
    _tool(
        "move",
        "Move the pointer without clicking (hover).",
        {"ref": STR, "x": NUM, "y": NUM, **POINT_PROPS, **FOCUS_GUARD_PROPS},
    ),
    _tool(
        "drag",
        "Drag from x1,y1 to x2,y2 (0..1000).",
        {
            "x1": NUM,
            "y1": NUM,
            "x2": NUM,
            "y2": NUM,
            "button": {**STR, "enum": ["left", "right", "middle"]},
            "duration_ms": {**INT, "minimum": 50, "maximum": 3000},
            "observe_after": OBSERVE_AFTER,
            **POINT_PROPS,
            **FOCUS_GUARD_PROPS,
        },
        ["x1", "y1", "x2", "y2"],
    ),
    _tool(
        "scroll",
        "Turn the mouse wheel in the active window: positive = up/right, negative = down/left. Moves to ref or x,y first.",
        {
            "clicks": _p(INT, "Wheel notches.", minimum=-50, maximum=50),
            "ref": STR,
            "x": NUM,
            "y": NUM,
            "horizontal": BOOL,
            "observe_after": OBSERVE_AFTER,
            **POINT_PROPS,
            **FOCUS_GUARD_PROPS,
        },
        ["clicks"],
    ),
    _tool(
        "type_text",
        "Type text at the caret of the active window (max 4000 chars). For a whole field, prefer element_action set_value.",
        {
            "text": STR,
            "press_enter": BOOL,
            "interval_ms": _p(INT, "Default 5.", minimum=0, maximum=200),
            "observe_after": OBSERVE_AFTER,
            **FOCUS_GUARD_PROPS,
        },
        ["text"],
    ),
    _tool(
        "press_keys",
        "Press a key or hotkey in the active window, e.g. enter, ctrl+s, alt+f4.",
        {"keys": STR, "repeat": _p(INT, "Default 1.", minimum=1, maximum=20), "observe_after": OBSERVE_AFTER, **FOCUS_GUARD_PROPS},
        ["keys"],
    ),
]


def _resolve_point(args: dict[str, Any], guard: dict[str, Any] | None, kx: str = "x", ky: str = "y") -> tuple[int, int, dict[str, Any] | None]:
    """Turn ref, capture or monitor coordinates into pixels, and tie the input to that window."""
    hwnd: int | None = None
    if args.get("ref"):
        import uia

        spot = uia.service.locate(str(args["ref"]))
        (px, py), hwnd = spot["center"], wa.ancestor(spot["hwnd"], wa.GA_ROOT) or spot["hwnd"]
    elif args.get(kx) is None or args.get(ky) is None:
        raise ToolError("invalid_argument", f"Give ref, or {kx} and {ky}.")
    elif args.get("capture_id"):
        px, py, hwnd = wb.capture_point(args["capture_id"], float(args[kx]), float(args[ky]))
    elif args.get("pixel"):
        px, py = round(float(args[kx])), round(float(args[ky]))
    else:
        px, py = wb.norm_to_px(float(args[kx]), float(args[ky]), wb.get_monitor_bounds(int(args.get("monitor", 1))))
    if hwnd and "expected_hwnd" not in (guard or {}) and not (guard or {}).get("allow_unverified_focus"):
        guard = {**(guard or {}), "expected_hwnd": hwnd}
    return int(px), int(py), guard


def _dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _json_result(payload: Any) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=_dumps(payload))], isError=False)


def _error_result(payload: Any) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=_dumps(payload))], isError=True)


_ERROR_CODES = {
    "FocusGuardError": "focus_changed",
    "EmergencyStopError": "emergency_stop",
    "FailsafeTriggeredError": "failsafe",
    "TimeoutError": "operation_timeout",
    "ValueError": "invalid_argument",
    "KeyError": "invalid_argument",
    "TypeError": "invalid_argument",
}


# llama-server adds these to every tool call. They are not the model's arguments.
_HOST_ARGS = {"cwd", "conversation_id", "runtime", "resp_type"}
_SCHEMAS = {t.name: t.input_schema for t in TOOLS}
_EXAMPLES = {
    "launch_app": {"app": "calculator"},
    "find_elements": {"hwnd": 123456, "name": "Save", "role": "Button"},
    "inspect_element": {"ref": "e12"},
    "element_action": {"ref": "e12", "action": "invoke"},
    "type_text": {"text": "Hello", "expected_hwnd": 123456},
    "press_keys": {"keys": "ctrl+s", "expected_hwnd": 123456},
    "scroll": {"clicks": -3, "ref": "e12"},
}


def _checked_args(name: str, raw: dict[str, Any]) -> dict[str, Any]:
    """The model's arguments, checked against the published schema before anything runs.

    A missing argument used to surface as KeyError 'app', which says nothing about what to send. A misspelt
    optional one was ignored, so a screenshot meant for one window captured the whole monitor.
    """
    schema = _SCHEMAS.get(name)
    if schema is None:
        raise ToolError("invalid_argument", f"Unknown tool: {name}")
    props = schema["properties"]
    args = {k: v for k, v in raw.items() if v is not None and (k in props or k not in _HOST_ARGS)}
    missing = [k for k in schema.get("required", []) if k not in args]
    unknown = [k for k in args if k not in props]
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"computer_{name} needs {', '.join(missing)}, but the call had {', '.join(args) or 'no arguments'}.")
        if unknown:
            parts.append(f"computer_{name} has no argument {', '.join(unknown)}.")
        raise ToolError(
            "invalid_argument", " ".join(parts), missing=missing or None, unknown=unknown or None,
            accepts={k: p.get("description") or p.get("type", "") for k, p in props.items()}, example=_EXAMPLES.get(name),
            next_step="Nothing was done. Send the call again with these arguments. The same call will fail again.",
        )
    for key, value in args.items():
        if props[key].get("type") == "boolean" and isinstance(value, str):  # bool("false") is True
            if value.strip().lower() not in ("true", "false"):
                raise ToolError("invalid_argument", f"{key} must be true or false, not {value!r}.")
            args[key] = value.strip().lower() == "true"
    return args


def _describe_error(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, ToolError):
        return exc.payload()
    kind = type(exc).__name__
    code = _ERROR_CODES.get(kind, "internal_error")
    out = {"error": code, "type": kind, "message": str(exc)}
    if code in NEXT_STEP:
        out["next"] = NEXT_STEP[code]
    return out


def _extract_guard(args: dict[str, Any]) -> dict[str, Any] | None:
    guard: dict[str, Any] = {}
    if args.get("expected_hwnd") is not None:
        guard["expected_hwnd"] = int(args["expected_hwnd"])
    if args.get("expected_process"):
        guard["expected_process"] = str(args["expected_process"])
    if args.get("expected_title_contains"):
        guard["expected_title_contains"] = str(args["expected_title_contains"])
    if args.get("screenshot_captured_at") is not None:
        guard["screenshot_captured_at"] = int(args["screenshot_captured_at"])
    if args.get("max_screenshot_age_ms") is not None:
        guard["max_screenshot_age_ms"] = int(args["max_screenshot_age_ms"])
    if args.get("require_match_last_inspection"):
        guard["require_match_last_inspection"] = bool(args["require_match_last_inspection"])
    if args.get("allow_unverified_focus"):
        guard["allow_unverified_focus"] = bool(args["allow_unverified_focus"])
    return guard or None


def _int(args: dict[str, Any], key: str) -> int | None:
    return int(args[key]) if args.get(key) is not None else None


def _window_row(w: dict[str, Any], with_norm: bool) -> dict[str, Any]:
    r = w["rect_px"]
    row = {k: w[k] for k in ("hwnd", "title", "process", "pid")}
    row["rect_px"] = [r["left"], r["top"], r["width"], r["height"]]
    if with_norm:
        row["rect_norm"] = w["rect_norm"]
    for flag in ("is_foreground", "is_minimized"):
        if w[flag]:
            row[flag] = True
    return row


def _dispatch_sync(name: str, args: dict[str, Any], host: dict[str, Any] | None = None, clock: Any = None) -> types.CallToolResult:
    if name == "find_apps":
        import apps

        return _json_result(
            apps.find_apps(
                str(args.get("query") or ""),
                offset=int(args.get("offset", 0)),
                limit=int(args.get("limit", 8)),
                running_only=bool(args.get("running_only", False)),
                refresh=bool(args.get("refresh", False)),
            )
        )

    if name == "launch_app":
        import apps

        return _json_result(
            apps.launch(
                str(args["app"]),
                new_instance=bool(args.get("new_instance", False)),
                focus=bool(args.get("focus", False)),
                timeout=float(args.get("timeout", 15)),
            )
        )

    if name == "find_elements":
        import uia

        crit = {k: args[k] for k in ("name", "exact", "role", "container", "action", "enabled", "visible", "selected") if args.get(k) is not None}
        if args.get("automation_id"):
            crit["aid"] = str(args["automation_id"])
        hwnd = _int(args, "hwnd")
        if hwnd is None and args.get("container"):
            hwnd = uia.service.window_of(str(args["container"]))
        if hwnd is None and not args.get("window_title"):
            raise ToolError("invalid_argument", "Give hwnd or window_title.", next_step="Get the hwnd from computer_list_windows or computer_find_apps.")
        target = wb.target_window(title=args.get("window_title"), hwnd=hwnd)
        out = uia.service.find(int(target["hwnd"]), limit=int(args.get("limit", 8)), **crit)
        wb._record_last_inspection(target)
        return _json_result(out)

    if name == "inspect_element":
        import uia

        return _json_result(
            uia.service.inspect(
                str(args["ref"]),
                text=bool(args.get("text", False)),
                max_chars=int(args.get("max_chars", 2000)),
                offset=int(args.get("offset", 0)),
            )
        )

    if name == "element_action":
        import uia

        return _json_result(
            uia.service.act(
                str(args["action"]),
                value=args.get("value"),
                ref=args.get("ref"),
                hwnd=_int(args, "hwnd"),
                name=args.get("name"),
                aid=args.get("automation_id"),
                role=args.get("role"),
                expected=args.get("expected"),
                observe=args.get("observe"),
                replace=bool(args.get("replace", False)),
            )
        )

    if name == "screenshot":
        hwnd, crop = _int(args, "hwnd"), None
        if args.get("ref"):
            import uia

            spot = uia.service.locate(str(args["ref"]))
            if hwnd is not None and hwnd != spot["hwnd"]:
                raise ToolError("invalid_argument", f"ref belongs to window {spot['hwnd']}, not {hwnd}.")
            hwnd = spot["hwnd"]
            r = spot["rect"]
            crop = {"left": r["left"] - 8, "top": r["top"] - 8, "width": r["width"] + 16, "height": r["height"] + 16}
        run, shown = (host or {}).get("run"), None
        if run:
            import observe

            def shown(window: int, img: Any, capture_id: str) -> None:
                observe.remember_shown(run, window, img, capture_id)

        metadata, b64 = wb.capture_screenshot(
            monitor=int(args.get("monitor", 1)),
            window_title=args.get("window_title") if hwnd is None else None,
            region=args.get("region"),
            max_width=int(args.get("max_width") or (2560 if (host or {}).get("max_pixels") else 1280)),
            quality=int(args.get("quality") or (host or {}).get("quality") or 75),
            show_cursor=bool(args.get("show_cursor", True)),
            hwnd=hwnd,
            area=str(args.get("area", "window")),
            method=str(args.get("method", "auto")),
            crop_px=crop,
            max_pixels=(host or {}).get("max_pixels") if args.get("max_width") is None else None,
            clock=clock,
            shown=shown,
        )
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text=_dumps(metadata)),
                types.ImageContent(type="image", data=b64, mimeType="image/jpeg"),
            ],
            isError=False,
        )

    if name == "list_windows":
        windows = wb.list_windows(
            visible_only=bool(args.get("visible_only", True)),
            limit=int(args.get("limit", 40)),
            monitor=int(args.get("monitor", 1)),
            query=args.get("query"),
        )
        rows = [_window_row(w, args.get("monitor") is not None) for w in windows]
        return _json_result({"count": len(rows), "windows": rows})

    if name == "ui_tree":
        return _json_result(
            wb.get_ui_tree(
                window_title=args.get("window_title"),
                hwnd=_int(args, "hwnd"),
                max_depth=int(args.get("max_depth", 4)),
                max_elements=int(args.get("max_elements", 120)),
                interactive_only=bool(args.get("interactive_only", True)),
                monitor=int(args.get("monitor", 1)),
                container=args.get("container"),
                detail=bool(args.get("detail", False)),
                changes_only=bool(args.get("changes_only", False)),
            )
        )

    if name == "cursor_info":
        info = wb.get_cursor_info(monitor=int(args.get("monitor", 1)))
        if args.get("diagnostics"):
            info["diagnostics"] = _diagnostics()
        return _json_result(info)

    if name == "wait":
        import uia

        return _json_result(
            uia.service.wait_for(
                str(args["until"]),
                timeout=float(args.get("seconds", 10)),
                hwnd=_int(args, "hwnd"),
                ref=args.get("ref"),
                name=args.get("name"),
                aid=args.get("automation_id"),
                role=args.get("role"),
                text=args.get("text"),
                window_title=args.get("window_title"),
            )
        )

    if name == "click":
        px, py, guard = _resolve_point(args, _extract_guard(args))
        return _json_result(
            wb.mouse_click(px, py, button=str(args.get("button", "left")), clicks=int(args.get("clicks", 1)), guard=guard)
        )

    if name == "move":
        px, py, guard = _resolve_point(args, _extract_guard(args))
        return _json_result(wb.mouse_move(px, py, guard=guard))

    if name == "drag":
        x1, y1, guard = _resolve_point(args, _extract_guard(args), "x1", "y1")
        x2, y2, guard = _resolve_point(args, guard, "x2", "y2")
        return _json_result(
            wb.mouse_drag(
                x1, y1, x2, y2, button=str(args.get("button", "left")), duration_ms=int(args.get("duration_ms", 300)), guard=guard
            )
        )

    if name == "scroll":
        px = py = None
        guard = _extract_guard(args)
        if args.get("ref") or (args.get("x") is not None and args.get("y") is not None):
            px, py, guard = _resolve_point(args, guard)
        return _json_result(
            wb.mouse_scroll(clicks=int(args["clicks"]), px=px, py=py, horizontal=bool(args.get("horizontal", False)), guard=guard)
        )

    if name == "type_text":
        return _json_result(
            wb.type_text(
                text=str(args["text"]),
                interval_ms=int(args.get("interval_ms", 5)),
                press_enter=bool(args.get("press_enter", False)),
                guard=_extract_guard(args),
            )
        )

    if name == "press_keys":
        return _json_result(wb.press_keys(keys_str=str(args["keys"]), repeat=int(args.get("repeat", 1)), guard=_extract_guard(args)))

    if name == "focus_window":
        w = wb.focus_window(title=args.get("title"), hwnd=_int(args, "hwnd"))
        out = {"ok": w["is_foreground"], **_window_row(w, False)}
        if not w["is_foreground"]:
            out["next"] = "Windows kept another window in front. Use element_action, which needs no focus, or ask the user to click the window."
        return _json_result(out)

    return _error_result({"error": "invalid_argument", "message": f"Unknown tool: {name}"})


def _diagnostics() -> dict[str, Any]:
    import importlib.util

    import apps
    import uia

    def present(module: str) -> bool:
        try:
            return importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            return False

    cached = apps._cache
    return {
        "server_version": SERVER_VERSION,
        "ui_automation": uia.service.diagnostics(),
        "window_capture": {"wgc": present("winrt.windows.graphics.capture"), "printwindow": True},
        "apps_cached": len(cached[1]) if cached else 0,
        "portable_config": os.path.isfile(apps.CONFIG_PATH),
        "emergency_stop": wb.is_emergency_stop_active(),
        "strict_focus_guard": os.environ.get("COMPUTER_STRICT_FOCUS_GUARD", "1") != "0",
        "point_guard": os.environ.get("COMPUTER_POINT_GUARD", "1") != "0",
    }


async def _on_list_tools(
    _ctx: Any, _params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    return types.ListToolsResult(tools=TOOLS)


_POINTS = {"click": [("x", "y")], "move": [("x", "y")], "scroll": [("x", "y")], "drag": [("x1", "y1"), ("x2", "y2")]}


def _scoped(name: str, args: dict[str, Any], limit: dict[str, Any]) -> types.CallToolResult:
    """Name the app a call would reach, or run it only if it still reaches an approved one."""
    import scope

    wb.check_emergency_stop()
    # CU-007: never permit allow_unverified_focus inside scoped calls
    safe_args = {k: v for k, v in args.items() if k != "allow_unverified_focus"}
    points, guard = [], _extract_guard(safe_args)
    if name != "scroll" or safe_args.get("ref") or (safe_args.get("x") is not None and safe_args.get("y") is not None):
        for kx, ky in _POINTS.get(name, []):
            px, py, guard = _resolve_point(safe_args, guard, kx, ky)
            points.append((px, py))
    found, front = scope.targets(name, safe_args, points, guard)
    if limit.get("describe"):
        return _json_result({"apps": found})
    scope.check(found, [str(k) for k in limit.get("allow") or []])
    # The input goes to the window just checked, even if another one comes to the front now.
    return _dispatch_sync(name, {**safe_args, "expected_hwnd": front} if front else safe_args)


# From the Agent Service, never offered to the model. They choose how much is looked at, not what may be done.
_HOST_KEYS = {"timing": bool, "observe": str, "run": str, "max_pixels": int, "quality": int, "precise": bool}
# The host's "light" default: looks only after input that has no result of its own.
_LIGHT_TOOLS = frozenset({"click", "drag", "scroll", "type_text", "press_keys"})


def _checked_host(host: Any) -> dict[str, Any]:
    if host is None:
        return {}
    ok = isinstance(host, dict) and all(k in _HOST_KEYS and type(v) is _HOST_KEYS[k] for k, v in host.items())
    if not ok or host.get("observe", "none") not in (*OBSERVE_AFTER["enum"], "light"):
        raise ToolError("invalid_argument", "Malformed _host parameter.")
    return host


def _watched_window(name: str, args: dict[str, Any]) -> int | None:
    """The window an action is aimed at, to see how it looks before. The action itself is checked separately."""
    if name in ("launch_app", "focus_window"):
        return None  # known only afterwards
    try:
        hwnd = _int(args, "hwnd") if name == "element_action" else _int(args, "expected_hwnd")
        if args.get("ref"):
            import uia

            hwnd = uia.service.window_of(str(args["ref"]))
        elif args.get("capture_id"):
            hwnd = wb.capture_window_of(str(args["capture_id"])) or hwnd
        hwnd = hwnd or wa.foreground()
        return (wa.ancestor(hwnd, wa.GA_ROOT) or hwnd) if hwnd else None
    except Exception:
        return None


def _act(name: str, args: dict[str, Any], limit: dict[str, Any] | None, host: dict[str, Any]) -> types.CallToolResult:
    """Do the action, then look once. The action runs exactly once, and a failed look never changes its result."""
    import observe

    args = dict(args)
    asked = args.pop("observe_after", None)
    if asked is not None and asked not in OBSERVE_AFTER["enum"]:
        raise ToolError("invalid_argument", f"observe_after must be one of: {', '.join(OBSERVE_AFTER['enum'])}.",
                        next_step="Nothing was done. Send the call again.")  # fmt: skip
    if limit is not None and limit.get("describe"):
        return _scoped(name, args, limit)
    mode = asked or host.get("observe") or "none"
    if name == "move" or (mode == observe.LIGHT and name not in _LIGHT_TOOLS):
        mode = "none"
    wb.check_emergency_stop()
    clock = observe.Stopwatch()
    visual = not args.get("ref") and name in _POINTS and any(args.get(kx) is not None for kx, _ in _POINTS[name])
    watcher = observe.Observer(mode, _watched_window(name, args) if mode != "none" else None, visual=visual, clock=clock, host=host)
    try:
        result = _scoped(name, args, limit) if limit is not None else _dispatch_sync(name, args)
        clock.lap("action")
        first = result.content[0]
        if result.is_error or not isinstance(first, types.TextContent):
            return result
        payload = json.loads(first.text)
        content: list[Any] = []
        if mode != "none":
            seen, jpeg = watcher.look(_int(payload, "hwnd"))
            payload["after"] = seen
            if jpeg:
                content.append(types.ImageContent(type="image", data=jpeg, mimeType="image/jpeg"))
        if host.get("timing"):
            payload["_timing"] = clock.done()
        return types.CallToolResult(content=[types.TextContent(type="text", text=_dumps(payload)), *content], isError=False)
    finally:
        watcher.close()


def _look(name: str, args: dict[str, Any], host: dict[str, Any]) -> types.CallToolResult:
    if not host:
        return _dispatch_sync(name, args)
    import observe

    clock = observe.Stopwatch()
    result = _dispatch_sync(name, args, host, clock)
    if name != "screenshot":
        clock.lap("read")
    first = result.content[0]
    if host.get("timing") and not result.is_error and isinstance(first, types.TextContent):
        payload = {**json.loads(first.text), "_timing": clock.done()}
        return types.CallToolResult(content=[types.TextContent(type="text", text=_dumps(payload)), *result.content[1:]], isError=False)
    return result


async def _on_call_tool(
    _ctx: Any, params: types.CallToolRequestParams
) -> types.CallToolResult:
    name = params.name
    try:
        raw = dict(params.arguments or {})
        scope = raw.pop("_scope", None)  # from the Agent Service, never offered to the model
        host = _checked_host(raw.pop("_host", None))
        raw.pop("allow_unverified_focus", None)  # CU-007: removed from model-callable args
        if scope is not None:
            # CU-001: validate strict _scope schema
            if not isinstance(scope, dict) or set(scope.keys()) - {"describe", "allow"}:
                raise ToolError("invalid_argument", "Malformed _scope parameter.")
            if "describe" in scope and not isinstance(scope["describe"], bool):
                raise ToolError("invalid_argument", "Malformed _scope.describe parameter.")
            if "allow" in scope and (not isinstance(scope["allow"], list) or not all(isinstance(x, str) for x in scope["allow"])):
                raise ToolError("invalid_argument", "Malformed _scope.allow parameter.")
        elif os.environ.get("COMPUTER_REQUIRE_SCOPE", "0") == "1" and name not in READ_ONLY:
            raise ToolError("permission_denied", "Scoped authorization (_scope) is required for acting tools.")
        args = _checked_args(name, raw)
        if name not in READ_ONLY:
            return await asyncio.to_thread(_act, name, args, scope, host)
        if name == "wait" and not args.get("until"):
            seconds = max(0.1, min(15.0, float(args.get("seconds", 1.0))))
            await asyncio.sleep(seconds)
            return _json_result({"waited_seconds": seconds})
        return await asyncio.to_thread(_look, name, args, host)
    except Exception as exc:
        return _error_result(_describe_error(exc))


server = Server(
    "mcp-computer-use",
    version=SERVER_VERSION,
    on_list_tools=_on_list_tools,
    on_call_tool=_on_call_tool,
)


async def main() -> None:
    wb.enable_dpi_awareness()
    estop_monitor = None
    if os.environ.get("COMPUTER_ENABLE_GLOBAL_ESTOP") == "1":
        estop_monitor = wb.GlobalEmergencyStopMonitor()
        estop_monitor.start()
    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())
    finally:
        if estop_monitor is not None:
            estop_monitor.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
