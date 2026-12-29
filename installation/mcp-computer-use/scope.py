"""Which application a call would reach.

The user can approve one app, or the whole desktop, for a run. The Agent Service keeps that approval, but only
this server knows the window behind a ref, a point or the keyboard focus. So it names the app before the user is
asked, and checks it again right before acting.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import win32_backend as wb
import winapi as wa
from cu_errors import ToolError

# Programs that can run whatever is typed, besides the shells apps.py refuses to start: Windows search and
# editors with a terminal. An approval for the whole desktop does not include them, only one by name.
_RUNS_COMMANDS = {
    "searchhost",
    "searchapp",
    "startmenuexperiencehost",
    "taskmgr",
    "powershell_ise",
    "windowsterminal",
    "code",
    "code - insiders",
    "cursor",
    "windsurf",
    "devenv",
    "idea64",
    "pycharm64",
    "webstorm64",
    "rider64",
}
_SYSTEM_KEYS = {"key": "shell:keys", "name": "Windows shortcuts", "sensitive": False}


def window_app(hwnd: int, *, focusing: bool = False) -> dict[str, Any]:
    import apps

    root = wa.ancestor(int(hwnd), wa.GA_ROOT) or int(hwnd)
    info = wa.identity(root)
    if not info["pid"]:
        raise ToolError("window_unavailable", f"Window {hwnd} no longer exists.")
    if not focusing and wb.is_own_chat(info):
        raise ToolError("permission_denied", "This is the chat you are running in, which you must not operate.")
    stem = Path(info["process"]).stem.lower()
    if stem == "explorer":
        if info["class"] in wb._SHELL_CLASSES:
            return {"key": "shell:taskbar", "name": "Taskbar and desktop", "sensitive": False}
        if info["class"] == "#32770":  # also the Run dialog
            return {"key": "shell:dialog", "name": "Windows dialogs", "sensitive": True}
        if info["class"] == "CabinetWClass":  # CU-005: File Explorer address bar executes commands
            return {"key": "shell:explorer", "name": "File Explorer", "sensitive": True}
    aumid = apps._sta(lambda: next((a for a in (apps._window_aumid(root), apps._process_aumid(info["pid"])) if apps._PACKAGED.match(a or "")), ""), 5.0)
    if aumid:
        name = next((a["name"] for a in apps.catalog()[0] if a["aumid"].lower() == aumid.lower()), "") or info["title"]
        return _app(f"pkg:{aumid.lower()}", name, bool(apps._BLOCKED_PACKAGE.search(aumid.split("!")[0])) or stem in _RUNS_COMMANDS)
    if not info["path"]:  # a protected process: this one window's program, never a whole class of them
        return _app(f"pid:{info['pid']}:{info['started']}", info["title"] or "Unknown program", True)
    return _app(f"exe:{apps._same(info['path'])}", apps._file_title(info["path"]), bool(apps._BLOCKED_EXE.match(stem)) or stem in _RUNS_COMMANDS)


def _app(key: str, name: str, sensitive: bool) -> dict[str, Any]:
    return {"key": key, "name": wb._truncate(name.strip() or "Unknown program", 60), "sensitive": bool(sensitive)}


def _leaves_the_app(keys: str) -> bool:
    vks = set(wb.parse_key_combo(keys))
    # CU-004: normalize generic + left/right Alt/Ctrl virtual keys and catch tab-switch / system hotkeys
    win = bool(vks & {0x5B, 0x5C})
    alt = bool(vks & {0x12, 0xA4, 0xA5})
    ctrl = bool(vks & {0x11, 0xA2, 0xA3})
    tab = 0x09 in vks
    esc = 0x1B in vks
    f4 = 0x73 in vks
    f6 = 0x75 in vks
    space = 0x20 in vks
    apps_key = 0x5D in vks
    l_key = ord("L") in vks
    d_key = ord("D") in vks
    digit_keys = bool(vks & set(range(0x31, 0x3A)))
    return (
        win
        or apps_key
        or f6
        or (alt and (tab or esc or f4 or space or d_key))
        or (ctrl and (esc or tab or l_key or digit_keys))
    )


def targets(name: str, args: dict[str, Any], points: list[tuple[int, int]], guard: dict[str, Any] | None) -> tuple[list[dict[str, Any]], int]:
    """The apps a call would reach, and the window physical input depends on (0 when it needs none).

    Raises what the action itself would raise, so nobody is asked to approve a call that cannot work.
    """
    if name == "launch_app":
        import apps

        app = apps._resolve(str(args["app"]))
        if app["windows"] and not args.get("new_instance"):  # returns the open window instead of starting anything
            return [window_app(app["windows"][0]["hwnd"], focusing=True)], 0
        reason = apps.launch_block_reason(app)
        if reason:
            raise ToolError("permission_denied", f"{app['name']} cannot be launched: {reason}.")
        key = f"pkg:{app['aumid'].lower()}" if app["type"] == "packaged" else f"exe:{apps._same(app['exe'])}"
        return [_app(key, app["name"], False)], 0
    if name == "element_action":
        if args.get("ref"):
            import uia

            return [window_app(uia.service.window_of(str(args["ref"])))], 0
        if args.get("hwnd") is None:
            raise ToolError("invalid_argument", "Give ref, or hwnd together with name or automation_id.")
        return [window_app(int(args["hwnd"]))], 0
    if name == "focus_window":
        if not args.get("title") and args.get("hwnd") is None:
            raise ToolError("invalid_argument", "Give hwnd or title.")
        hwnd = args.get("hwnd")
        return [window_app(int(wb.target_window(title=args.get("title"), hwnd=None if hwnd is None else int(hwnd))["hwnd"]), focusing=True)], 0

    verified = wb.verify_keyboard_target(guard) if name in ("type_text", "press_keys") else wb.verify_input_target(**(guard or {}))
    front = int(verified.get("hwnd") or 0)
    if not front:
        raise ToolError("window_unavailable", "No window is in front, so there is nothing to send input to.")
    found = [window_app(front)]
    for px, py in points:
        wb.check_point_target(px, py, guard)
        under = wa.window_from_point(px, py)
        if under:
            found.append(window_app(under))
    if name == "scroll" and not points:  # the wheel goes to the window under the pointer
        under = wa.window_from_point(*wb.get_cursor_pos())
        if under:
            found.append(window_app(under))
    if name == "press_keys" and _leaves_the_app(str(args["keys"])):
        found.append(_SYSTEM_KEYS)
    return list({a["key"]: a for a in found}.values()), front


def check(found: list[dict[str, Any]], allowed: list[str]) -> None:
    other = [a["name"] for a in found if a["key"] not in allowed]
    if other:
        raise ToolError("approval_needed", f"This would act in {', '.join(other)}, which is not what was approved.")
