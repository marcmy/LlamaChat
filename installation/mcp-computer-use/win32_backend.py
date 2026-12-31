"""Windows 11 Win32 + DPI-aware coordinate + hybrid vision/UIA backend.

Pure math, failsafe, and key-combo helpers can be imported and unit-tested
without touching the mouse, keyboard, or desktop. Heavy optional packages
(mss, PIL, comtypes, winrt) are imported lazily inside handlers so MCP server
startup stays well under llama-server's 10-second warmup timeout.
"""

from __future__ import annotations

import base64
import collections
import ctypes
from ctypes import wintypes
import io
import os
import re
import sys
import threading
import time
from typing import Any, Callable
import uuid

from cu_errors import ToolError
import hotkey_listener
import winapi as wa

# ---------------------------------------------------------------------------
# Constants & DPI Awareness
# ---------------------------------------------------------------------------

FAILSAFE_CORNER_PX = 2
MAX_TYPE_CHARS = 4000
MAX_TYPE_PAUSES_S = 30.0
MAX_KEY_REPEAT = 20

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

WHEEL_DELTA = 120

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

SW_RESTORE = 9
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
DWMWA_CLOAKED = 14

MONITORINFOF_PRIMARY = 1

EXTENDED_VKS = {
    0x21,  # VK_PRIOR (Page Up)
    0x22,  # VK_NEXT (Page Down)
    0x23,  # VK_END
    0x24,  # VK_HOME
    0x25,  # VK_LEFT
    0x26,  # VK_UP
    0x27,  # VK_RIGHT
    0x28,  # VK_DOWN
    0x2C,  # VK_SNAPSHOT (PrintScreen)
    0x2D,  # VK_INSERT
    0x2E,  # VK_DELETE
    0x5B,  # VK_LWIN
    0x5C,  # VK_RWIN
    0xA3,  # VK_RCONTROL
    0xA5,  # VK_RMENU
}

VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "alt": 0x12,
    "menu": 0x12,
    "lalt": 0xA4,
    "ralt": 0xA5,
    "shift": 0x10,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "win": 0x5B,
    "windows": 0x5B,
    "meta": 0x5B,
    "super": 0x5B,
    "lwin": 0x5B,
    "rwin": 0x5C,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "backspace": 0x08,
    "bs": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "insert": 0x2D,
    "ins": 0x2D,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "capslock": 0x14,
    "numlock": 0x90,
    "scrolllock": 0x91,
    "printscreen": 0x2C,
    "prtsc": 0x2C,
    "pause": 0x13,
    "apps": 0x5D,
    "volumemute": 0xAD,
    "volumedown": 0xAE,
    "volumeup": 0xAF,
    "playpause": 0xB3,
    "nexttrack": 0xB0,
    "prevtrack": 0xB1,
    ";": 0xBA,
    "semicolon": 0xBA,
    "=": 0xBB,
    "equals": 0xBB,
    ",": 0xBC,
    "comma": 0xBC,
    "-": 0xBD,
    "minus": 0xBD,
    ".": 0xBE,
    "period": 0xBE,
    "/": 0xBF,
    "slash": 0xBF,
    "`": 0xC0,
    "backtick": 0xC0,
    "[": 0xDB,
    "lbracket": 0xDB,
    "\\": 0xDC,
    "backslash": 0xDC,
    "]": 0xDD,
    "rbracket": 0xDD,
    "'": 0xDE,
    "quote": 0xDE,
}

for _i in range(1, 25):
    VK_MAP[f"f{_i}"] = 0x6F + _i
for _c in "abcdefghijklmnopqrstuvwxyz":
    VK_MAP[_c] = ord(_c.upper())
for _d in "0123456789":
    VK_MAP[_d] = ord(_d)

MODIFIER_VKS = {0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5}

INTERACTIVE_UIA_TYPES = {
    "Button",
    "Edit",
    "Document",
    "ComboBox",
    "CheckBox",
    "RadioButton",
    "MenuItem",
    "TabItem",
    "ListItem",
    "TreeItem",
    "Hyperlink",
    "Slider",
    "ToolBar",
    "SplitButton",
    "Spinner",
}


class FailsafeTriggeredError(RuntimeError):
    """Raised when the mouse cursor sits in the top-left corner failsafe zone."""


class FocusGuardError(RuntimeError):
    """Raised when the foreground window or screenshot freshness fails verification."""


class EmergencyStopError(RuntimeError):
    """Raised when the emergency stop latch is active."""


_state_lock = threading.Lock()
_last_inspection: dict[str, Any] | None = None
_held_mouse_buttons: set[str] = set()
_held_vks: set[int] = set()
_emergency_stop_flag = False

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
ESTOP_HOTKEY_ID = 1


# ---------------------------------------------------------------------------
# 64-bit safe Win32 INPUT structures
# ---------------------------------------------------------------------------

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_union", _INPUT_UNION),
    ]


class MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


_dpi_initialized = False


def enable_dpi_awareness() -> None:
    """Enable per-monitor v2 DPI awareness once per process."""
    global _dpi_initialized
    if _dpi_initialized or sys.platform != "win32":
        return
    _dpi_initialized = True
    user32 = ctypes.windll.user32
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Pure Coordinate, Failsafe, and Key Parsing Helpers (unit-tested)
# ---------------------------------------------------------------------------


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def norm_to_px(x: float, y: float, bounds: dict[str, int]) -> tuple[int, int]:
    """Map normalized 0..1000 coordinates to physical pixels inside bounds."""
    left = int(bounds["left"])
    top = int(bounds["top"])
    width = max(1, int(bounds["width"]))
    height = max(1, int(bounds["height"]))
    nx = clamp(float(x), 0.0, 1000.0)
    ny = clamp(float(y), 0.0, 1000.0)
    px = left + round(nx * (width - 1) / 1000.0)
    py = top + round(ny * (height - 1) / 1000.0)
    return (int(px), int(py))


def px_to_norm(px: float, py: float, bounds: dict[str, int]) -> list[int]:
    """Map physical pixels to normalized 0..1000 coordinates relative to bounds."""
    left = int(bounds["left"])
    top = int(bounds["top"])
    width = max(1, int(bounds["width"]))
    height = max(1, int(bounds["height"]))
    nx = round((float(px) - left) * 1000.0 / width)
    ny = round((float(py) - top) * 1000.0 / height)
    return [int(nx), int(ny)]


def px_to_sendinput_abs(px: float, py: float, virtual_bounds: dict[str, int]) -> tuple[int, int]:
    """Map physical desktop coordinates to SendInput 0..65535 virtual-desk units."""
    left = int(virtual_bounds["left"])
    top = int(virtual_bounds["top"])
    width = max(2, int(virtual_bounds["width"]))
    height = max(2, int(virtual_bounds["height"]))
    dx = round((float(px) - left) * 65535.0 / (width - 1))
    dy = round((float(py) - top) * 65535.0 / (height - 1))
    return (int(clamp(dx, 0, 65535)), int(clamp(dy, 0, 65535)))


def check_failsafe(cursor_pos: tuple[int, int] | None = None) -> tuple[int, int]:
    """Raise FailsafeTriggeredError if the cursor is inside the top-left corner."""
    pos = get_cursor_pos() if cursor_pos is None else cursor_pos
    x, y = int(pos[0]), int(pos[1])
    if 0 <= x <= FAILSAFE_CORNER_PX and 0 <= y <= FAILSAFE_CORNER_PX:
        raise FailsafeTriggeredError(
            "Failsafe triggered: cursor is in top-left corner (0, 0). "
            "Move mouse away from corner to resume."
        )
    return (x, y)


# ---------------------------------------------------------------------------
# Emergency Stop Latch, Held-Input Release, & Foreground Focus Guard
# ---------------------------------------------------------------------------


def get_emergency_stop_path() -> str:
    override = (os.environ.get("AGENT_EMERGENCY_STOP_FILE") or "").strip()
    if override:
        return os.path.abspath(override)
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "llama-cpp-agent", "emergency.stop")


def is_emergency_stop_active(stop_file: str | None = None) -> bool:
    with _state_lock:
        if _emergency_stop_flag:
            return True
    target = stop_file or get_emergency_stop_path()
    return os.path.exists(target)


def release_all_held_inputs(*, release_common_modifiers: bool = False) -> dict[str, Any]:
    with _state_lock:
        buttons = list(_held_mouse_buttons)
        _held_mouse_buttons.clear()
        vks = list(_held_vks)
        _held_vks.clear()

    if release_common_modifiers:
        for b in ("left", "right", "middle"):
            if b not in buttons:
                buttons.append(b)
        for mod_vk in (0x11, 0x10, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5):
            if mod_vk not in vks:
                vks.append(mod_vk)

    events: list[INPUT] = []
    for btn in buttons:
        try:
            _, up_flag = _button_flags(btn)
            events.append(_make_mouse_input(flags=up_flag))
        except Exception:
            pass
    for vk in vks:
        flags = (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0) | KEYEVENTF_KEYUP
        events.append(_make_key_input(vk=vk, flags=flags))

    if events:
        try:
            _send_inputs(events)
        except Exception:
            pass
    return {"released_buttons": buttons, "released_vks": vks}


def trigger_emergency_stop(reason: str = "manual", stop_file: str | None = None) -> dict[str, Any]:
    global _emergency_stop_flag
    with _state_lock:
        _emergency_stop_flag = True
    target = stop_file or get_emergency_stop_path()
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            import json as _json

            _json.dump({"reason": reason, "triggeredAt": int(time.time() * 1000)}, fh)
    except Exception:
        pass
    released = release_all_held_inputs(release_common_modifiers=True)
    return {"active": True, "reason": reason, "latch_path": target, **released}


def clear_emergency_stop(stop_file: str | None = None) -> None:
    global _emergency_stop_flag
    with _state_lock:
        _emergency_stop_flag = False
    target = stop_file or get_emergency_stop_path()
    try:
        if os.path.exists(target):
            os.remove(target)
    except Exception:
        pass


def check_emergency_stop(stop_file: str | None = None) -> None:
    if is_emergency_stop_active(stop_file):
        release_all_held_inputs(release_common_modifiers=True)
        raise EmergencyStopError(
            "Emergency stop is active. Held inputs released. Clear emergency stop before resuming."
        )


def _record_last_inspection(info: dict[str, Any] | None, captured_at_ms: int | None = None, *, named: bool = True) -> None:
    """named: the caller chose this window. False when it merely was in front, which says nothing about intent."""
    global _last_inspection
    if not info:
        return
    with _state_lock:
        _last_inspection = {
            "hwnd": int(info.get("hwnd", 0)),
            "process": str(info.get("process", "")),
            "title": str(info.get("title", "")),
            "pid": int(info.get("pid", 0)),
            "named": named,
            "captured_at_ms": int(time.time() * 1000) if captured_at_ms is None else int(captured_at_ms),
        }


def get_last_inspection() -> dict[str, Any] | None:
    with _state_lock:
        return dict(_last_inspection) if _last_inspection else None


def get_foreground_window_info() -> dict[str, Any] | None:
    enable_dpi_awareness()
    fg_hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    if not fg_hwnd:
        return None
    return _describe_window(fg_hwnd)


def _normalize_proc_name(name: str) -> str:
    low = (name or "").strip().lower()
    return low[:-4] if low.endswith(".exe") else low


DEFAULT_MAX_INSPECTION_AGE_MS = 30000

# Window titles of the chat that runs this agent, as a tab or an installed app. Input sent there would be
# submitted as if the user had written it.
# CU-003: broader LlamaChat title detection (incl. unread badge prefixes like "(1) LlamaChat" and "LlamaChat: ...")
_OWN_CHAT_TITLE = re.compile(r"(?:^|\(\d+\)\s*|\s[-\u2013\u2014]\s)Llama ?Chat(?:\s*[-\u2013\u2014:|].*)?$", re.I)


def is_own_chat(info: dict[str, Any] | None) -> bool:
    return bool(_OWN_CHAT_TITLE.search(str((info or {}).get("title", "")).strip()))


def verify_keyboard_target(guard: dict[str, Any] | None = None) -> dict[str, Any]:
    """Typing needs a window the caller chose, not just whichever one was in front when it looked around."""
    guard = guard or {}
    strict = os.environ.get("COMPUTER_STRICT_FOCUS_GUARD", "1") != "0" and not guard.get("allow_unverified_focus")
    chosen = guard.get("expected_hwnd") is not None or guard.get("expected_process") or guard.get("expected_title_contains")
    if strict and not chosen and not (get_last_inspection() or {}).get("named"):
        front = get_foreground_window_info() or {}
        raise FocusGuardError(
            f"No target window was chosen. In front now: {str(front.get('title', ''))[:60]!r} ({front.get('process', 'unknown')}). "
            "Pass expected_hwnd, or focus or inspect the intended window by hwnd first."
        )
    return verify_input_target(**guard)


def verify_input_target(
    *,
    expected_hwnd: int | None = None,
    expected_process: str | None = None,
    expected_title_contains: str | None = None,
    screenshot_captured_at: int | None = None,
    max_screenshot_age_ms: int = 15000,
    max_inspection_age_ms: int = DEFAULT_MAX_INSPECTION_AGE_MS,
    require_match_last_inspection: bool = False,
    allow_unverified_focus: bool = False,
    foreground_info: dict[str, Any] | None = None,
    now_ms: int | None = None,
    last_inspection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    strict_env = os.environ.get("COMPUTER_STRICT_FOCUS_GUARD", "1") != "0"
    use_strict = (require_match_last_inspection or strict_env) and not allow_unverified_focus
    cur_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)

    if screenshot_captured_at is not None:
        age_ms = cur_ms - int(screenshot_captured_at)
        max_age = max(100, int(max_screenshot_age_ms))
        if age_ms > max_age:
            raise FocusGuardError(
                f"Screenshot is stale ({age_ms}ms old > {max_age}ms limit). Capture a fresh screenshot before sending input."
            )

    has_expectation = (
        expected_hwnd is not None
        or bool(expected_process)
        or bool(expected_title_contains)
        or use_strict
    )
    fg = get_foreground_window_info() if foreground_info is None else foreground_info
    insp = get_last_inspection() if last_inspection is None else last_inspection

    if has_expectation and not fg:
        raise FocusGuardError("No active foreground window available to verify target.")

    if is_own_chat(fg):
        raise FocusGuardError("The window in front is the chat you are running in. Input there would be sent as a user message. Aborting input.")

    if fg:
        if expected_hwnd is not None and int(fg.get("hwnd", 0)) != int(expected_hwnd):
            raise FocusGuardError(
                f"Foreground HWND changed (expected {expected_hwnd}, got {fg.get('hwnd')} / {fg.get('title')!r}). Aborting input."
            )
        if expected_process:
            exp_p = _normalize_proc_name(expected_process)
            act_p = _normalize_proc_name(str(fg.get("process", "")))
            if exp_p != act_p:
                raise FocusGuardError(
                    f"Foreground process changed (expected {expected_process!r}, got {fg.get('process')!r}). Aborting input."
                )
        if expected_title_contains:
            needle = expected_title_contains.strip().lower()
            actual_title = str(fg.get("title", "")).lower()
            if needle not in actual_title:
                raise FocusGuardError(
                    f"Foreground title mismatch (expected substring {expected_title_contains!r}, got {fg.get('title')!r}). Aborting input."
                )
        if use_strict and expected_hwnd is None:
            if not insp or int(insp.get("hwnd", 0)) == 0:
                raise FocusGuardError(
                    "Strict focus guard blocked input: inspect the target first (screenshot, ui_tree, cursor_info, or focus_window) or pass expected_hwnd."
                )
            insp_age = cur_ms - int(insp.get("captured_at_ms", 0))
            max_insp_age = max(100, int(max_inspection_age_ms))
            if insp_age > max_insp_age:
                raise FocusGuardError(
                    f"Last inspection is stale ({insp_age}ms old > {max_insp_age}ms limit). Re-inspect target before sending input."
                )
            if int(fg.get("hwnd", 0)) != int(insp["hwnd"]):
                raise FocusGuardError(
                    f"Foreground window switched since last inspection (inspected {insp['hwnd']} / {insp.get('title')!r}, active {fg.get('hwnd')} / {fg.get('title')!r}). Aborting input."
                )

    return fg or {}


_SHELL_CLASSES = {"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW", "XamlExplorerHostIslandWindow"}


def check_point_target(px: int, py: int, guard: dict[str, Any] | None = None) -> None:
    """Refuse a click that would land on a window other than the verified one.

    The foreground check alone is not enough: an always-on-top or notification
    window can cover the point while the intended window still has the focus.
    """
    if (guard or {}).get("allow_unverified_focus") or "0" in (
        os.environ.get("COMPUTER_POINT_GUARD"),
        os.environ.get("COMPUTER_STRICT_FOCUS_GUARD"),
    ):
        return
    at = wa.ancestor(wa.window_from_point(int(px), int(py)), wa.GA_ROOT)
    fg = wa.foreground()
    if not at or not fg or at == fg or wa.same_window_family(at, fg) or wa.window_pid(at) == wa.window_pid(fg):
        return
    if wa.class_name(at) in _SHELL_CLASSES:
        return
    info = wa.identity(at)
    raise FocusGuardError(
        f"Point ({px}, {py}) is covered by {info['title'][:60]!r} ({info['process']}, hwnd {at}), not by the active window. Aborting input."
    )


class GlobalEmergencyStopMonitor:
    """Opt-in Win32 global hotkey monitor (Ctrl+Alt+Shift+Esc) for emergency stop."""

    def __init__(self, reason: str = "Global hotkey Ctrl+Alt+Shift+Esc") -> None:
        self._reason = reason
        self._thread: threading.Thread | None = None
        self._thread_id = 0
        self._ready = threading.Event()
        self.registered = False

    def start(self) -> bool:
        if sys.platform != "win32" or self._thread is not None:
            return False
        self._thread = threading.Thread(target=self._run, name="estop-hotkey", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return self.registered

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = int(kernel32.GetCurrentThreadId())
        mods = MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT
        vk_escape = 0x1B
        self.registered = bool(user32.RegisterHotKey(None, ESTOP_HOTKEY_ID, mods, vk_escape))
        self._ready.set()
        if not self.registered:
            return
        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == ESTOP_HOTKEY_ID:
                    trigger_emergency_stop(self._reason)
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            try:
                user32.UnregisterHotKey(None, ESTOP_HOTKEY_ID)
            except Exception:
                pass

    def stop(self) -> None:
        if sys.platform == "win32" and self._thread_id:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=1.5)
            self._thread = None


def parse_key_combo(keys_str: str) -> list[int]:
    """Parse a hotkey string such as 'ctrl+shift+esc' into Win32 virtual-key codes."""
    raw = (keys_str or "").strip()
    if not raw:
        raise ValueError("Empty key combo.")

    # Preserve '+' literal when passed alone or as 'ctrl++'
    tokens: list[str] = []
    if raw == "+":
        tokens = ["equals"]
    else:
        for part in raw.split("+"):
            key = part.strip().lower()
            if not key:
                raise ValueError(f"Invalid key combo syntax: {keys_str!r}")
            tokens.append(key)

    vks: list[int] = []
    for key in tokens:
        if key == "plus":
            vk = VK_MAP["="]
        elif key in VK_MAP:
            vk = VK_MAP[key]
        else:
            raise ValueError(f"Unknown key name: {key!r} (in {keys_str!r})")
        vks.append(vk)
    return vks


# ---------------------------------------------------------------------------
# Win32 Screen, Cursor & Window Queries
# ---------------------------------------------------------------------------


def get_virtual_bounds() -> dict[str, int]:
    enable_dpi_awareness()
    user32 = ctypes.windll.user32
    return {
        "left": int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN)),
        "top": int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN)),
        "width": max(1, int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))),
        "height": max(1, int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))),
    }


def get_monitors() -> list[dict[str, Any]]:
    """Return monitor list: index 0 = virtual desktop, 1 = primary, 2..N = others."""
    enable_dpi_awareness()
    user32 = ctypes.windll.user32
    detected: list[dict[str, Any]] = []

    monitor_enum_proc = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def _cb(hmon: int, _hdc: int, _rect: Any, _lparam: int) -> bool:
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            detected.append(
                {
                    "left": int(r.left),
                    "top": int(r.top),
                    "width": max(1, int(r.right - r.left)),
                    "height": max(1, int(r.bottom - r.top)),
                    "is_primary": bool(info.dwFlags & MONITORINFOF_PRIMARY),
                }
            )
        return True

    user32.EnumDisplayMonitors(None, None, monitor_enum_proc(_cb), 0)
    # Sort primary monitor first so index 1 is always the primary display.
    detected.sort(key=lambda m: (0 if m["is_primary"] else 1, m["left"], m["top"]))

    virt = get_virtual_bounds()
    monitors: list[dict[str, Any]] = [
        {
            "index": 0,
            "left": virt["left"],
            "top": virt["top"],
            "width": virt["width"],
            "height": virt["height"],
            "is_primary": False,
        }
    ]
    for idx, mon in enumerate(detected, start=1):
        monitors.append({"index": idx, **mon})
    return monitors


def get_monitor_bounds(monitor_index: int = 1) -> dict[str, Any]:
    monitors = get_monitors()
    for mon in monitors:
        if mon["index"] == monitor_index:
            return mon
    if monitor_index == 1 and len(monitors) > 1:
        return monitors[1]
    return monitors[0]


def get_cursor_pos() -> tuple[int, int]:
    enable_dpi_awareness()
    pt = wintypes.POINT()
    if not ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
        return (0, 0)
    return (int(pt.x), int(pt.y))


def get_cursor_info(monitor: int = 1) -> dict[str, Any]:
    monitors = get_monitors()
    bounds = get_monitor_bounds(monitor)
    px, py = get_cursor_pos()
    fg_hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    fg_info = _describe_window(fg_hwnd, bounds) if fg_hwnd else None
    _record_last_inspection(fg_info, named=False)
    return {
        "cursor_px": [px, py],
        "cursor_norm": px_to_norm(px, py, bounds),
        "monitor": bounds["index"],
        "monitor_bounds_px": {
            "left": bounds["left"],
            "top": bounds["top"],
            "width": bounds["width"],
            "height": bounds["height"],
        },
        "monitors": monitors,
        "active_window": fg_info,
        "emergency_stop_active": is_emergency_stop_active(),
        "last_inspection": get_last_inspection(),
    }


def _get_process_name(pid: int) -> str:
    if pid <= 0:
        return ""
    # CU-012: private typed WinDLL so 64-bit HANDLE is never truncated to 32-bit c_int
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf_len = wintypes.DWORD(512)
        buf = ctypes.create_unicode_buffer(buf_len.value)
        if k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
            return os.path.basename(buf.value)
        return ""
    finally:
        k32.CloseHandle(handle)


def _is_window_cloaked(hwnd: int) -> bool:
    try:
        dwmapi = ctypes.windll.dwmapi
        cloaked = wintypes.DWORD(0)
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return hr == 0 and cloaked.value != 0
    except Exception:
        return False


def _describe_window(hwnd: int, ref_bounds: dict[str, int] | None = None) -> dict[str, Any]:
    user32 = ctypes.windll.user32
    length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
    title = ""
    if length > 0:
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
        title = buf.value

    rect = wintypes.RECT()
    user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect))
    left, top, right, bottom = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    width = max(0, right - left)
    height = max(0, bottom - top)

    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    fg_hwnd = int(user32.GetForegroundWindow() or 0)

    bounds = ref_bounds or get_monitor_bounds(1)
    n1 = px_to_norm(left, top, bounds)
    n2 = px_to_norm(right, bottom, bounds)

    return {
        "hwnd": int(hwnd),
        "title": title,
        "process": _get_process_name(int(pid.value)),
        "pid": int(pid.value),
        "is_foreground": int(hwnd) == fg_hwnd,
        "is_minimized": bool(user32.IsIconic(wintypes.HWND(hwnd))),
        "rect_px": {"left": left, "top": top, "width": width, "height": height},
        "rect_norm": {
            "x": n1[0],
            "y": n1[1],
            "width": max(0, n2[0] - n1[0]),
            "height": max(0, n2[1] - n1[1]),
        },
    }


def list_windows(
    visible_only: bool = True, limit: int = 40, monitor: int = 1, query: str | None = None
) -> list[dict[str, Any]]:
    enable_dpi_awareness()
    ref_bounds = get_monitor_bounds(monitor)
    needle = (query or "").strip().lower()
    results: list[dict[str, Any]] = []
    for hwnd in wa.top_level_windows():
        if visible_only and (not wa.is_visible(hwnd) or wa.is_cloaked(hwnd)):
            continue
        info = _describe_window(hwnd, ref_bounds)
        if visible_only and (
            not info["title"].strip() or info["rect_px"]["width"] <= 0 or info["rect_px"]["height"] <= 0
        ):
            continue
        if needle and needle not in info["title"].lower() and needle not in info["process"].lower():
            continue
        results.append(info)
    results.sort(key=lambda w: (0 if w["is_foreground"] else 1, 1 if w["is_minimized"] else 0, w["title"].lower()))
    return results[: int(clamp(limit, 1, 400))]


def _rank_windows(title: str | None) -> list[tuple[int, dict[str, Any]]]:
    """Visible windows matching a title or process, best first, with their match score."""
    needle = (title or "").strip().lower()
    if not needle:
        return []
    ranked = []
    for w in list_windows(visible_only=True, limit=400):
        t = w["title"].lower()
        if t == needle:
            score = 100
        elif t.startswith(needle):
            score = 70
        elif needle in t:
            score = 40
        elif needle in w["process"].lower():
            score = 20
        else:
            continue
        ranked.append((score, w))
    ranked.sort(key=lambda x: x[0] + (5 if x[1]["is_foreground"] else 0) + (0 if x[1]["is_minimized"] else 3), reverse=True)
    return ranked


def find_window(title: str | None = None, hwnd: int | None = None) -> dict[str, Any] | None:
    enable_dpi_awareness()
    if hwnd is not None:
        return _describe_window(int(hwnd)) if wa.is_window(int(hwnd)) else None
    ranked = _rank_windows(title)
    return ranked[0][1] if ranked else None


def target_window(title: str | None = None, hwnd: int | None = None) -> dict[str, Any]:
    """Resolve one window or explain why that is impossible. Never guesses between equal matches."""
    if hwnd is not None:
        info = find_window(hwnd=hwnd)
        if info is None:
            raise ToolError("window_unavailable", f"Window {hwnd} no longer exists.")
        return info
    ranked = _rank_windows(title)
    if not ranked:
        raise ToolError("window_unavailable", f"No open window matches {title!r}.", next_step="Check computer_list_windows or computer_find_apps.")
    best = max(score for score, _ in ranked)
    same = [w for score, w in ranked if score == best]
    if len(same) > 1 and not same[0]["is_foreground"]:
        raise ToolError(
            "target_ambiguous",
            f"{len(same)} windows match {title!r}.",
            candidates=[{"hwnd": w["hwnd"], "title": _truncate(w["title"], 80), "process": w["process"]} for w in same[:6]],
        )
    return same[0]


def focus_window(title: str | None = None, hwnd: int | None = None) -> dict[str, Any]:
    check_emergency_stop()
    check_failsafe()
    if not title and hwnd is None:
        raise ToolError("invalid_argument", "Give hwnd or title.")
    target = target_window(title=title, hwnd=hwnd)
    if is_own_chat(target):
        raise FocusGuardError("Refusing to focus LlamaChat window.")

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    h = wintypes.HWND(int(target["hwnd"]))

    if user32.IsIconic(h):
        user32.ShowWindow(h, SW_RESTORE)
        time.sleep(0.08)

    if not user32.SetForegroundWindow(h):
        fg = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        cur_tid = kernel32.GetCurrentThreadId()
        if fg_tid and fg_tid != cur_tid:
            user32.AttachThreadInput(fg_tid, cur_tid, True)
            try:
                user32.BringWindowToTop(h)
                user32.SetForegroundWindow(h)
            finally:
                user32.AttachThreadInput(fg_tid, cur_tid, False)
        else:
            user32.BringWindowToTop(h)
            user32.SetForegroundWindow(h)

    time.sleep(0.05)
    focused = _describe_window(int(target["hwnd"]))
    _record_last_inspection(focused)
    return focused


# ---------------------------------------------------------------------------
# Win32 SendInput Helpers
# ---------------------------------------------------------------------------


def _send_inputs(inputs: list[INPUT]) -> int:
    if not inputs:
        return 0
    arr = (INPUT * len(inputs))(*inputs)
    sent = ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
    if sent != len(inputs):
        raise RuntimeError(f"SendInput sent {sent}/{len(inputs)} events (desktop may be locked or elevated).")
    return int(sent)


def _make_mouse_input(dx: int = 0, dy: int = 0, mouse_data: int = 0, flags: int = 0) -> INPUT:
    return INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=ctypes.c_uint32(mouse_data).value,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        ),
    )


def _make_key_input(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    return INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0),
    )


def _button_flags(button: str) -> tuple[int, int]:
    b = (button or "left").strip().lower()
    if b == "left":
        return (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP)
    if b == "right":
        return (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP)
    if b == "middle":
        return (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP)
    raise ValueError(f"Invalid mouse button: {button!r}. Expected 'left', 'right', or 'middle'.")


def mouse_move(
    px: int,
    py: int,
    *,
    _check_safety: bool = True,
    guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    enable_dpi_awareness()
    if _check_safety:
        check_emergency_stop()
        check_failsafe()
        verify_input_target(**(guard or {}))
    virt = get_virtual_bounds()
    dx, dy = px_to_sendinput_abs(px, py, virt)
    flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    _send_inputs([_make_mouse_input(dx=dx, dy=dy, flags=flags)])
    actual = get_cursor_pos()
    return {"moved_to_px": [actual[0], actual[1]], "target_px": [int(px), int(py)]}


def mouse_click(
    px: int,
    py: int,
    button: str = "left",
    clicks: int = 1,
    guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    check_emergency_stop()
    check_failsafe()
    verify_input_target(**(guard or {}))
    down_flag, up_flag = _button_flags(button)
    safe_clicks = int(clamp(clicks, 1, 3))
    check_point_target(px, py, guard)
    mouse_move(px, py, _check_safety=False)
    time.sleep(0.02)
    for i in range(safe_clicks):
        if i > 0:
            time.sleep(0.05)
        check_emergency_stop()
        check_failsafe()
        verify_input_target(**(guard or {}))
        check_point_target(px, py, guard)
        _send_inputs([_make_mouse_input(flags=down_flag), _make_mouse_input(flags=up_flag)])
    return {"clicked_px": [int(px), int(py)], "button": button, "clicks": safe_clicks}


def mouse_drag(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    button: str = "left",
    duration_ms: int = 300,
    guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    check_emergency_stop()
    check_failsafe()
    verify_input_target(**(guard or {}))
    down_flag, up_flag = _button_flags(button)
    safe_ms = int(clamp(duration_ms, 50, 3000))
    steps = max(4, min(40, safe_ms // 16))
    check_point_target(x1, y1, guard)
    check_point_target(x2, y2, guard)
    mouse_move(x1, y1, _check_safety=False)
    time.sleep(0.02)
    check_emergency_stop()
    check_failsafe()
    verify_input_target(**(guard or {}))
    # CU-008: record held button BEFORE SendInput and guard release in finally
    with _state_lock:
        _held_mouse_buttons.add(button)
    try:
        _send_inputs([_make_mouse_input(flags=down_flag)])
        sleep_s = (safe_ms / 1000.0) / steps
        for i in range(1, steps + 1):
            time.sleep(sleep_s)
            check_emergency_stop()
            check_failsafe()
            t = i / steps
            cx = round(x1 + (x2 - x1) * t)
            cy = round(y1 + (y2 - y1) * t)
            mouse_move(cx, cy, _check_safety=False)
    finally:
        with _state_lock:
            _held_mouse_buttons.discard(button)
        try:
            _send_inputs([_make_mouse_input(flags=up_flag)])
        except Exception:
            pass
    return {
        "from_px": [int(x1), int(y1)],
        "to_px": [int(x2), int(y2)],
        "button": button,
        "duration_ms": safe_ms,
    }


def mouse_scroll(
    clicks: int,
    px: int | None = None,
    py: int | None = None,
    horizontal: bool = False,
    guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    check_emergency_stop()
    check_failsafe()
    verify_input_target(**(guard or {}))
    if px is not None and py is not None:
        check_point_target(px, py, guard)
        mouse_move(px, py, _check_safety=False)
        time.sleep(0.015)
    safe_clicks = int(clamp(clicks, -50, 50))
    flag = MOUSEEVENTF_HWHEEL if horizontal else MOUSEEVENTF_WHEEL
    _send_inputs([_make_mouse_input(mouse_data=safe_clicks * WHEEL_DELTA, flags=flag)])
    return {"clicks": safe_clicks, "horizontal": bool(horizontal)}


def type_text(
    text: str,
    interval_ms: int = 5,
    press_enter: bool = False,
    guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    check_emergency_stop()
    check_failsafe()
    start = verify_keyboard_target(guard).get("hwnd")
    if text is None:
        text = ""
    if len(text) > MAX_TYPE_CHARS:
        raise ValueError(f"Text too long ({len(text)} chars); max is {MAX_TYPE_CHARS}.")
    safe_interval_s = clamp(interval_ms, 0, 200) / 1000.0
    # the caller stops waiting after a while and must not find us still typing
    pauses_end = time.monotonic() + MAX_TYPE_PAUSES_S

    typed = 0
    for idx, ch in enumerate(text):
        # CU-008: check focus/estop every 5 chars AND always before newlines
        if idx % 5 == 0 or ch == "\n":
            check_emergency_stop()
            check_failsafe()
            front = get_foreground_window_info() or {}
            if idx and front.get("hwnd") != start:
                raise FocusGuardError(
                    f"Typing stopped after {typed} of {len(text)} characters: {str(front.get('title', ''))[:60]!r} came to the front. "
                    "Read the field before you continue, and send only what is missing."
                )
        if ch == "\r":
            continue
        if ch == "\n":
            _send_inputs([_make_key_input(vk=0x0D), _make_key_input(vk=0x0D, flags=KEYEVENTF_KEYUP)])
        elif ch == "\t":
            _send_inputs([_make_key_input(vk=0x09), _make_key_input(vk=0x09, flags=KEYEVENTF_KEYUP)])
        else:
            utf16 = ch.encode("utf-16-le")
            events: list[INPUT] = []
            for j in range(0, len(utf16), 2):
                code_unit = int.from_bytes(utf16[j : j + 2], "little")
                events.append(_make_key_input(scan=code_unit, flags=KEYEVENTF_UNICODE))
            for j in range(0, len(utf16), 2):
                code_unit = int.from_bytes(utf16[j : j + 2], "little")
                events.append(_make_key_input(scan=code_unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
            _send_inputs(events)
        typed += 1
        if safe_interval_s > 0 and time.monotonic() < pauses_end:
            time.sleep(safe_interval_s)

    if press_enter:
        check_emergency_stop()
        check_failsafe()
        verify_input_target(**(guard or {}))
        _send_inputs([_make_key_input(vk=0x0D), _make_key_input(vk=0x0D, flags=KEYEVENTF_KEYUP)])

    return {"chars_typed": typed, "pressed_enter": bool(press_enter)}


def press_keys(
    keys_str: str,
    repeat: int = 1,
    guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    check_emergency_stop()
    check_failsafe()
    verify_keyboard_target(guard)
    vks = parse_key_combo(keys_str)
    safe_repeat = int(clamp(repeat, 1, MAX_KEY_REPEAT))

    # Split leading modifiers vs main key(s); if all keys are modifiers, treat last as main.
    modifiers = vks[:-1]
    main_vk = vks[-1]
    if not modifiers and hotkey_listener.is_dictation_key(main_vk):
        raise ValueError(f"{keys_str} is the key the user dictates with, so it does not reach the window. Do this another way, for example through a menu.")

    pressed_mods: list[int] = []
    try:
        for vk in modifiers:
            flags = KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
            _send_inputs([_make_key_input(vk=vk, flags=flags)])
            pressed_mods.append(vk)
            with _state_lock:
                _held_vks.add(vk)
        if pressed_mods:
            time.sleep(0.015)
        main_flags = KEYEVENTF_EXTENDEDKEY if main_vk in EXTENDED_VKS else 0
        for i in range(safe_repeat):
            if i > 0:
                time.sleep(0.03)
                check_emergency_stop()
                check_failsafe()
                verify_keyboard_target(guard)
            _send_inputs(
                [
                    _make_key_input(vk=main_vk, flags=main_flags),
                    _make_key_input(vk=main_vk, flags=main_flags | KEYEVENTF_KEYUP),
                ]
            )
    finally:
        for vk in reversed(pressed_mods):
            with _state_lock:
                _held_vks.discard(vk)
            flags = (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0) | KEYEVENTF_KEYUP
            try:
                _send_inputs([_make_key_input(vk=vk, flags=flags)])
            except Exception:
                pass

    return {"keys": keys_str, "repeat": safe_repeat}


# ---------------------------------------------------------------------------
# Screenshot Capture (lazy imports: mss, PIL)
# ---------------------------------------------------------------------------


CAPTURE_MAX_AGE_S = 120.0
_captures: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()


def _remember_capture(bounds: dict[str, int], hwnd: int | None = None) -> str:
    """Keep the mapping from an image back to the desktop, so clicks can use image coordinates."""
    cid = uuid.uuid4().hex[:6]
    entry: dict[str, Any] = {"bounds": dict(bounds), "at": time.monotonic(), "hwnd": hwnd, "virtual": get_virtual_bounds()}
    if hwnd:
        entry.update(frame=wa.frame_bounds(hwnd), pid=wa.window_pid(hwnd))
    with _state_lock:
        _captures[cid] = entry
        while len(_captures) > 12:
            _captures.popitem(last=False)
    return cid


def capture_window_of(capture_id: str) -> int | None:
    with _state_lock:
        return (_captures.get(str(capture_id)) or {}).get("hwnd")


def capture_point(capture_id: str, x: float, y: float) -> tuple[int, int, int | None]:
    """Map 0..1000 image coordinates to (px, py, hwnd). Refuses a mapping that is no longer true."""
    with _state_lock:
        entry = _captures.get(str(capture_id))
    if entry is None:
        raise ToolError("capture_stale", f"Unknown capture_id {capture_id!r}.")
    if time.monotonic() - entry["at"] > CAPTURE_MAX_AGE_S:
        raise ToolError("capture_stale", "That screenshot is more than two minutes old.")
    if entry["virtual"] != get_virtual_bounds():
        raise ToolError("capture_stale", "The monitor layout changed since that screenshot.")
    hwnd = entry["hwnd"]
    if hwnd:
        if not wa.is_window(hwnd) or wa.window_pid(hwnd) != entry["pid"]:
            raise ToolError("window_unavailable", "The captured window no longer exists.")
        if wa.frame_bounds(hwnd) != entry["frame"]:
            raise ToolError("capture_stale", "The window moved or was resized since that screenshot.")
    return (*norm_to_px(x, y, entry["bounds"]), hwnd)


def _crop(img: Any, bounds: dict[str, int], want: dict[str, int]) -> tuple[Any, dict[str, int]]:
    """Cut the part of img (which covers bounds) that lies inside want."""
    left, top = max(bounds["left"], want["left"]), max(bounds["top"], want["top"])
    right = min(bounds["left"] + bounds["width"], want["left"] + want["width"])
    bottom = min(bounds["top"] + bounds["height"], want["top"] + want["height"])
    if right - left < 2 or bottom - top < 2:
        raise ToolError("invalid_argument", "The requested area lies outside the captured window.")
    box = (left - bounds["left"], top - bounds["top"], right - bounds["left"], bottom - bounds["top"])
    return img.crop(box), {"left": left, "top": top, "width": right - left, "height": bottom - top}


def _region_px(region: dict[str, float], bounds: dict[str, int]) -> dict[str, int]:
    x1, y1 = norm_to_px(region["x"], region["y"], bounds)
    x2, y2 = norm_to_px(region["x"] + region["width"], region["y"] + region["height"], bounds)
    return {"left": x1, "top": y1, "width": max(1, x2 - x1), "height": max(1, y2 - y1)}


# The model reads an image in 32 px squares, never fewer than 1024 of them (--image-min-tokens). A picture of this
# size uses exactly those. A larger one takes longer in proportion, a smaller one is enlarged again and saves nothing.
DEFAULT_MAX_PIXELS = 1024 * 32 * 32


def _encode(
    img: Any, bounds: dict[str, int], max_width: int, quality: int, cursor: tuple[int, int] | None, max_pixels: int | None = None
) -> tuple[Any, bytes]:
    from PIL import Image, ImageDraw

    if cursor:
        img = img.copy()  # the caller may still compare it with a later one
        rel_x, rel_y = cursor[0] - bounds["left"], cursor[1] - bounds["top"]
        if 0 <= rel_x < bounds["width"] and 0 <= rel_y < bounds["height"]:
            draw = ImageDraw.Draw(img)
            r = max(8, min(20, bounds["width"] // 120))
            draw.ellipse((rel_x - r, rel_y - r, rel_x + r, rel_y + r), outline=(255, 40, 40), width=3)
            draw.line((rel_x - r - 6, rel_y, rel_x + r + 6, rel_y), fill=(255, 40, 40), width=2)
            draw.line((rel_x, rel_y - r - 6, rel_x, rel_y + r + 6), fill=(255, 40, 40), width=2)
    safe_max_w = int(clamp(max_width, 320, 2560))
    scale = min(1.0, safe_max_w / img.width)
    if max_pixels:
        scale = min(scale, (clamp(max_pixels, 256_000, 4_200_000) / (img.width * img.height)) ** 0.5)
    if scale < 1.0:
        size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(clamp(quality, 30, 95)))
    return img, buf.getvalue()


def capture_screenshot(
    monitor: int = 1,
    window_title: str | None = None,
    region: dict[str, float] | None = None,
    max_width: int = 1280,
    quality: int = 75,
    show_cursor: bool = True,
    hwnd: int | None = None,
    area: str = "window",
    method: str = "auto",
    crop_px: dict[str, int] | None = None,
    max_pixels: int | None = None,
    clock: Any = None,
    shown: Callable[[int, Any, str], None] | None = None,
) -> tuple[dict[str, Any], str]:
    """shown: told about a picture of a whole window, as (hwnd, image, capture_id)."""
    enable_dpi_awareness()
    if hwnd is not None or window_title:
        return _capture_window(
            target_window(title=window_title, hwnd=hwnd), region, max_width, quality, show_cursor, area, method, crop_px,
            max_pixels, clock, shown,
        )  # fmt: skip
    import mss
    from PIL import Image

    mon = get_monitor_bounds(monitor)
    mon_px = {k: int(mon[k]) for k in ("left", "top", "width", "height")}
    bounds = _region_px(region, mon) if region else dict(mon_px)
    with mss.mss() as sct:
        shot = sct.grab(bounds)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    if clock:
        clock.lap("capture")
    cur_px = get_cursor_pos()
    img, jpeg = _encode(img, bounds, max_width, quality, cur_px if show_cursor else None, max_pixels)
    if clock:
        clock.lap("encode")

    fg_hwnd = wa.foreground()
    active = _describe_window(fg_hwnd, mon) if fg_hwnd else None
    captured_at_ms = int(time.time() * 1000)
    _record_last_inspection(active, captured_at_ms, named=False)
    metadata = {
        "capture_id": _remember_capture(bounds),
        "coord_space": "With capture_id: 0..1000 across this image. Without: 0..1000 across monitor_bounds_px.",
        "captured_at_ms": captured_at_ms,
        "monitor": mon["index"],
        "monitor_bounds_px": mon_px,
        "capture_bounds_px": bounds,
        "image_size": [img.width, img.height],
        "jpeg_bytes": len(jpeg),
        "cursor_px": [cur_px[0], cur_px[1]],
        "cursor_norm": px_to_norm(cur_px[0], cur_px[1], mon),
        "active_window": active["title"] if active else None,
        "active_window_info": {k: active[k] for k in ("hwnd", "process", "title", "pid")} if active else None,
    }
    return metadata, base64.b64encode(jpeg).decode("ascii")


def _capture_window(
    target: dict[str, Any],
    region: dict[str, float] | None,
    max_width: int,
    quality: int,
    show_cursor: bool,
    area: str,
    method: str,
    crop_px: dict[str, int] | None,
    max_pixels: int | None = None,
    clock: Any = None,
    shown: Callable[[int, Any, str], None] | None = None,
) -> tuple[dict[str, Any], str]:
    import capture

    hwnd = int(target["hwnd"])
    img, info = capture.capture_window(hwnd, method=method)
    if clock:
        clock.lap("capture")
    whole, bounds = img, dict(info["source_bounds_px"])
    if area == "client":
        img, bounds = _crop(img, bounds, wa.client_bounds(hwnd))
    if region:
        img, bounds = _crop(img, bounds, _region_px(region, bounds))
    if crop_px:
        img, bounds = _crop(img, bounds, crop_px)
    # The cursor belongs in the picture only when it is really over this window.
    cur_px = get_cursor_pos()
    over = wa.ancestor(wa.window_from_point(*cur_px), wa.GA_ROOT) == hwnd
    img, jpeg = _encode(img, bounds, max_width, quality, cur_px if show_cursor and over else None, max_pixels)
    if clock:
        clock.lap("encode")
    captured_at_ms = int(time.time() * 1000)
    _record_last_inspection(target, captured_at_ms)
    metadata = {
        "capture_id": _remember_capture(bounds, hwnd),
        "coord_space": "0..1000 across this image, together with capture_id",
        "hwnd": hwnd,
        "window": target["title"],
        "process": target["process"],
        "requested_method": info["requested_method"],
        "method": info["method"],
        "captured_at_ms": captured_at_ms,
        "capture_bounds_px": bounds,
        "image_size": [img.width, img.height],
        "area": area,
        "occluded": info["occluded"],
        "is_foreground": wa.foreground() == hwnd,
        "activated": info["activated"],
    }
    if info.get("fallback_reason"):
        metadata["fallback_reason"] = info["fallback_reason"]
    if info["method"] == "printwindow":
        metadata["limitations"] = "Drawn by the app itself; video or hardware-rendered parts may be missing."
    if shown and bounds == info["source_bounds_px"]:
        shown(hwnd, whole, metadata["capture_id"])
    return metadata, base64.b64encode(jpeg).decode("ascii")


def window_picture(
    target: dict[str, Any], img: Any, info: dict[str, Any], *, max_pixels: int | None, quality: int | None, encode: bool, clock: Any
) -> tuple[dict[str, Any], str | None]:
    """Describe a picture just taken of a whole window, for the result of an action. encode=False: without the picture."""
    hwnd, bounds = int(target["hwnd"]), dict(info["source_bounds_px"])
    _record_last_inspection(target)
    meta: dict[str, Any] = {
        "capture_id": _remember_capture(bounds, hwnd),
        "coord_space": "0..1000 across this window's image, together with capture_id",
        "hwnd": hwnd,
        "window": _truncate(target["title"], 80),
    }
    if wa.foreground() != hwnd:
        meta["is_foreground"] = False
    if info["method"] != "wgc":
        meta["method"] = info["method"]
    if not encode:
        return meta, None
    small, jpeg = _encode(img, bounds, 2560, quality or 75, None, max_pixels or DEFAULT_MAX_PIXELS)
    meta["image_size"] = [small.width, small.height]
    clock.lap("encode")
    return meta, base64.b64encode(jpeg).decode("ascii")


# ---------------------------------------------------------------------------
# UI Automation tree
# ---------------------------------------------------------------------------


def _truncate(text: str | None, max_len: int = 120) -> str:
    if not text:
        return ""
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1] + "…"


def get_ui_tree(
    window_title: str | None = None,
    hwnd: int | None = None,
    max_depth: int = 4,
    max_elements: int = 120,
    interactive_only: bool = True,
    monitor: int = 1,
    timeout_s: float = 5.0,
    container: str | None = None,
    detail: bool = False,
    changes_only: bool = False,
) -> dict[str, Any]:
    import uia

    enable_dpi_awareness()
    if container:
        hwnd = uia.service.window_of(container)
    named = bool(window_title) or hwnd is not None
    if named:
        target = target_window(title=window_title, hwnd=hwnd)
    else:
        target = get_foreground_window_info() or {}
        if not target:
            raise ToolError("window_unavailable", "No window is active. Give hwnd or window_title.")
    ref_bounds = get_monitor_bounds(monitor)
    out = uia.service.tree(
        int(target["hwnd"]),
        ref_bounds=ref_bounds,
        max_depth=int(clamp(max_depth, 1, 8)),
        max_elements=int(clamp(max_elements, 10, 300)),
        interactive_only=interactive_only,
        container=container,
        detail=detail,
        changes_only=changes_only,
        budget_s=timeout_s,
    )
    captured_at_ms = int(time.time() * 1000)
    # Physical input that follows must go to the window that was inspected.
    _record_last_inspection(target, captured_at_ms, named=named)
    elements = out.pop("elements")
    out.update(
        is_foreground=wa.foreground() == int(target["hwnd"]),
        captured_at_ms=captured_at_ms,
        coord_space="center_norm is 0..1000 across monitor " + str(ref_bounds["index"]),
        elements=elements,
    )
    return out
