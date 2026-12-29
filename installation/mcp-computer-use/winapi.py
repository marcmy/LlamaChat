"""Typed Win32 helpers for window and process identity.

Uses private WinDLL instances so argtypes never collide with other libraries that
configure the shared ctypes.windll objects.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from typing import Any

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")

GA_ROOT = 2
GA_ROOTOWNER = 3
GW_HWNDPREV = 3
GW_OWNER = 4
GWL_STYLE = -16
GWL_EXSTYLE = -20
WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TRANSPARENT = 0x00000020
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def _sig(fn: Any, res: Any, *args: Any) -> None:
    fn.restype = res
    fn.argtypes = list(args)


_sig(user32.IsWindow, wintypes.BOOL, wintypes.HWND)
_sig(user32.IsWindowVisible, wintypes.BOOL, wintypes.HWND)
_sig(user32.IsWindowEnabled, wintypes.BOOL, wintypes.HWND)
_sig(user32.IsIconic, wintypes.BOOL, wintypes.HWND)
_sig(user32.IsHungAppWindow, wintypes.BOOL, wintypes.HWND)
_sig(user32.GetForegroundWindow, wintypes.HWND)
_sig(user32.GetAncestor, wintypes.HWND, wintypes.HWND, wintypes.UINT)
_sig(user32.GetWindow, wintypes.HWND, wintypes.HWND, wintypes.UINT)
_sig(user32.WindowFromPoint, wintypes.HWND, wintypes.POINT)
_sig(user32.GetClassNameW, ctypes.c_int, wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
_sig(user32.GetWindowTextLengthW, ctypes.c_int, wintypes.HWND)
_sig(user32.GetWindowTextW, ctypes.c_int, wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
_sig(user32.GetWindowThreadProcessId, wintypes.DWORD, wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
_sig(user32.GetWindowRect, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT))
_sig(user32.GetClientRect, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT))
_sig(user32.ClientToScreen, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.POINT))
_sig(user32.GetWindowLongW, wintypes.LONG, wintypes.HWND, ctypes.c_int)
_sig(user32.GetWindowDisplayAffinity, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
_sig(user32.EnumWindows, wintypes.BOOL, WNDENUMPROC, wintypes.LPARAM)
_sig(user32.PostMessageW, wintypes.BOOL, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_sig(kernel32.OpenProcess, wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_sig(kernel32.CloseHandle, wintypes.BOOL, wintypes.HANDLE)
_sig(
    kernel32.QueryFullProcessImageNameW,
    wintypes.BOOL,
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
)
_sig(kernel32.GetProcessTimes, wintypes.BOOL, wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4))
_sig(
    dwmapi.DwmGetWindowAttribute,
    ctypes.c_long,
    wintypes.HWND,
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.DWORD,
)


def is_window(hwnd: int) -> bool:
    return bool(hwnd) and bool(user32.IsWindow(hwnd))


def is_hung(hwnd: int) -> bool:
    return bool(user32.IsHungAppWindow(hwnd))


def is_visible(hwnd: int) -> bool:
    return bool(user32.IsWindowVisible(hwnd))


def is_enabled(hwnd: int) -> bool:
    return bool(user32.IsWindowEnabled(hwnd))


def post_button_click(hwnd: int) -> bool:
    """Ask a standard button control to act as if clicked (BM_CLICK), without waiting."""
    return bool(user32.PostMessageW(hwnd, 0x00F5, 0, 0))


def is_minimized(hwnd: int) -> bool:
    return bool(user32.IsIconic(hwnd))


def foreground() -> int:
    return int(user32.GetForegroundWindow() or 0)


def ancestor(hwnd: int, flag: int = GA_ROOT) -> int:
    return int(user32.GetAncestor(hwnd, flag) or 0)


def owner(hwnd: int) -> int:
    return int(user32.GetWindow(hwnd, GW_OWNER) or 0)


def window_above(hwnd: int) -> int:
    return int(user32.GetWindow(hwnd, GW_HWNDPREV) or 0)


def window_from_point(px: int, py: int) -> int:
    return int(user32.WindowFromPoint(wintypes.POINT(int(px), int(py))) or 0)


def class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    return buf.value if user32.GetClassNameW(hwnd, buf, 256) else ""


def title(hwnd: int) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def window_pid(hwnd: int) -> int:
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def style(hwnd: int) -> int:
    return user32.GetWindowLongW(hwnd, GWL_STYLE) & 0xFFFFFFFF


def ex_style(hwnd: int) -> int:
    return user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & 0xFFFFFFFF


def is_cloaked(hwnd: int) -> bool:
    val = wintypes.DWORD(0)
    hr = dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(val), ctypes.sizeof(val))
    return hr == 0 and val.value != 0


def display_affinity(hwnd: int) -> int:
    val = wintypes.DWORD(0)
    return int(val.value) if user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(val)) else 0


def _bounds(r: wintypes.RECT) -> dict[str, int]:
    return {
        "left": int(r.left),
        "top": int(r.top),
        "width": max(0, int(r.right - r.left)),
        "height": max(0, int(r.bottom - r.top)),
    }


def window_rect(hwnd: int) -> dict[str, int]:
    r = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return _bounds(r)


def frame_bounds(hwnd: int) -> dict[str, int]:
    """Visible window frame in physical pixels, without the invisible resize border."""
    r = wintypes.RECT()
    hr = dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r))
    b = _bounds(r)
    return b if hr == 0 and b["width"] > 0 and b["height"] > 0 else window_rect(hwnd)


def client_bounds(hwnd: int) -> dict[str, int]:
    r = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return {"left": int(pt.x), "top": int(pt.y), "width": int(r.right), "height": int(r.bottom)}


def process_info(pid: int) -> tuple[str, int]:
    """Return (image path, creation time). The pair detects a recycled PID."""
    if pid <= 0:
        return ("", 0)
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ("", 0)
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        path = buf.value if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)) else ""
        times = [wintypes.FILETIME() for _ in range(4)]
        started = 0
        if kernel32.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
            started = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        return (path, started)
    finally:
        kernel32.CloseHandle(handle)


def top_level_windows() -> list[int]:
    found: list[int] = []

    def _cb(hwnd: int, _l: int) -> bool:
        found.append(int(hwnd))
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    return found


def identity(hwnd: int) -> dict[str, Any]:
    pid = window_pid(hwnd)
    path, started = process_info(pid)
    return {
        "hwnd": int(hwnd),
        "pid": pid,
        "started": started,
        "process": os.path.basename(path),
        "path": path,
        "title": title(hwnd),
        "class": class_name(hwnd),
    }


def same_window_family(a: int, b: int) -> bool:
    """True when two top-level windows share an owner chain (dialog, menu, dropdown)."""
    if not a or not b:
        return False
    if a == b:
        return True
    return ancestor(a, GA_ROOTOWNER) == ancestor(b, GA_ROOTOWNER) != 0


POPUP_CLASSES = {"#32768", "comboLBox".lower(), "xaml_windowedpopupclass", "popuphost", "net ui tool window"}


def related_windows(hwnd: int) -> list[int]:
    """Visible popups and dialogs that belong to hwnd, topmost first."""
    pid = window_pid(hwnd)
    out: list[int] = []
    for w in top_level_windows():
        if w == hwnd or not is_visible(w) or is_cloaked(w):
            continue
        cls = class_name(w).lower()
        if "tooltip" in cls:
            continue
        chain, hops = owner(w), 0
        while chain and chain != hwnd and hops < 8:
            chain, hops = owner(chain), hops + 1
        if chain == hwnd or (cls in POPUP_CLASSES and window_pid(w) == pid):
            out.append(w)
    return out
