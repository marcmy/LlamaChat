"""Tells the Agent Service when the user presses the dictation key, whichever program is in front.

  python hotkey_listener.py f8

Writes one JSON object per line: ready, press, then release or (after HOLD_S) hold, or failed. It asks Windows for this
one key only (RegisterHotKey) and never sees any other. It ends when its input closes, so it cannot outlive the service.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time
from ctypes import wintypes
from typing import Any, Callable

HOLD_S = 0.8
LONGEST_PRESS_S = 30.0
REGISTER_FOR_S = 2.0  # an earlier listener may still be letting go of the key
HOTKEY_ID = 0x4C44
WM_HOTKEY, WM_QUIT, MOD_NOREPEAT = 0x0312, 0x0012, 0x4000

# Keys that write nothing and need no Ctrl, Alt or Shift: a modifier the user holds would change what the AI types
# meanwhile. F12 is missing because Windows keeps it for debuggers.
KEYS = {f"f{i}": 0x6F + i for i in range(1, 25) if i != 12} | {"insert": 0x2D, "pause": 0x13, "scrolllock": 0x91}


def mark_name(vk: int) -> str:
    """The mutex that exists as long as this key belongs to the user's dictation."""
    return f"Local\\LlamaChatDictationKey-{vk:02X}"


def is_dictation_key(vk: int) -> bool:
    if sys.platform != "win32" or vk not in KEYS.values():
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenMutexW.restype = wintypes.HANDLE
    kernel32.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.OpenMutexW(0x00100000, False, mark_name(vk))
    if handle:
        kernel32.CloseHandle(handle)
    return bool(handle)


def follow_press(is_down: Callable[[], bool], emit: Callable[..., None], clock=time.monotonic, sleep=time.sleep) -> None:
    """One press of the key, from the moment it went down until it is up again."""
    emit("press")
    start, held = clock(), False
    while is_down() and clock() - start < LONGEST_PRESS_S:
        if not held and clock() - start >= HOLD_S:
            held = True
            emit("hold")
        sleep(0.015)
    if not held:
        emit("release")


def emit(event: str, **more: Any) -> None:
    sys.stdout.write(json.dumps({"event": event, **more}) + "\n")
    sys.stdout.flush()


def main() -> int:
    key = (sys.argv[1] if len(sys.argv) > 1 else "").lower()
    vk = KEYS.get(key)
    if vk is None:
        emit("failed", reason="unknown_key")
        return 2
    user32, kernel32 = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    msg = wintypes.MSG()
    user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # gives this thread its message queue
    thread = kernel32.GetCurrentThreadId()

    def end_with_service() -> None:
        try:
            while os.read(0, 256):
                pass
        except OSError:
            pass
        user32.PostThreadMessageW(thread, WM_QUIT, 0, 0)
        time.sleep(1.0)  # a key that is still held keeps the main thread busy
        os._exit(0)

    threading.Thread(target=end_with_service, daemon=True).start()
    until = time.monotonic() + REGISTER_FOR_S
    while not user32.RegisterHotKey(None, HOTKEY_ID, MOD_NOREPEAT, vk):
        if time.monotonic() > until:
            emit("failed", reason="taken")
            return 1
        time.sleep(0.05)
    mark = kernel32.CreateMutexW(None, False, mark_name(vk))
    emit("ready", key=key, marked=bool(mark))
    try:
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                follow_press(lambda: bool(user32.GetAsyncKeyState(vk) & 0x8000), emit)
    finally:
        user32.UnregisterHotKey(None, HOTKEY_ID)
    return 0


if __name__ == "__main__":
    sys.exit(main())
