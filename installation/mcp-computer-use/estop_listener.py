"""Emergency stop from anywhere: Ctrl+Alt+Shift+Esc, watched for the Agent Service.

  python estop_listener.py

A press stops desktop input at once: it releases held keys and buttons and writes the stop file every desktop tool
checks. The service then cancels the runs. One JSON object per line: ready, press, or failed. It asks Windows for this
one combination only and never sees another key. It ends when its input closes, so it cannot outlive the service.
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes

import win32_backend as wb
from hotkey_listener import MOD_NOREPEAT, REGISTER_FOR_S, WM_HOTKEY, WM_QUIT, emit

HOTKEY_ID = 0x4C45
VK_ESCAPE = 0x1B
MODIFIERS = 0x0001 | 0x0002 | 0x0004  # Alt, Ctrl, Shift
REASON = "You pressed Ctrl+Alt+Shift+Esc."


def main() -> int:
    user32, kernel32 = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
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
        time.sleep(1.0)
        os._exit(0)

    threading.Thread(target=end_with_service, daemon=True).start()
    until = time.monotonic() + REGISTER_FOR_S
    while not user32.RegisterHotKey(None, HOTKEY_ID, MODIFIERS | MOD_NOREPEAT, VK_ESCAPE):
        if time.monotonic() > until:
            emit("failed", reason="taken")
            return 1
        time.sleep(0.05)
    emit("ready")
    try:
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                wb.trigger_emergency_stop(REASON)
                emit("press")
    finally:
        user32.UnregisterHotKey(None, HOTKEY_ID)
    return 0


if __name__ == "__main__":
    sys.exit(main())
