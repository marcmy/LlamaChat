"""The dictation key. No key is pressed: a press is a message posted to the listener's own thread, and the key is F24."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
import unittest
from unittest import mock

import hotkey_listener as hl
import win32_backend as wb

# sys._base_executable: the Python of a venv is a launcher, and the press must reach the listener itself
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hotkey_listener.py")


def main_thread(pid: int) -> int:
    out = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).Threads | Sort-Object StartTime | ForEach-Object Id"], capture_output=True, text=True).stdout.split()
    return int(out[0])


class Press(unittest.TestCase):
    def follow(self, down_for: float) -> list[str]:
        now, events = [0.0], []
        hl.follow_press(lambda: now[0] < down_for, events.append, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
        return events

    def test_a_tap(self):
        self.assertEqual(self.follow(0.1), ["press", "release"])

    def test_a_long_press_is_told_once_and_has_no_release(self):
        self.assertEqual(self.follow(2.0), ["press", "hold"])

    def test_a_key_that_never_comes_up_does_not_hang(self):
        self.assertEqual(self.follow(1e9), ["press", "hold"])


class Listener(unittest.TestCase):
    def start(self, key: str = "f24") -> subprocess.Popen:
        p = subprocess.Popen([sys._base_executable, SCRIPT, key], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (p.stdin.close(), p.wait(5), p.stdout.close()))
        return p

    def says(self, p: subprocess.Popen) -> dict:
        return json.loads(p.stdout.readline())

    def test_the_key_from_start_to_end(self):
        self.assertFalse(hl.is_dictation_key(hl.KEYS["f24"]))
        p = self.start()
        self.assertEqual(self.says(p), {"event": "ready", "key": "f24", "marked": True})
        self.assertTrue(hl.is_dictation_key(hl.KEYS["f24"]))
        self.assertFalse(hl.is_dictation_key(hl.KEYS["f23"]))
        ctypes.windll.user32.PostThreadMessageW(main_thread(p.pid), hl.WM_HOTKEY, hl.HOTKEY_ID, 0)
        self.assertEqual([self.says(p)["event"], self.says(p)["event"]], ["press", "release"])

        with mock.patch.object(wb, "check_emergency_stop"), mock.patch.object(wb, "check_failsafe"), mock.patch.object(wb, "verify_keyboard_target"), mock.patch.object(wb, "_send_inputs") as sent:
            with self.assertRaisesRegex(ValueError, "dictates"):
                wb.press_keys("f24")
            sent.assert_not_called()
            wb.press_keys("shift+f24")  # another shortcut, which Windows does not take for the user's
            wb.press_keys("f23")
            self.assertTrue(sent.called)

        second = self.start()
        self.assertEqual(self.says(second), {"event": "failed", "reason": "taken"})
        p.stdin.close()
        self.assertEqual(p.wait(5), 0)
        self.assertFalse(hl.is_dictation_key(hl.KEYS["f24"]))

    def test_a_key_that_writes_is_refused(self):
        for key in ("a", "f12", "enter", "ctrl+f8", ""):
            self.assertEqual(self.says(self.start(key)), {"event": "failed", "reason": "unknown_key"})


if __name__ == "__main__":
    unittest.main()
