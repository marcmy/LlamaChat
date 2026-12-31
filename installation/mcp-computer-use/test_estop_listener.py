"""The emergency stop key. No key is pressed: a press is a message posted to the listener's own thread."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import unittest

import estop_listener as el
import win32_backend as wb
from test_hotkey import main_thread

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "estop_listener.py")


class Listener(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.latch = os.path.join(folder.name, "emergency.stop")

    def start(self) -> subprocess.Popen:
        env = {**os.environ, "AGENT_EMERGENCY_STOP_FILE": self.latch}
        p = subprocess.Popen([sys._base_executable, SCRIPT], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (p.stdin.close(), p.wait(5), p.stdout.close()))
        return p

    def says(self, p: subprocess.Popen) -> dict:
        return json.loads(p.stdout.readline())

    def test_a_press_stops_desktop_input_and_can_be_cleared(self):
        p = self.start()
        self.assertEqual(self.says(p), {"event": "ready"})
        self.assertFalse(wb.is_emergency_stop_active(self.latch))
        for _ in range(2):  # the key works again after a stop was cleared
            ctypes.windll.user32.PostThreadMessageW(main_thread(p.pid), el.WM_HOTKEY, el.HOTKEY_ID, 0)
            self.assertEqual(self.says(p), {"event": "press"})
            with self.assertRaises(wb.EmergencyStopError):
                wb.check_emergency_stop(self.latch)
            os.remove(self.latch)
            wb.check_emergency_stop(self.latch)

    def test_a_second_listener_says_the_key_is_taken(self):
        first = self.start()
        self.assertEqual(self.says(first)["event"], "ready")
        self.assertEqual(self.says(self.start()), {"event": "failed", "reason": "taken"})

    def test_it_ends_with_the_service_and_gives_the_key_back(self):
        first = self.start()
        self.assertEqual(self.says(first)["event"], "ready")
        first.stdin.close()
        self.assertEqual(first.wait(5), 0)
        self.assertEqual(self.says(self.start())["event"], "ready")


if __name__ == "__main__":
    unittest.main()
