"""Unit tests for pure coordinate, failsafe, struct-size, and key-combo helpers."""

import ctypes
import os
import sys
import tempfile
import unittest
from unittest import mock

import win32_backend as wb


class Win32BackendTests(unittest.TestCase):
    def test_input_struct_size_on_x64(self) -> None:
        if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(wb.INPUT), 40)

    def test_norm_px_roundtrip_primary(self) -> None:
        bounds = {"left": 0, "top": 0, "width": 1920, "height": 1080}
        px, py = wb.norm_to_px(500, 500, bounds)
        self.assertIn(px, (959, 960))
        self.assertIn(py, (539, 540))
        nx, ny = wb.px_to_norm(px, py, bounds)
        self.assertIn(nx, (499, 500, 501))
        self.assertIn(ny, (499, 500, 501))

    def test_norm_px_negative_offset_multimonitor(self) -> None:
        bounds = {"left": -1920, "top": -120, "width": 1920, "height": 1080}
        self.assertEqual(wb.norm_to_px(0, 0, bounds), (-1920, -120))
        self.assertEqual(wb.norm_to_px(1000, 1000, bounds), (-1, 959))
        self.assertEqual(wb.norm_to_px(-50, 1200, bounds), (-1920, 959))
        nx, ny = wb.px_to_norm(-960, 420, bounds)
        self.assertEqual((nx, ny), (500, 500))

    def test_sendinput_abs_boundaries(self) -> None:
        virt = {"left": -1920, "top": 0, "width": 3840, "height": 1080}
        self.assertEqual(wb.px_to_sendinput_abs(-1920, 0, virt), (0, 0))
        self.assertEqual(wb.px_to_sendinput_abs(1919, 1079, virt), (65535, 65535))
        self.assertEqual(wb.px_to_sendinput_abs(-9999, 9999, virt), (0, 65535))

    def test_failsafe_corner(self) -> None:
        with self.assertRaises(wb.FailsafeTriggeredError):
            wb.check_failsafe((0, 0))
        with self.assertRaises(wb.FailsafeTriggeredError):
            wb.check_failsafe((2, 1))
        self.assertEqual(wb.check_failsafe((500, 500)), (500, 500))
        self.assertEqual(wb.check_failsafe((-10, -10)), (-10, -10))

    def test_parse_key_combo(self) -> None:
        self.assertEqual(wb.parse_key_combo("ctrl+shift+esc"), [0x11, 0x10, 0x1B])
        self.assertEqual(wb.parse_key_combo("alt+tab"), [0x12, 0x09])
        self.assertEqual(wb.parse_key_combo("enter"), [0x0D])
        self.assertEqual(wb.parse_key_combo("win+r"), [0x5B, ord("R")])
        self.assertEqual(wb.parse_key_combo("f5"), [0x74])
        with self.assertRaises(ValueError):
            wb.parse_key_combo("ctrl+nonexistentkey")
        with self.assertRaises(ValueError):
            wb.parse_key_combo("")

    def test_verify_input_target_guards(self) -> None:
        fg = {"hwnd": 12345, "process": "notepad.exe", "title": "notes.txt - Notepad", "pid": 999}
        insp = {"hwnd": 12345, "process": "notepad.exe", "title": "notes.txt - Notepad", "captured_at_ms": 1000}

        matched = wb.verify_input_target(
            expected_hwnd=12345,
            expected_process="NOTEPAD",
            expected_title_contains="notes.txt",
            screenshot_captured_at=1000,
            max_screenshot_age_ms=15000,
            require_match_last_inspection=True,
            foreground_info=fg,
            now_ms=5000,
            last_inspection=insp,
        )
        self.assertEqual(matched["hwnd"], 12345)

        with self.assertRaises(wb.FocusGuardError):
            wb.verify_input_target(expected_hwnd=99999, foreground_info=fg, now_ms=5000, last_inspection=insp)

        with self.assertRaises(wb.FocusGuardError):
            wb.verify_input_target(expected_process="chrome.exe", foreground_info=fg, now_ms=5000, last_inspection=insp)

        with self.assertRaises(wb.FocusGuardError):
            wb.verify_input_target(expected_title_contains="calculator", foreground_info=fg, now_ms=5000, last_inspection=insp)

        with self.assertRaises(wb.FocusGuardError):
            wb.verify_input_target(
                screenshot_captured_at=1000,
                max_screenshot_age_ms=2000,
                foreground_info=fg,
                now_ms=5000,
                last_inspection=insp,
            )

        switched = {"hwnd": 77777, "process": "explorer.exe", "title": "Desktop", "pid": 111}
        # Default strict mode requires a fresh matching inspection even without flags
        with self.assertRaises(wb.FocusGuardError):
            wb.verify_input_target(foreground_info=switched, now_ms=5000, last_inspection=insp)

        with self.assertRaises(wb.FocusGuardError):
            wb.verify_input_target(foreground_info=fg, now_ms=5000, last_inspection={})

        with self.assertRaises(wb.FocusGuardError):
            wb.verify_input_target(foreground_info=fg, now_ms=50000, last_inspection=insp)

        # Fresh matching inspection passes in default strict mode
        ok = wb.verify_input_target(foreground_info=fg, now_ms=5000, last_inspection=insp)
        self.assertEqual(ok["hwnd"], 12345)

        # Explicit opt-out via allow_unverified_focus or env var works
        bypass = wb.verify_input_target(
            allow_unverified_focus=True,
            foreground_info=switched,
            now_ms=50000,
            last_inspection={},
        )
        self.assertEqual(bypass["hwnd"], 77777)
        with mock.patch.dict(os.environ, {"COMPUTER_STRICT_FOCUS_GUARD": "0"}):
            env_bypass = wb.verify_input_target(foreground_info=switched, now_ms=50000, last_inspection={})
            self.assertEqual(env_bypass["hwnd"], 77777)

    def test_emergency_stop_latch_releases_held_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            latch = os.path.join(tmp, "emergency.stop")
            sent_batches: list[list[wb.INPUT]] = []

            def fake_send(inputs: list[wb.INPUT]) -> int:
                sent_batches.append(list(inputs))
                return len(inputs)

            wb.clear_emergency_stop(latch)
            self.assertFalse(wb.is_emergency_stop_active(latch))

            with mock.patch.object(wb, "_send_inputs", side_effect=fake_send):
                with wb._state_lock:
                    wb._held_mouse_buttons.add("left")
                    wb._held_vks.add(0x11)
                state = wb.trigger_emergency_stop("unit-test", stop_file=latch)
                self.assertTrue(state["active"])
                self.assertTrue(os.path.exists(latch))
                self.assertIn("left", state["released_buttons"])
                self.assertIn(0x11, state["released_vks"])
                self.assertGreaterEqual(len(sent_batches), 1)
                self.assertTrue(all(isinstance(ev, wb.INPUT) for ev in sent_batches[0]))

                with self.assertRaises(wb.EmergencyStopError):
                    wb.check_emergency_stop(latch)

            wb.clear_emergency_stop(latch)
            self.assertFalse(wb.is_emergency_stop_active(latch))
            self.assertFalse(os.path.exists(latch))


if __name__ == "__main__":
    unittest.main()
