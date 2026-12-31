"""Approvals for one app or the whole desktop: naming the app of a call, and refusing any other. The desktop is mocked."""

from __future__ import annotations

import unittest
from unittest import mock

import apps
import scope
import server
import uia
import win32_backend as wb
from test_agent91 import call

CALC, PAD, TERM, CHAT, RUN, BAR = 77, 88, 99, 5, 66, 44
WINDOWS = {
    CALC: ("ApplicationFrameHost.exe", "Calculator", "ApplicationFrameWindow", "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"),
    PAD: ("notepad++.exe", "a.txt - Notepad++", "Notepad++", ""),
    TERM: ("WindowsTerminal.exe", "PowerShell", "CASCADIA", "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"),
    CHAT: ("chrome.exe", "47 x 36 - Llama Chat - Google Chrome", "Chrome_WidgetWin_1", ""),
    RUN: ("explorer.exe", "Run", "#32770", ""),
    BAR: ("explorer.exe", "", "Shell_TrayWnd", ""),
}
CALC_KEY = "pkg:microsoft.windowscalculator_8wekyb3d8bbwe!app"
PAD_KEY = r"exe:c:\apps\notepad++.exe"


class ScopeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.front, self.under = CALC, CALC

        def info(hwnd):
            exe, title, cls, _ = WINDOWS.get(hwnd, ("", "", "", ""))
            if not exe:
                return {"hwnd": hwnd, "pid": 0, "started": 0, "process": "", "path": "", "title": "", "class": ""}
            return {"hwnd": hwnd, "pid": hwnd, "started": 1, "process": exe, "path": rf"C:\Apps\{exe}", "title": title, "class": cls}

        wa = mock.Mock(GA_ROOT=2, identity=info, ancestor=lambda h, _f: h, foreground=lambda: self.front, window_pid=lambda h: h)
        wa.window_from_point = lambda *_: self.under
        wa.class_name = lambda h: WINDOWS[h][2]
        wa.same_window_family = lambda a, b: a == b
        entry = {"name": "Calculator", "aumid": WINDOWS[CALC][3], "exe": "", "type": "packaged", "id": "calculator~1", "windows": []}
        self.acted = mock.Mock(return_value={"ok": True})
        for target, name, value in (
            (scope, "wa", wa), (wb, "wa", wa), (server, "wa", wa),
            (wb, "get_foreground_window_info", lambda: {"hwnd": self.front, "title": WINDOWS[self.front][1], "process": WINDOWS[self.front][0]}),
            (wb, "check_emergency_stop", mock.Mock()), (wb, "check_failsafe", mock.Mock()), (wb, "_send_inputs", mock.Mock()), (wb, "_last_inspection", None),
            (wb, "type_text", self.acted), (wb, "press_keys", self.acted), (wb, "mouse_click", self.acted), (wb, "focus_window", mock.Mock()),
            (wb, "get_cursor_pos", lambda: (1, 1)), (wb, "get_monitor_bounds", lambda _m: {"left": 0, "top": 0, "width": 1000, "height": 1000}),
            (wb, "target_window", lambda title=None, hwnd=None: {"hwnd": hwnd}),
            (apps, "_sta", lambda fn, _t: fn()), (apps, "_window_aumid", lambda h: WINDOWS[h][3]), (apps, "_process_aumid", lambda _p: ""),
            (apps, "catalog", lambda: ([entry], [])), (apps, "_file_title", lambda exe: exe.rsplit("\\", 1)[1]), (apps, "_resolve", lambda _r: entry),
            (apps, "launch", self.acted), (uia.service, "act", self.acted), (uia.service, "window_of", lambda _r: PAD),
        ):  # fmt: skip
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.entry = entry

    def describe(self, tool: str, **args):
        failed, out = call(tool, {**args, "_scope": {"describe": True}})
        self.acted.assert_not_called()
        return out if failed else out["apps"]

    def run_in(self, allow: list[str], tool: str, **args):
        self.acted.reset_mock()
        failed, out = call(tool, {**args, "_scope": {"allow": allow}})
        self.assertEqual(failed, not self.acted.called)
        return out.get("error", "done")

    def test_every_kind_of_call_names_its_app(self) -> None:
        calc = [{"key": CALC_KEY, "name": "Calculator", "sensitive": False}]
        self.assertEqual(self.describe("launch_app", app="calculator"), calc)
        self.assertEqual(self.describe("element_action", hwnd=CALC, name="Seven", action="invoke"), calc)
        self.assertEqual(self.describe("focus_window", hwnd=CALC), calc)
        self.assertEqual(self.describe("type_text", text="1", expected_hwnd=CALC), calc)
        self.assertEqual(self.describe("click", x=0.5, y=0.5, expected_hwnd=CALC), calc)
        self.assertEqual(self.describe("element_action", ref="e1", action="invoke"), [{"key": PAD_KEY, "name": "notepad++.exe", "sensitive": False}])

    def test_an_approved_app_runs_and_any_other_is_refused(self) -> None:
        self.assertEqual(self.run_in([CALC_KEY], "element_action", hwnd=CALC, name="Seven", action="invoke"), "done")
        self.assertEqual(self.run_in([CALC_KEY], "launch_app", app="calculator"), "done")
        self.assertEqual(self.run_in([CALC_KEY], "element_action", ref="e1", action="invoke"), "approval_needed")
        self.assertEqual(self.run_in([], "element_action", hwnd=CALC, name="Seven", action="invoke"), "approval_needed")

    def test_input_goes_only_to_the_window_that_was_checked(self) -> None:
        wb._record_last_inspection({"hwnd": CALC, "title": "Calculator"}, named=True)
        self.assertEqual(self.run_in([CALC_KEY], "press_keys", keys="ctrl+c", expected_process="ApplicationFrameHost.exe"), "done")
        self.assertEqual(self.acted.call_args.kwargs["guard"]["expected_hwnd"], CALC)
        self.front = PAD
        wb._record_last_inspection({"hwnd": PAD, "title": "a.txt"}, named=True)
        self.assertEqual(self.run_in([CALC_KEY], "type_text", text="1", expected_process="notepad++.exe"), "approval_needed")
        self.assertEqual(self.run_in([CALC_KEY], "type_text", text="1", expected_hwnd=CALC), "focus_changed")

    def test_what_runs_commands_is_marked(self) -> None:
        self.assertTrue(self.describe("element_action", hwnd=TERM, name="Tab", action="invoke")[0]["sensitive"])
        self.front = RUN
        self.assertEqual(self.describe("type_text", text="calc", expected_hwnd=RUN), [{"key": "shell:dialog", "name": "Windows dialogs", "sensitive": True}])

    def test_leaving_the_app_is_named(self) -> None:
        for keys in ("win+r", "alt+tab", "ctrl+esc", "alt+f4"):
            self.assertIn("shell:keys", [a["key"] for a in self.describe("press_keys", keys=keys, expected_hwnd=CALC)], keys)
        for keys in ("ctrl+s", "esc", "tab"):
            self.assertEqual([CALC_KEY], [a["key"] for a in self.describe("press_keys", keys=keys, expected_hwnd=CALC)], keys)
        self.under = BAR
        self.assertEqual([CALC_KEY, "shell:taskbar"], [a["key"] for a in self.describe("click", x=0.5, y=0.99, expected_hwnd=CALC)])
        self.assertEqual([CALC_KEY, "shell:taskbar"], [a["key"] for a in self.describe("scroll", clicks=1, expected_hwnd=CALC)])

    def test_the_chat_itself_can_never_be_approved(self) -> None:
        self.assertEqual(self.describe("element_action", hwnd=CHAT, name="Approve", action="invoke")["error"], "permission_denied")
        self.front = CHAT
        self.assertEqual(self.describe("type_text", text="yes", expected_hwnd=CHAT)["error"], "focus_changed")

    def test_what_cannot_work_is_not_put_up_for_approval(self) -> None:
        self.assertEqual(self.describe("element_action", hwnd=12345, name="Seven", action="invoke")["error"], "window_unavailable")
        self.entry.update(aumid="Microsoft.WindowsTerminal_8wekyb3d8bbwe!App", name="Terminal")
        self.assertEqual(self.describe("launch_app", app="terminal")["error"], "permission_denied")

    def test_reads_are_not_limited_and_the_model_is_not_told(self) -> None:
        with mock.patch.object(server, "_dispatch_sync", return_value=server._json_result({"ok": True})) as run:
            self.assertFalse(call("list_windows", {"_scope": {"allow": []}})[0])
        run.assert_called_once()
        self.assertNotIn("_scope", str([t.input_schema for t in server.TOOLS]))


class TypingTests(unittest.TestCase):
    def test_typing_stops_when_another_window_comes_to_the_front(self) -> None:
        fronts = iter([PAD, PAD, CALC])
        with (
            mock.patch.object(wb, "verify_keyboard_target", return_value={"hwnd": PAD}), mock.patch.object(wb, "check_emergency_stop"),
            mock.patch.object(wb, "check_failsafe"), mock.patch.object(wb, "_send_inputs") as sent,
            mock.patch.object(wb, "get_foreground_window_info", side_effect=lambda: {"hwnd": next(fronts), "title": "Other"}),
            self.assertRaisesRegex(wb.FocusGuardError, "after 10 of 100"),
        ):  # fmt: skip
            wb.type_text("x" * 100, interval_ms=0)
        self.assertEqual(sent.call_count, 10)

    def test_slow_typing_ends_before_the_caller_gives_up(self) -> None:
        now = [0.0]
        with (
            mock.patch.object(wb, "verify_keyboard_target", return_value={"hwnd": PAD}), mock.patch.object(wb, "check_emergency_stop"),
            mock.patch.object(wb, "check_failsafe"), mock.patch.object(wb, "_send_inputs"),
            mock.patch.object(wb, "get_foreground_window_info", return_value={"hwnd": PAD, "title": "Pad"}),
            mock.patch.object(wb.time, "monotonic", lambda: now[0]), mock.patch.object(wb.time, "sleep", lambda s: now.__setitem__(0, now[0] + s)),
        ):  # fmt: skip
            self.assertEqual(wb.type_text("x" * 4000, interval_ms=200)["chars_typed"], 4000)
        self.assertLess(now[0], 31)


if __name__ == "__main__":
    unittest.main()
