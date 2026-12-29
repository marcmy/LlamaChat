"""Regressions from the first real Calculator run. Everything that touches the desktop is mocked."""

from __future__ import annotations

import asyncio
import json
import os
import types as pytypes
import unittest
from unittest import mock

import apps
import server
import win32_backend as wb
import test_agent9 as base

CHAT = {"hwnd": 5, "process": "chrome.exe", "title": "47 x 36 - Llama Chat - Google Chrome", "pid": 1}
CALC = {"hwnd": 77, "process": "ApplicationFrameHost.exe", "title": "Calculator", "pid": 2}


def call(name: str, args: dict | None):
    res = asyncio.run(server._on_call_tool(None, pytypes.SimpleNamespace(name=name, arguments=args)))
    return res.is_error if hasattr(res, "is_error") else res.isError, json.loads(res.content[0].text)


class ArgumentTests(unittest.TestCase):
    def test_a_missing_argument_says_what_to_send(self) -> None:
        with mock.patch.object(apps, "launch") as launch:
            failed, out = call("launch_app", {"cwd": "C:/w", "conversation_id": "c"})
        self.assertTrue(failed)
        launch.assert_not_called()
        self.assertEqual((out["error"], out["missing"], out["example"]), ("invalid_argument", ["app"], {"app": "calculator"}))
        self.assertIn("needs app, but the call had no arguments", out["message"])
        self.assertIn("App id", out["accepts"]["app"])

    def test_every_required_argument_of_every_tool_is_checked(self) -> None:
        for tool in server.TOOLS:
            with self.subTest(tool.name), mock.patch.object(server, "_dispatch_sync") as run:
                required = tool.input_schema.get("required", [])
                if required:
                    self.assertEqual(call(tool.name, {})[1]["missing"], required)
                self.assertEqual(call(tool.name, {**dict.fromkeys(required, "1"), "nonsense": 1})[1]["unknown"], ["nonsense"])
                run.assert_not_called()
        for name, example in server._EXAMPLES.items():
            server._checked_args(name, example)

    def test_arguments_pass_unchanged_and_host_fields_are_dropped(self) -> None:
        with mock.patch.object(apps, "launch", return_value={"ok": True}) as launch:
            self.assertFalse(call("launch_app", {"app": "calculator~1", "focus": "false", "cwd": "C:/w", "conversation_id": "c", "timeout": None})[0])
        launch.assert_called_once_with("calculator~1", new_instance=False, focus=False, timeout=15.0)


class KeyboardTargetTests(unittest.TestCase):
    def check(self, front: dict, inspected: dict | None, named: bool, guard: dict | None = None) -> str:
        with (
            mock.patch.dict(os.environ, {"COMPUTER_STRICT_FOCUS_GUARD": "1"}), mock.patch.object(wb, "get_foreground_window_info", return_value=front),
            mock.patch.object(wb, "check_emergency_stop"), mock.patch.object(wb, "check_failsafe"), mock.patch.object(wb, "_send_inputs") as sent,
            mock.patch.object(wb, "_last_inspection", None),
        ):  # fmt: skip
            wb._record_last_inspection(inspected, named=named)
            for send in (lambda: wb.type_text("47*36", 0, guard=guard), lambda: wb.press_keys("enter", guard=guard)):
                try:
                    send()
                except wb.FocusGuardError as exc:
                    self.assertFalse(sent.called)
                    return str(exc)
            self.assertTrue(sent.called)
            return ""

    def test_looking_at_whatever_is_in_front_does_not_choose_a_target(self) -> None:
        self.assertIn("No target window was chosen. In front now: 'Calculator'", self.check(CALC, CALC, named=False))
        self.assertIn("No target window was chosen", self.check(CALC, None, named=False))
        self.assertEqual("", self.check(CALC, CALC, named=True))
        self.assertEqual("", self.check(CALC, CALC, named=False, guard={"expected_hwnd": 77}))

    def test_never_types_into_the_chat_itself(self) -> None:
        for guard in (None, {"expected_hwnd": 5}, {"expected_process": "chrome.exe"}, {"allow_unverified_focus": True}):
            self.assertIn("the chat you are running in", self.check(CHAT, CHAT, named=True, guard=guard))
        for title in ("Llama Chat", "Settings - Llama Chat", "a - Llama Chat - Brave", "x \u2014 Llama Chat"):
            self.assertTrue(wb.is_own_chat({"title": title}), title)
        for title in ("Calculator", "Llama Chat notes.txt - Notepad", "GitHub - ggml-org/llama.cpp - Google Chrome", ""):
            self.assertFalse(wb.is_own_chat({"title": title}), title)


class CalculatorTests(unittest.TestCase):
    setUp = base.UiaCase.setUp

    def test_launch_finds_the_hosted_store_window(self) -> None:
        aumid = "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"
        app = {"id": "calculator~1", "name": "Calculator", "type": "packaged", "aumid": aumid, "exe": "", "args": "", "aliases": ["calc"], "windows": [], "source": "store"}
        frame = {**CALC, "aumid": aumid, "path": "", "class": "ApplicationFrameWindow", "is_minimized": False, "is_foreground": False}
        opened: list[str] = []
        with (
            mock.patch.object(apps, "_with_windows", return_value=([app], [])), mock.patch.object(apps, "running_windows", side_effect=lambda: [frame] if opened else []),
            mock.patch.object(apps, "_activate_package", side_effect=lambda a: opened.append(a) or 901), mock.patch.object(apps, "_child_pids", return_value={901}),
            mock.patch.object(apps, "_running_pids", return_value={901}), mock.patch.object(apps, "window_kind", return_value="main"),
            mock.patch.object(apps.wa, "is_hung", return_value=False), mock.patch.object(apps.wa, "foreground", return_value=0),
            mock.patch.object(wb, "check_emergency_stop"), mock.patch.object(wb, "check_failsafe"),
        ):  # fmt: skip
            for ref in ("calculator~1", "Calculator", "calc", "calc.exe"):
                opened.clear()
                out = apps.launch(ref, timeout=2)
                self.assertEqual((out["status"], out["window"]["hwnd"], opened), ("launched", 77, [aumid]), ref)

    def test_a_name_that_matches_nothing_lists_the_names_there_are(self) -> None:
        out = self.svc.find(base.HWND, name="4", role="Button")
        self.assertEqual(out["total"], 0)
        self.assertIn("Save", out["available_names"])
        self.assertIn("available_names", out["next"])


if __name__ == "__main__":
    unittest.main()
