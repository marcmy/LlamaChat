"""Agent9 tests: apps, UI Automation service, window capture, guards and MCP schemas.

Everything is mocked. No test reads or changes the real desktop.
"""

import asyncio
import dataclasses
import json
import re
import pathlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import apps
import capture
from cu_errors import ToolError
import cu_errors
import server
import uia
import uia_actions
from uia_driver import Node, ProviderFailure, StaleElement
import win32_backend as wb

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

HWND = 0x5001


class FakeWin:
    """Stand-in for winapi with one application window."""

    GA_ROOT, WS_CAPTION, WS_THICKFRAME = 2, 0xC00000, 0x40000

    def __init__(self) -> None:
        self.exists, self.hung, self.enabled, self.fg = True, False, True, 0x9999
        self.pid, self.started, self.process, self.related = 77, 1000, "demo.exe", []

    def is_window(self, h): return self.exists
    def is_hung(self, h): return self.hung
    def is_enabled(self, h): return self.enabled or h != HWND
    def is_visible(self, h): return True
    def is_cloaked(self, h): return False
    def is_minimized(self, h): return False
    def style(self, h): return self.WS_CAPTION
    def title(self, h): return "Demo" if h == HWND else "Question"
    def class_name(self, h): return "Demo"
    def window_pid(self, h): return self.pid
    def foreground(self): return self.fg
    def related_windows(self, h): return list(self.related) if h == HWND else []
    def same_window_family(self, a, b): return a == b
    def top_level_windows(self): return [HWND, *self.related]
    def identity(self, h):
        return {"hwnd": h, "pid": self.pid, "started": self.started, "process": self.process, "path": "C:\\d\\demo.exe", "title": self.title(h), "class": "Demo"}  # fmt: skip


def node(role, name="", aid="", rid=1, patterns=(), **kw):
    base = dict(el=object(), role=role, name=name, aid=aid, cls="", framework="WPF", rect=(10, 20, 100, 30), runtime_id=(1, rid), pid=77,
                native_hwnd=0, enabled=True, offscreen=False, focused=False, focusable=True, password=False, patterns=set(patterns),
                readonly=False, toggle=0, expand=3, selected=False, number=0.0, number_min=0.0, number_max=0.0, number_readonly=False,
                can_scroll=False)  # fmt: skip
    return Node(**{**base, **kw})


class FakeDriver:
    def __init__(self, nodes) -> None:
        self.nodes, self.values, self.calls, self.dead, self.on_do = list(nodes), {}, [], set(), None

    def root(self, hwnd): return node("Window", "Demo", rid=0, patterns=["window"])
    def refresh(self, n):
        if n.runtime_id in self.dead:
            raise StaleElement("gone")
        return dataclasses.replace(self.live(n))
    def live(self, n): return next((x for x in [*self.nodes, self.root(0)] if x.runtime_id == n.runtime_id), n)
    def children(self, n): return [dataclasses.replace(x) for x in self.nodes] if n.role == "Window" else []
    def find(self, top, name=None, exact=False, aid=None, roles=None, pattern=None, cap=200):
        out = []
        for n in self.nodes:
            if n.runtime_id in self.dead or (aid and n.aid != aid) or (roles and uia._ROLE_IDS[n.role.lower()] not in roles):
                continue
            if name and (n.name.lower() != name.lower() if exact else name.lower() not in n.name.lower()):
                continue
            if pattern and pattern not in n.patterns:
                continue
            out.append(dataclasses.replace(n))
        return out
    def value(self, n):
        assert not n.password, "a password value was read"
        return self.values.get(n.runtime_id, "")
    def item_by_name(self, n, name): return None
    def page_url(self, n): return self.url
    url = None
    def do(self, n, op, arg=None):
        self.calls.append((n.name, op, arg))
        if self.on_do:
            self.on_do()
        live = self.live(n)
        if op == "toggle": live.toggle = 1 - live.toggle
        if op == "set_value": self.values[n.runtime_id] = arg
        if op == "select": live.selected = True
        if op in ("expand", "collapse"): live.expand = int(op == "expand")
    def close(self): pass


class UiaCase(unittest.TestCase):
    def setUp(self) -> None:
        self.win = FakeWin()
        self.save = node("Button", "Save", "save", 1, ["invoke"])
        self.box = node("CheckBox", "Wrap", "wrap", 2, ["toggle"])
        self.field = node("Edit", "Title", "title", 3, ["value"])
        self.secret = node("Edit", "Password", "pw", 4, ["value"], password=True)
        self.drv = FakeDriver([self.save, self.box, self.field, self.secret])
        self.svc = uia.UiaService(lambda: self.drv)
        for p in (
            mock.patch.object(uia, "wa", self.win),
            mock.patch.object(uia, "VERIFY_S", 0.15),
            mock.patch.object(wb, "check_emergency_stop"),
            mock.patch.object(wb, "check_failsafe"),
        ):
            p.start()
            self.addCleanup(p.stop)

    def ref(self, name):
        return self.svc.find(HWND, name=name)["elements"][0]["ref"]

    def fails(self, code, fn, *a, **k):
        with self.assertRaises(ToolError) as cm:
            fn(*a, **k)
        self.assertEqual(cm.exception.code, code, cm.exception)
        return cm.exception.payload()

    def test_find_needs_a_criterion_and_reports_actions(self):
        self.fails("invalid_argument", self.svc.find, HWND)
        got = self.svc.find(HWND, name="sav")
        self.assertEqual(got["elements"][0]["actions"], ["invoke"])
        self.assertEqual(got["elements"][0]["role"], "Button")

    def test_refs_are_stable_and_bound_to_the_process(self):
        ref = self.ref("Save")
        self.assertEqual(ref, self.ref("Save"))
        self.win.started = 2000  # same handle number, different process
        self.fails("window_unavailable", self.svc.act, "invoke", ref=ref)
        self.assertEqual(self.drv.calls, [])

    def test_stale_element_is_refused_or_safely_found_again(self):
        ref = self.ref("Save")
        self.drv.dead.add(self.save.runtime_id)
        self.fails("element_stale", self.svc.act, "invoke", ref=ref)
        self.drv.nodes.append(node("Button", "Save", "save", 11, ["invoke"]))
        self.assertTrue(self.svc.act("invoke", ref=ref)["re_resolved"])
        self.fails("element_stale", self.svc.act, "invoke", ref="zzz1")

    def test_recycled_list_item_is_not_acted_on(self):
        ref = self.ref("Save")
        self.save.name = "Delete everything"
        self.fails("element_stale", self.svc.act, "invoke", ref=ref)
        self.fails("state_mismatch", self.svc.act, "invoke", ref=ref, name="Save")
        self.assertEqual(self.drv.calls, [])

    def test_ambiguous_and_near_matches_are_refused(self):
        self.drv.nodes.append(node("Button", "Save", "save2", 12, ["invoke"]))
        got = self.fails("target_ambiguous", self.svc.act, "invoke", hwnd=HWND, name="Save")
        self.assertEqual(len(got["candidates"]), 2)
        self.fails("target_ambiguous", self.svc.act, "invoke", hwnd=HWND, name="Sav")
        self.assertEqual(self.drv.calls, [])

    def test_caption_with_the_same_name_does_not_make_a_field_ambiguous(self):
        self.drv.nodes.append(node("Text", "Title", "", 13))
        self.assertEqual(self.svc.act("set_value", hwnd=HWND, name="Title", value="x")["status"], "verified")

    def test_checkbox_is_not_toggled_when_already_right(self):
        self.box.toggle = 1
        out = self.svc.act("set_checked", hwnd=HWND, name="Wrap", value="on")
        self.assertEqual((out["status"], self.drv.calls), ("already", []))
        out = self.svc.act("set_checked", hwnd=HWND, name="Wrap", value="off")
        self.assertEqual((out["before"]["checked"], out["after"]["checked"]), (True, False))

    def test_unverified_toggle_is_sent_once(self):
        with mock.patch.object(self.drv, "do", side_effect=lambda n, op, arg=None: self.drv.calls.append(op)):
            out = self.svc.act("set_checked", hwnd=HWND, name="Wrap", value="on")
        self.assertEqual((out["ok"], out["status"], self.drv.calls), (False, "unverified", ["toggle"]))

    def test_expected_state_and_document_overwrite(self):
        self.drv.values[self.field.runtime_id] = "old"
        self.fails("state_mismatch", self.svc.act, "set_value", hwnd=HWND, name="Title", value="new", expected="other")
        self.drv.nodes.append(node("Document", "Body", "body", 14, ["value"]))
        self.drv.values[(1, 14)] = "user text"
        self.fails("state_mismatch", self.svc.act, "set_value", hwnd=HWND, name="Body", value="x")
        self.assertEqual(self.svc.act("set_value", hwnd=HWND, name="Body", value="x", replace=True)["status"], "verified")

    def test_password_is_never_read_or_written(self):
        out = self.svc.find(HWND, name="Password")["elements"][0]
        self.assertTrue(out["password"])
        self.assertNotIn("value", out)
        self.fails("permission_denied", self.svc.act, "set_value", ref=out["ref"], value="x")
        self.fails("permission_denied", self.svc.inspect, out["ref"], text=True)

    def test_modal_and_disabled_controls(self):
        ref = self.ref("Wrap")
        self.win.enabled, self.win.related = False, [0x6001]
        got = self.fails("blocked_by_modal", self.svc.act, "set_checked", ref=ref, value="on")
        self.assertEqual(got["dialog"]["hwnd"], 0x6001)
        self.win.enabled, self.win.related = True, []
        self.save.enabled = False
        self.fails("element_disabled", self.svc.act, "invoke", hwnd=HWND, name="Save")

    def test_focus_needs_the_foreground(self):
        self.fails("requires_foreground", self.svc.act, "focus", hwnd=HWND, name="Title")
        self.drv.nodes.append(node("MenuItem", "File", "", 15, ["expand"], framework="Win32", expand=0))
        self.fails("requires_foreground", self.svc.act, "expand", hwnd=HWND, name="File")

    def test_emergency_stop_is_checked_right_before_the_side_effect(self):
        calls = []

        def stop():
            calls.append(1)
            if len(calls) > 1:  # passes on entry, latched while the element was being resolved
                raise wb.EmergencyStopError("latched")

        with mock.patch.object(wb, "check_emergency_stop", side_effect=stop), self.assertRaises(wb.EmergencyStopError):
            self.svc.act("invoke", hwnd=HWND, name="Save")
        self.assertEqual(self.drv.calls, [])

    def test_slow_read_cannot_act_after_the_timeout_was_reported(self):
        ref, gate = self.ref("Save"), threading.Event()
        real = self.drv.refresh

        def slow(n):
            gate.wait(5)
            return real(n)

        with mock.patch.object(self.drv, "refresh", side_effect=slow), mock.patch.object(uia.UiaService, "run", _run_with(0.2)):
            self.fails("operation_timeout", self.svc.act, "invoke", ref=ref)
            gate.set()
            time.sleep(0.2)
        self.assertEqual(self.drv.calls, [])

    def test_timeout_after_the_action_is_an_unknown_outcome(self):
        gate = threading.Event()
        self.drv.on_do = lambda: gate.wait(5)
        with mock.patch.object(uia.UiaService, "run", _run_with(0.2)):
            got = self.fails("outcome_unknown", self.svc.act, "invoke", hwnd=HWND, name="Save")
        gate.set()
        self.assertIn("NOT repeat", got["next"])
        self.assertEqual(len(self.drv.calls), 1)

    def test_blocked_workers_are_limited(self):
        gate = threading.Event()
        for _ in range(uia.MAX_STUCK_WORKERS):
            self.fails("operation_timeout", self.svc.run, lambda d, j: gate.wait(5), 0.05)
        self.fails("operation_timeout", self.svc.run, lambda d, j: 1, 0.5)
        gate.set()
        time.sleep(0.1)
        self.assertEqual(self.svc.run(lambda d, j: 1, 1.0), 1)

    def test_hung_window_is_refused_without_a_call(self):
        ref = self.ref("Save")
        self.win.hung = True
        self.fails("window_unavailable", self.svc.act, "invoke", ref=ref)

    def test_llamachat_cannot_approve_itself(self):
        self.win.process = "msedge.exe"
        for url in ("http://127.0.0.1:8080/#/chat", "http://localhost:8080", None):
            self.drv.url = url
            self.fails("permission_denied", self.svc.act, "invoke", hwnd=HWND, name="Save")
        self.drv.url = "https://example.com/"
        self.assertEqual(self.svc.act("invoke", hwnd=HWND, name="Save")["status"], "dispatched")

    def test_wait_is_bounded_and_reads_only(self):
        threading.Timer(0.3, lambda: setattr(self.box, "toggle", 1)).start()
        self.assertTrue(self.svc.wait_for("checked", timeout=3, hwnd=HWND, name="Wrap")["met"])
        self.assertFalse(self.svc.wait_for("exists", timeout=0.3, hwnd=HWND, name="nope")["met"])
        self.assertTrue(self.svc.wait_for("gone", timeout=0.3, hwnd=HWND, name="nope")["met"])
        self.assertEqual(self.drv.calls, [])

    def test_tree_reports_only_changes_when_asked(self):
        b = {"left": 0, "top": 0, "width": 1000, "height": 1000}
        first = self.svc.tree(HWND, ref_bounds=b)
        self.assertEqual(first["element_count"], 4)
        self.assertNotIn("enabled", first["elements"][0])
        self.box.toggle = 1
        diff = self.svc.tree(HWND, ref_bounds=b, changes_only=True)
        self.assertEqual([e["name"] for e in diff["elements"]], ["Wrap"])


def _run_with(timeout):
    real = uia.UiaService.run
    return lambda self, fn, _t: real(self, fn, timeout)


def app(name, exe="C:\\Apps\\x.exe", **k):
    a = {"name": name, "type": "desktop", "aumid": "", "exe": exe, "args": "", "aliases": [], "windows": [], "source": "start_menu", **k}
    a["id"] = apps._app_id(name, exe + a["args"])
    return a


class AppTests(unittest.TestCase):
    def test_ranking_is_fuzzy_and_deterministic(self):
        items = [app("Notepad++", "C:\\Apps\\notepad++.exe"), app("Notepad", "C:\\Windows\\notepad.exe"), app("Visual Studio Code", "C:\\Apps\\Code.exe", aliases=["vscode"])]
        self.assertEqual([a["name"] for _, a in apps._ranked("NOTEPAD", items)], ["Notepad", "Notepad++"])
        self.assertEqual(apps._ranked("vscode", items)[0][1]["name"], "Visual Studio Code")
        self.assertEqual(apps._ranked("notepda", items)[0][1]["name"], "Notepad")
        self.assertEqual(apps._ranked("spreadsheet", items), [])
        self.assertEqual(apps._ranked("notepad", items), apps._ranked("notepad", items[::-1]))

    def test_sources_are_merged_and_noise_removed(self):
        def sc(name, exe, source="start_menu", args=""):
            return {"name": name, "exe": exe, "args": args, "cwd": "", "runas": False, "source": source}

        with (
            mock.patch.object(apps, "_apps_folder", return_value=[("Calculator", "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"), ("Demo", "Demo.App")]),
            mock.patch.object(apps, "_shortcuts", return_value=[sc("Demo", "C:\\D\\demo.exe"), sc("Demo", "c:\\d\\DEMO.exe"), sc("Uninstall Demo", "C:\\D\\u.exe"), sc("Demo Help", "C:\\D\\h.exe")]),
            mock.patch.object(apps, "_app_paths", return_value=[sc("demo", "C:\\D\\demo.exe", "app_paths"), sc("Calculator", "C:\\W\\calc.exe", "app_paths")]),
            mock.patch.object(apps, "_load_config", return_value={}),
        ):
            got, problems = apps._build()
        self.assertEqual([a["name"] for a in got], ["Calculator", "Demo", "File Explorer"])
        self.assertEqual((got[1]["aumid"], problems), ("Demo.App", []))
        self.assertIn("calc", got[0]["aliases"])

    def test_unsafe_targets_cannot_be_launched(self):
        with mock.patch.object(os.path, "isfile", return_value=True):
            self.assertIsNone(apps.launch_block_reason(app("Good", "C:\\Apps\\good.exe")))
            for exe in ("C:\\Windows\\System32\\cmd.exe", "C:\\p\\pwsh.exe", "C:\\p\\python3.12.exe", "C:\\p\\rundll32.exe", "\\\\srv\\s\\a.exe",
                        "C:\\Users\\u\\Downloads\\a.exe", "C:\\Users\\u\\AppData\\Local\\Temp\\a.exe", "C:\\p\\a.bat", "C:\\p\\a.lnk", "a.exe"):  # fmt: skip
                self.assertTrue(apps.launch_block_reason(app("Bad", exe)), exe)
            self.assertTrue(apps.launch_block_reason(app("Admin", runas=True)))
        self.assertTrue(apps.launch_block_reason({**app("T"), "type": "packaged", "aumid": "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"}))

    def test_renamed_shell_and_console_programs_are_caught(self):
        cmd = os.path.expandvars(r"%SystemRoot%\System32\cmd.exe")
        with mock.patch.object(apps, "launch_block_reason", return_value=None):
            self.assertEqual(apps._deep_block_reason(app("Where", os.path.expandvars(r"%SystemRoot%\System32\where.exe"))), "a console program, not a desktop application")
        with tempfile.TemporaryDirectory() as tmp:
            copy = os.path.join(tmp, "innocent.exe")
            Path(copy).write_bytes(Path(cmd).read_bytes())
            with mock.patch.object(apps, "launch_block_reason", return_value=None), mock.patch.object(apps, "_UNTRUSTED_DIRS", apps.re.compile("$^")):
                self.assertIsNotNone(apps._deep_block_reason(app("Innocent", copy)))

    def _launch(self, ref, items, **k):
        with (
            mock.patch.object(apps, "_with_windows", return_value=(items, [])),
            mock.patch.object(wb, "check_emergency_stop"),
            mock.patch.object(wb, "check_failsafe"),
            mock.patch.object(apps, "_start_exe", side_effect=AssertionError("started")),
            mock.patch.object(apps, "_activate_package", side_effect=AssertionError("started")),
            mock.patch.object(apps.wa, "is_minimized", return_value=False),
            mock.patch.object(apps.wa, "foreground", return_value=1),
        ):
            return apps.launch(ref, **k)

    def test_paths_commands_and_arguments_are_rejected(self):
        for bad in ("C:\\Windows\\notepad.exe", "notepad.exe /p x", "cmd /c dir", "https://x.y", "notepad~000000", ""):
            with self.assertRaises(ToolError) as cm:
                self._launch(bad, [app("Notepad")])
            self.assertIn(cm.exception.code, ("app_not_found", "invalid_argument"), bad)
        self.assertEqual(set(self._tool("launch_app").input_schema["properties"]), {"app", "new_instance", "focus", "timeout", "observe_after"})

    @staticmethod
    def _tool(name):
        return next(t for t in server.TOOLS if t.name == name)

    def test_running_app_is_reused_and_ambiguity_reported(self):
        w = {"hwnd": 5, "title": "n", "pid": 9, "process": "x.exe"}
        out = self._launch("Notepad", [app("Notepad", windows=[w])])
        self.assertEqual((out["status"], out["window"]["hwnd"]), ("already_running", 5))
        with self.assertRaises(ToolError) as cm:
            self._launch("Tool", [app("Tool", "C:\\a\\t.exe"), app("Tool", "C:\\b\\t.exe")])
        self.assertEqual(cm.exception.code, "target_ambiguous")

    def test_emergency_stop_blocks_launch(self):
        with mock.patch.object(wb, "check_emergency_stop", side_effect=wb.EmergencyStopError("x")), self.assertRaises(wb.EmergencyStopError):
            apps.launch("Notepad")


@unittest.skipIf(Image is None, "Pillow missing")
class CaptureTests(unittest.TestCase):
    FRAME = {"left": -1080, "top": -300, "width": 800, "height": 1600}  # portrait monitor left of the primary

    def setUp(self):
        self.img = Image.effect_noise((800, 1600), 80).convert("RGB")
        w = mock.Mock()
        w.is_window.return_value = w.is_visible.return_value = True
        w.is_minimized.return_value = w.is_cloaked.return_value = w.is_hung.return_value = False
        w.display_affinity.return_value = 0
        w.foreground.return_value = 1
        w.frame_bounds.side_effect = lambda h: dict(self.FRAME)
        w.client_bounds.side_effect = lambda h: {"left": -1080, "top": -260, "width": 800, "height": 1560}
        self.w = w
        for p in (mock.patch.object(capture, "wa", w), mock.patch.object(capture, "covering_windows", side_effect=lambda h: self.covered)):
            p.start()
            self.addCleanup(p.stop)
        self.covered = True

    def grab(self, wgc=None, pw=None, **k):
        fail = capture.CaptureFailed("nope")
        with (
            mock.patch.object(capture, "grab_wgc", side_effect=[wgc or fail]),
            mock.patch.object(capture, "grab_printwindow", side_effect=[pw or fail]),
            mock.patch.object(capture, "_grab_desktop", return_value=self.img) as desk,
        ):
            self.desk = desk
            return capture.capture_window(9, **k)

    def test_occluded_window_uses_graphics_capture(self):
        _, info = self.grab(wgc=self.img)
        self.assertEqual((info["method"], info["occluded"], info["activated"]), ("wgc", True, False))

    def test_fallback_order_and_reason(self):
        _, info = self.grab(pw=self.img)
        self.assertEqual(info["method"], "printwindow")
        self.assertIn("wgc", info["fallback_reason"])

    def test_black_or_flat_results_are_never_a_success(self):
        for bad in (Image.new("RGB", (800, 1600)), Image.new("RGB", (800, 1600), (255, 255, 255))):
            with self.assertRaises(ToolError) as cm:
                self.grab(wgc=Image.new("RGB", (800, 1600)), pw=bad)
            self.assertEqual(cm.exception.code, "capture_unsupported")

    def test_never_falls_back_to_a_covered_desktop(self):
        with self.assertRaises(ToolError):
            self.grab()
        self.desk.assert_not_called()
        self.covered = False
        self.assertEqual(self.grab()[1]["method"], "desktop")

    def test_protected_minimized_and_closed_windows(self):
        self.w.display_affinity.return_value = 0x11
        with self.assertRaises(ToolError) as cm:
            self.grab(wgc=self.img)
        self.assertEqual((cm.exception.code, cm.exception.extra["reason"]), ("capture_unsupported", "protected"))
        self.w.is_minimized.return_value = True
        with self.assertRaises(ToolError) as cm:
            self.grab(wgc=self.img)
        self.assertEqual(cm.exception.extra["reason"], "minimized")
        self.w.is_window.return_value = False
        with self.assertRaises(ToolError) as cm:
            self.grab(wgc=self.img)
        self.assertEqual(cm.exception.code, "window_unavailable")

    def test_blocked_capture_threads_are_limited(self):
        gate = threading.Event()
        for _ in range(capture.MAX_STUCK):
            with self.assertRaises(capture.CaptureFailed):
                capture._bounded(lambda: gate.wait(5), 0.05, "t")
        with self.assertRaisesRegex(capture.CaptureFailed, "still blocked"):
            capture._bounded(lambda: 1, 0.05, "t")
        gate.set()
        time.sleep(0.1)
        self.assertEqual(capture._bounded(lambda: 1, 0.5, "t"), 1)

    def test_image_coordinates_map_back_to_the_desktop(self):
        virt = {"left": -1080, "top": -300, "width": 3000, "height": 1920}
        target = {"hwnd": 9, "title": "W", "process": "w.exe", "pid": 4}
        with (
            mock.patch.object(wb, "wa", self.w),
            mock.patch.object(wb, "get_virtual_bounds", return_value=virt),
            mock.patch.object(wb, "get_cursor_pos", return_value=(500, 500)),
            mock.patch.object(wb, "target_window", return_value=target),
            mock.patch.object(capture, "grab_wgc", return_value=self.img),
        ):
            meta, _ = wb.capture_screenshot(hwnd=9, max_width=400, area="client")
            self.assertEqual(meta["image_size"], [400, 780])
            self.assertEqual(meta["capture_bounds_px"], {"left": -1080, "top": -260, "width": 800, "height": 1560})
            cid = meta["capture_id"]
            self.assertEqual(wb.capture_point(cid, 0, 0), (-1080, -260, 9))
            self.assertEqual(wb.capture_point(cid, 1000, 1000), (-281, 1299, 9))
            self.assertEqual(wb.get_last_inspection()["hwnd"], 9)
            self.w.frame_bounds.side_effect = lambda h: {**self.FRAME, "left": 0}
            with self.assertRaises(ToolError) as cm:
                wb.capture_point(cid, 1, 1)
            self.assertEqual(cm.exception.code, "capture_stale")
            with self.assertRaises(ToolError):
                wb.capture_point("nope", 1, 1)


class GuardTests(unittest.TestCase):
    def setUp(self):
        w = self.w = mock.Mock(GA_ROOT=2)
        w.foreground.return_value, w.window_from_point.return_value = 10, 20
        w.ancestor.side_effect = lambda h, _f: h
        w.same_window_family.return_value = False
        w.window_pid.side_effect = lambda h: h
        w.class_name.return_value = "Toast"
        w.identity.return_value = {"title": "Pop-up", "process": "other.exe"}
        p = mock.patch.object(wb, "wa", w)
        p.start()
        self.addCleanup(p.stop)

    def test_click_on_a_covering_window_is_refused(self):
        with (
            mock.patch.object(wb, "verify_input_target"), mock.patch.object(wb, "check_failsafe"), mock.patch.object(wb, "check_emergency_stop"),
            mock.patch.object(wb, "_send_inputs") as sent, self.assertRaises(wb.FocusGuardError),
        ):  # fmt: skip
            wb.mouse_click(5, 5)
        sent.assert_not_called()

    def test_same_window_popups_and_shell_are_allowed(self):
        self.w.window_from_point.return_value = 10
        wb.check_point_target(1, 1)
        self.w.window_from_point.return_value, self.w.same_window_family.return_value = 20, True
        wb.check_point_target(1, 1)
        self.w.same_window_family.return_value, self.w.class_name.return_value = False, "Shell_TrayWnd"
        wb.check_point_target(1, 1)
        self.w.class_name.return_value = "Toast"
        wb.check_point_target(1, 1, {"allow_unverified_focus": True})

    def test_focus_does_not_guess_between_equal_titles(self):
        rows = [{"hwnd": h, "title": "Doc", "process": "a.exe", "is_foreground": False, "is_minimized": False} for h in (1, 2)]
        with mock.patch.object(wb, "list_windows", return_value=rows), self.assertRaises(ToolError) as cm:
            wb.target_window(title="Doc")
        self.assertEqual(cm.exception.code, "target_ambiguous")

    def test_ref_click_is_bound_to_its_window(self):
        with mock.patch.object(uia.service, "locate", return_value={"center": [7, 8], "hwnd": 33}), mock.patch.object(server, "wa", self.w):
            self.assertEqual(server._resolve_point({"ref": "a1"}, None), (7, 8, {"expected_hwnd": 33}))


class ServerTests(unittest.TestCase):
    def test_every_tool_has_a_strict_schema(self):
        names = [t.name for t in server.TOOLS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 17)
        for old in ("screenshot", "list_windows", "ui_tree", "cursor_info", "wait", "click", "move", "drag", "scroll", "type_text", "press_keys", "focus_window"):
            self.assertIn(old, names)
        for t in server.TOOLS:
            self.assertFalse(t.input_schema["additionalProperties"], t.name)
            self.assertLessEqual(set(t.input_schema.get("required", [])), set(t.input_schema["properties"]))
            self.assertLess(len(t.description), 420, t.name)

    def test_errors_are_structured_json(self):
        for exc, code in ((wb.FocusGuardError("a"), "focus_changed"), (wb.EmergencyStopError("b"), "emergency_stop"), (wb.FailsafeTriggeredError("c"), "failsafe"), (ToolError("element_stale", "d"), "element_stale")):  # fmt: skip
            with mock.patch.object(server, "_dispatch_sync", side_effect=exc):
                res = asyncio.run(server._on_call_tool(None, _params("click", {})))
            body = json.loads(res.content[0].text)
            self.assertTrue(res.is_error)
            self.assertEqual(body["error"], code)
            self.assertTrue(body["next"])

    def test_every_action_and_condition_is_implemented(self):
        self.assertEqual(self._enum("element_action", "action"), uia_actions.ACTIONS)
        self.assertEqual(self._enum("wait", "until"), uia_actions.WAIT_STATES)

    @staticmethod
    def _enum(tool, prop):
        return next(t for t in server.TOOLS if t.name == tool).input_schema["properties"][prop]["enum"]

    def test_starts_without_loading_heavy_modules(self):
        import subprocess

        code = "import sys, server; print([m for m in ('comtypes', 'PIL', 'mss', 'pythoncom', 'winrt', 'uia', 'apps', 'capture') if m in sys.modules])"
        out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(server.__file__)))
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)


def _params(name, arguments):
    p = mock.Mock()
    p.name, p.arguments = name, arguments
    return p



class SkillTests(unittest.TestCase):
    """The skill must only teach tools, actions and codes that exist."""

    def test_skill_matches_the_server(self):
        here = pathlib.Path(__file__).resolve().parent
        root = next((p for p in (here / "skill", here.parent / "skills" / "computer-use") if p.is_dir()), None)
        if root is None:
            self.skipTest("needs the local computer-use skill")
        texts = {p.name: p.read_text(encoding="utf-8") for p in [root / "SKILL.md", *sorted((root / "references").glob("*.md"))]}
        self.assertEqual(8, len(texts))
        self.assertLess(len(texts["SKILL.md"]) / 4, 1500)  # about four characters per token
        everything = "\n".join(texts.values())
        tools = {t.name for t in server.TOOLS}
        self.assertEqual(set(), set(re.findall(r"computer_([a-z_]+)", everything)) - tools)
        rows = re.findall(r"^\| (`[^|]+) \|", texts["recovery.md"], re.M)
        codes = {c for row in rows for c in re.findall(r"`([a-z_]+)`", row)} - {"error"}
        codes -= {"look_first"}  # answered by the Agent Service, not by this server
        self.assertEqual(set(cu_errors.NEXT_STEP) - {"invalid_argument"}, codes)
        rows = re.findall(r"^\| (`[^|]+) \|", texts["input.md"], re.M)
        self.assertEqual(set(), {c for row in rows for c in re.findall(r"`([a-z_]+)`", row)} - set(uia_actions.ACTIONS))
        for link in re.findall(r"references/([a-z]+\.md)", texts["SKILL.md"]):
            self.assertIn(link, texts)

    def test_read_only_hints(self):
        acting = {t.name for t in server.TOOLS if not t.annotations.read_only_hint}
        self.assertEqual({"launch_app", "element_action", "focus_window", "click", "move", "drag", "scroll", "type_text", "press_keys"}, acting)


if __name__ == "__main__":
    unittest.main()
