"""An action and one look after it, in one call. The windows are pictures drawn here; no input is sent."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
import types as pytypes
import unittest
from unittest import mock

from PIL import Image, ImageDraw

import capture
import observe
import server
import win32_backend as wb
from cu_errors import ToolError

APP, DIALOG, OTHER, CHAT = 7, 8, 9, 5
TITLES = {APP: "Game", DIALOG: "Game - New?", OTHER: "Mail", CHAT: "Llama Chat - Google Chrome"}
PIDS = {APP: 70, DIALOG: 70, OTHER: 90, CHAT: 50}


def picture(*marks: tuple[int, int, int, int], size=(800, 600)) -> Image.Image:
    img = Image.new("RGB", size, (30, 90, 40))
    for m in marks:
        ImageDraw.Draw(img).rectangle(m, fill=(240, 240, 240))
    return img


class Comparing(unittest.TestCase):
    def test_one_pixel_is_found_and_nothing_is_nothing(self):
        a = picture()
        self.assertEqual(observe.changed_areas(a, a.copy()), [])
        for spot in ((0, 0), (799, 599), (401, 333)):
            b = a.copy()
            b.putpixel(spot, (30, 90, 60))
            self.assertEqual(observe.changed_areas(a, b), [(*spot, spot[0] + 1, spot[1] + 1)])

    def test_separate_places_are_separate_largest_first(self):
        areas = observe.changed_areas(picture(), picture((10, 10, 40, 30), (500, 300, 700, 500)))
        self.assertEqual(areas, [(500, 300, 701, 501), (10, 10, 41, 31)])
        self.assertIsNone(observe.changed_areas(picture(), picture(size=(810, 600))))

    def test_a_large_window_is_compared_quickly(self):
        a, b = picture(size=(2560, 1440)), picture((100, 100, 900, 900), size=(2560, 1440))
        start = time.perf_counter()
        observe.changed_areas(a, b)
        self.assertLess(time.perf_counter() - start, 0.5)


class Settling(unittest.TestCase):
    def run_frames(self, before, frame_at, **k):
        clock = [0.0]
        with mock.patch.object(observe, "time") as t:
            t.monotonic.side_effect = lambda: clock[0]
            t.sleep.side_effect = lambda s: clock.__setitem__(0, clock[0] + s)
            img, rested = observe.settle(lambda: frame_at(clock[0]), before, **k)
        return img, rested, clock[0]

    def test_waits_for_the_end_of_an_animation(self):
        end = picture((300, 100, 400, 200))
        img, rested, took = self.run_frames(picture(), lambda t: end if t > 0.5 else picture((int(t * 600), 100, int(t * 600) + 100, 200)))
        self.assertEqual((observe.changed_areas(img, end), rested), ([], True))
        self.assertLess(took, 0.8)

    def test_a_slow_reaction_is_waited_for_but_not_forever(self):
        late = picture((10, 10, 50, 50))
        img, rested, _ = self.run_frames(picture(), lambda t: late if t > 0.3 else picture())
        self.assertEqual((observe.changed_areas(img, late), rested), ([], True))
        _, rested, took = self.run_frames(picture(), lambda _t: picture())
        self.assertTrue(rested)
        self.assertLess(took, 0.6)

    def test_a_blinking_caret_does_not_hold_it_up_and_a_video_is_cut_off(self):
        blink = lambda t: picture((100, 100, 200, 120), *([(300, 100, 301, 118)] if int(t / 0.06) % 2 else []))  # noqa: E731
        _, rested, took = self.run_frames(picture(), blink)
        self.assertTrue(rested)
        self.assertLess(took, 0.6)
        _, rested, took = self.run_frames(picture(), lambda t: picture((0, 0, 10 + int(t * 300), 500)))
        self.assertFalse(rested)
        self.assertLess(took, observe.SETTLE_S + 0.2)


class Desktop(unittest.TestCase):
    def setUp(self) -> None:
        self.front, self.open, self.frames = APP, {APP, OTHER, CHAT}, {APP: picture(), OTHER: picture((1, 1, 9, 9)), CHAT: picture()}
        self.captured: list[int] = []
        self.sent: list[str] = []
        self.react = lambda: None
        self.states: list = []
        bounds = {"left": 0, "top": 0, "width": 800, "height": 600}
        wa = mock.Mock(GA_ROOT=2, ancestor=lambda h, _f: h, foreground=lambda: self.front, window_pid=lambda h: PIDS.get(h, 0),
                       is_window=lambda h: h in self.open, is_visible=lambda h: h in self.open, is_minimized=lambda _h: False,
                       title=lambda h: TITLES.get(h, ""), same_window_family=lambda a, b: PIDS.get(a) == PIDS.get(b),
                       identity=lambda h: {"title": TITLES.get(h, ""), "process": f"{h}.exe", "pid": PIDS.get(h, 0)},
                       frame_bounds=lambda _h: bounds, window_from_point=lambda *_: self.front)  # fmt: skip

        def grab(hwnd, burst=None, **_):
            self.captured.append(hwnd)
            if isinstance(self.frames.get(hwnd), Exception):
                raise self.frames[hwnd]
            return self.frames[hwnd], {"method": "wgc", "source_bounds_px": bounds, "occluded": False, "activated": False}

        def click(*_a, **_k):
            self.sent.append("click")
            self.react()
            return {"clicked_px": [1, 1]}

        def outline(_hwnd, max_elements, against, budget_s):
            now = list(self.states)
            fresh = [s for s in now if not against or s not in against]
            return {"window": "Game", "hwnd": _hwnd, "states": now, "elements": [{"ref": "e1", "type": "Edit", "name": s[0]} for s in fresh], "element_count": len(fresh)}

        self.uia = pytypes.SimpleNamespace(service=mock.Mock(outline=outline, window_of=lambda _r: APP))
        describe = lambda h, *_: {"hwnd": h, "title": TITLES[h], "process": "x.exe", "pid": PIDS[h], "is_foreground": h == self.front}  # noqa: E731
        for target, name, value in (
            (observe, "wa", wa), (server, "wa", wa), (wb, "wa", wa), (capture, "capture_window", grab), (wb, "mouse_click", click),
            (wb, "type_text", click), (wb, "check_emergency_stop", mock.Mock()), (wb, "_describe_window", describe),
            (wb, "get_virtual_bounds", lambda: bounds), (wb, "get_monitor_bounds", lambda *_: bounds), (wb, "_last_inspection", None),
            (observe, "SAMPLE_S", 0.005), (observe, "FIRST_CHANGE_S", 0.02), (observe, "SETTLE_S", 0.2),
        ):  # fmt: skip
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.apps: dict[int, str] = {}
        import scope

        p = mock.patch.object(scope, "window_app", lambda h, **_: {"key": self.apps.get(h, str(PIDS[h]))})
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.dict("sys.modules", {"uia": self.uia})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(observe.remember_shown, None, 0, None, "")

    def call(self, name="click", **args):
        params = pytypes.SimpleNamespace(name=name, arguments=args)
        r = asyncio.run(server._on_call_tool(None, params))
        return json.loads(r.content[0].text), [c for c in r.content[1:]], bool(r.is_error)

    def test_without_the_option_nothing_is_looked_at(self):
        out, images, _ = self.call(x=1, y=1)
        self.assertEqual((out, images, self.captured), ({"clicked_px": [1, 1]}, [], []))

    def test_one_call_acts_once_and_shows_the_change(self):
        self.react = lambda: self.frames.__setitem__(APP, picture((400, 300, 479, 359)))
        out, images, _ = self.call(x=1, y=1, observe_after="auto")
        self.assertEqual(self.sent, ["click"])
        self.assertEqual((out["after"]["changed"], out["after"]["changed_areas"]), (True, [[500, 500, 100, 100]]))
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(images[0].data))).size, (800, 600))
        self.assertEqual(wb.capture_point(out["after"]["capture_id"], 500, 500)[2], APP)
        self.assertEqual(wb.get_last_inspection()["hwnd"], APP)

    def test_no_reaction_is_said(self):
        out, _, _ = self.call(x=1, y=1, observe_after="screenshot")
        self.assertFalse(out["after"]["changed"])
        self.assertRegex(out["after"]["next"], "missed.*does not allow.*do not retry")

    def test_a_failed_look_keeps_the_result_and_never_repeats_the_action(self):
        self.react = lambda: self.frames.__setitem__(APP, ToolError("capture_unsupported", "protected"))
        out, images, is_error = self.call(x=1, y=1, observe_after="auto")
        self.assertEqual((is_error, out["clicked_px"], images, self.sent), (False, [1, 1], [], ["click"]))
        self.assertEqual(out["after"]["error"], "capture_unsupported")
        self.assertIn("Do not repeat it", out["after"]["next"])

    def test_a_refused_action_is_reported_without_a_look(self):
        def refuse():
            raise wb.FocusGuardError("another window")

        self.react = refuse
        out, _, is_error = self.call(x=1, y=1, observe_after="auto")
        self.assertEqual((is_error, out["error"]), (True, "focus_changed"))
        self.assertNotIn("after", out)

    def test_a_wrong_mode_does_nothing(self):
        out, _, is_error = self.call(x=1, y=1, observe_after="video")
        self.assertEqual((is_error, out["error"], self.sent), (True, "invalid_argument", []))

    def test_a_dialog_of_the_app_is_shown_but_never_another_program(self):
        def dialog():
            self.open.add(DIALOG)
            self.frames[DIALOG] = picture((5, 5, 60, 60))
            self.front = DIALOG

        self.react = dialog
        out, _, _ = self.call(x=1, y=1, observe_after="auto")
        self.assertEqual((out["after"]["window_changed"], out["after"]["hwnd"]), (True, DIALOG))
        self.front, self.captured = APP, []
        self.react = lambda: setattr(self, "front", OTHER)
        out, _, _ = self.call(x=1, y=1, observe_after="auto")
        self.assertEqual((out["after"]["in_front"]["hwnd"], out["after"]["hwnd"]), (OTHER, APP))
        self.assertNotIn(OTHER, self.captured)

    def test_another_app_in_the_same_process_is_not_shown(self):
        self.open.add(DIALOG)
        self.frames[DIALOG] = picture((5, 5, 60, 60))
        self.apps = {APP: "shell:taskbar", DIALOG: "shell:explorer"}
        self.react = lambda: setattr(self, "front", DIALOG)
        out, _, _ = self.call(x=1, y=1, observe_after="screenshot")
        self.assertEqual((out["after"]["in_front"]["hwnd"], "window_changed" in out["after"]), (DIALOG, False))
        self.assertNotIn(DIALOG, self.captured)

    def test_closing_the_window_and_the_own_chat(self):
        self.react = lambda: (self.open.discard(APP), setattr(self, "front", OTHER))
        out, images, _ = self.call(x=1, y=1, observe_after="screenshot")
        self.assertTrue(out["after"]["window_closed"])
        self.assertEqual((images, OTHER in self.captured), ([], False))
        self.front, self.captured, self.react = CHAT, [], lambda: None
        out, images, _ = self.call(x=1, y=1, observe_after="screenshot")
        self.assertEqual((out["after"]["error"], images, self.captured), ("permission_denied", [], []))

    def test_controls_instead_of_a_picture_where_there_are_any(self):
        self.states = [("Name", ""), ("Save", ""), ("Cancel", "")]
        self.react = lambda: self.states.append(("Saved", ""))
        out, images, _ = self.call("type_text", text="a", expected_hwnd=APP, observe_after="auto")
        self.assertEqual([c["name"] for c in out["after"]["changed_controls"]], ["Saved"])
        self.assertEqual((images, self.captured), ([], []))

    def test_auto_shows_a_canvas_and_the_light_default_does_not(self):
        out, images, _ = self.call("type_text", text="a", expected_hwnd=APP, observe_after="auto")
        self.assertEqual((len(images), out["after"]["changed"]), (1, False))
        _, images, _ = self.call("type_text", text="a", expected_hwnd=APP, _host={"observe": "light"})
        self.assertEqual(images, [])
        _, images, _ = self.call(x=1, y=1, _host={"observe": "light"})
        self.assertEqual(len(images), 1)
        out, _, _ = self.call(x=1, y=1, observe_after="none", _host={"observe": "light"})
        self.assertNotIn("after", out)

    def test_the_same_picture_is_not_sent_twice_to_a_run_and_never_to_another(self):
        host = {"observe": "auto", "run": "a"}
        first, images, _ = self.call(x=1, y=1, _host=host)
        self.assertEqual(len(images), 1)
        again, images, _ = self.call(x=1, y=1, _host=host)
        self.assertEqual((images, again["after"]["same_as"]), ([], first["after"]["capture_id"]))
        self.assertEqual(wb.capture_point(again["after"]["capture_id"], 0, 0)[2], APP)
        self.assertEqual(len(self.call(x=1, y=1, _host={**host, "run": "b"})[1]), 1)
        self.assertEqual(len(self.call(x=1, y=1, _host=host)[1]), 1)
        observe.forget_shown()
        self.assertEqual(len(self.call(x=1, y=1, _host=host)[1]), 1)

    def test_host_options_are_checked_and_timing_adds_up(self):
        for bad in ({"allow": []}, {"max_pixels": "9"}, {"observe": "x"}, {"timing": 1}, "x"):
            self.assertTrue(self.call(x=1, y=1, _host=bad)[2], bad)
        self.assertEqual(self.sent, [])
        out, _, _ = self.call(x=1, y=1, observe_after="auto", _host={"timing": True})
        t = out["_timing"]
        self.assertEqual(set(t), {"before", "action", "settle", "compare", "encode", "server"})
        self.assertAlmostEqual(sum(v for k, v in t.items() if k != "server"), t["server"], delta=3)


class Encoding(unittest.TestCase):
    def test_the_area_is_limited_for_every_shape(self):
        for size in ((2560, 1440), (1080, 1920), (1600, 1200), (3840, 1080)):
            img, _ = wb._encode(Image.new("RGB", size), {"left": 0, "top": 0, "width": size[0], "height": size[1]}, 2560, 75, None, wb.DEFAULT_MAX_PIXELS)
            self.assertLessEqual(img.width * img.height, wb.DEFAULT_MAX_PIXELS * 1.01)
            self.assertGreater(img.width * img.height, wb.DEFAULT_MAX_PIXELS * 0.98)
            self.assertAlmostEqual(img.width / img.height, size[0] / size[1], delta=0.01)
        small, _ = wb._encode(Image.new("RGB", (300, 200)), {}, 2560, 75, None, wb.DEFAULT_MAX_PIXELS)
        self.assertEqual(small.size, (300, 200))


class Worker(unittest.TestCase):
    """The capture thread, without Windows Graphics Capture."""

    def setUp(self) -> None:
        self.devices: list[mock.Mock] = []

        def device():
            self.devices.append(mock.Mock())
            return self.devices[-1]

        runtime = pytypes.SimpleNamespace(ApartmentType=mock.Mock(), init_apartment=mock.Mock(), uninit_apartment=mock.Mock())
        for p in (
            mock.patch.object(capture, "D3DDevice", device), mock.patch.object(capture, "_worker", None), mock.patch.object(capture, "IDLE_S", 0.15),
            mock.patch.object(capture, "WORKER_TIMEOUT_S", 0.1), mock.patch.dict("sys.modules", {"winrt.runtime": runtime}),
        ):  # fmt: skip
            p.start()
            self.addCleanup(p.stop)

    def test_one_device_serves_all_and_is_gone_when_idle(self):
        for _ in range(3):
            capture._on_worker(lambda w: w.the_device())
        self.assertEqual(len(self.devices), 1)
        worker = capture._worker
        worker.thread.join(2)
        self.assertFalse(worker.thread.is_alive())
        self.devices[0].close.assert_called_once()
        capture._on_worker(lambda w: w.the_device())
        self.assertEqual(len(self.devices), 2)

    def test_a_failure_replaces_the_device_and_a_hang_the_thread(self):
        def fail(w):
            w.the_device()
            raise OSError("device removed")

        with self.assertRaises(capture.CaptureFailed):
            capture._on_worker(fail)
        self.devices[0].close.assert_called_once()
        gate = threading.Event()
        with self.assertRaisesRegex(capture.CaptureFailed, "timed out"):
            capture._on_worker(lambda _w: gate.wait(5))
        self.assertEqual(capture._on_worker(lambda _w: 1), 1)
        gate.set()


if __name__ == "__main__":
    unittest.main()
