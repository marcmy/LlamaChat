"""One look after an action, so acting and checking take one call instead of two.

The action is done and its result is kept before anything here runs. Whatever goes wrong while looking is reported
beside that result. Nothing in this module sends input.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import capture
import win32_backend as wb
import winapi as wa

MODES = ("none", "auto", "accessibility", "screenshot")
# Only the host can ask for this one: like auto, but a picture is added only when the action itself aimed at a picture.
LIGHT = "light"

SAMPLE_S = 0.06
QUIET_SAMPLES = 2  # this many comparisons in a row without a difference end the wait
FIRST_CHANGE_S = 0.4  # an app that has not reacted by then is taken to have done nothing
SETTLE_S = 1.6
# A caret, a spinner or a clock must not hold up the answer: a small part that never rests is left out of the wait.
RESTLESS_SHARE = 0.02
TILE = 16
NOISE = 6  # out of 255, per colour channel: captures of an unchanged window are identical
MAX_AREAS = 4
MIN_CONTROLS = 3  # fewer than this and the window is a canvas as far as UI Automation can tell
MAX_CONTROLS = 40
SHOWN_FOR_S = 110.0  # shorter than CAPTURE_MAX_AGE_S


class Stopwatch:
    """Milliseconds per stage, on the monotonic clock. Stages do not overlap."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}
        self._start = self._last = time.perf_counter()

    def lap(self, stage: str) -> None:
        now = time.perf_counter()
        self.ms[stage] = self.ms.get(stage, 0.0) + (now - self._last) * 1000
        self._last = now

    def done(self) -> dict[str, float]:
        out = {k: round(v, 1) for k, v in self.ms.items()}
        out["server"] = round((time.perf_counter() - self._start) * 1000, 1)
        return out


# ---------------------------------------------------------------------------
# Comparing two pictures of the same window
# ---------------------------------------------------------------------------


def _mask(a: Any, b: Any) -> Any:
    from PIL import ImageChops

    r, g, bl = ImageChops.difference(a, b).split()
    worst = ImageChops.lighter(ImageChops.lighter(r, g), bl)
    return worst.point([255 if v > NOISE else 0 for v in range(256)])


def _tiles(mask: Any) -> tuple[int, int, set[int]]:
    # reduce() averages, and one pixel in a full tile still rounds to 1
    small = mask.reduce(TILE)
    return small.width, small.height, {i for i, v in enumerate(small.tobytes()) if v}


def changed_areas(a: Any, b: Any) -> list[tuple[int, int, int, int]] | None:
    """Pixel boxes (left, top, right, bottom) that differ, largest first. None when the sizes differ."""
    if a.size != b.size:
        return None
    mask = _mask(a, b)
    if mask.getbbox() is None:
        return []
    cols, _rows, left = _tiles(mask)
    boxes = []
    while left:
        todo, group = [left.pop()], []
        while todo:
            t = todo.pop()
            group.append(t)
            x = t % cols
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    n = t + dy * cols + dx
                    if n in left and 0 <= x + dx < cols:
                        left.discard(n)
                        todo.append(n)
        xs, ys = [t % cols for t in group], [t // cols for t in group]
        coarse = (min(xs) * TILE, min(ys) * TILE, min(mask.width, (max(xs) + 1) * TILE), min(mask.height, (max(ys) + 1) * TILE))
        inner = mask.crop(coarse).getbbox()
        if inner:
            boxes.append((coarse[0] + inner[0], coarse[1] + inner[1], coarse[0] + inner[2], coarse[1] + inner[3]))
    return sorted(boxes, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)


def _norm_areas(boxes: list[tuple[int, int, int, int]], size: tuple[int, int]) -> list[list[int]]:
    w, h = size
    return [
        [int(x1 * 1000 / w), int(y1 * 1000 / h), max(1, round((x2 - x1) * 1000 / w)), max(1, round((y2 - y1) * 1000 / h))]
        for x1, y1, x2, y2 in boxes[:MAX_AREAS]
    ]


def settle(grab: Any, before: Any, *, limit: float = SETTLE_S, first_change: float = FIRST_CHANGE_S) -> tuple[Any, bool]:
    """Take pictures until the window rests. Returns the last picture and whether it came to rest.

    Takes about 0.2 s after a quick reaction and never more than the limit plus one picture.
    """
    start = time.monotonic()
    last, quiet, moved, recent = None, 0, False, []  # type: ignore[var-annotated]
    while True:
        time.sleep(SAMPLE_S)
        now = grab()
        spent = time.monotonic() - start
        if not moved:
            moved = before is None or now.size != before.size or _mask(now, before).getbbox() is not None
        if last is not None:
            if now.size != last.size:
                quiet, recent = 0, []
            else:
                cols, rows, tiles = _tiles(_mask(now, last))
                # restless: a small area that differed in both of the last two comparisons as well
                known = set.intersection(*recent) if len(recent) == 2 else set()
                near = {t + dy * cols + dx for t in known for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
                rest = tiles if len(tiles) > RESTLESS_SHARE * cols * rows else tiles - near
                quiet = quiet + 1 if not rest else 0
                recent = [*recent[-1:], tiles]
        last = now
        if quiet >= QUIET_SAMPLES and (moved or spent >= first_change):
            return now, True
        if spent >= limit:
            return now, False


# ---------------------------------------------------------------------------
# What the model of a run was last shown
# ---------------------------------------------------------------------------

_shown_lock = threading.Lock()
_shown: dict[str, Any] = {}
_shown_timer: threading.Timer | None = None


def remember_shown(run: str | None, hwnd: int, img: Any, capture_id: str) -> None:
    """Keep the latest picture given to this run, in memory and for two minutes at most."""
    global _shown_timer
    with _shown_lock:
        _shown.clear()
        if _shown_timer:
            _shown_timer.cancel()
            _shown_timer = None
        if run:
            _shown.update(run=run, hwnd=hwnd, img=img, id=capture_id, at=time.monotonic())
            _shown_timer = threading.Timer(SHOWN_FOR_S, forget_shown)
            _shown_timer.daemon = True
            _shown_timer.start()


def forget_shown() -> None:
    with _shown_lock:
        _shown.clear()


def _same_as_shown(run: str | None, hwnd: int, img: Any) -> str | None:
    with _shown_lock:
        seen = dict(_shown)
    if not run or seen.get("run") != run or seen.get("hwnd") != hwnd or time.monotonic() - seen["at"] > SHOWN_FOR_S:
        return None
    return seen["id"] if changed_areas(seen["img"], img) == [] else None


# ---------------------------------------------------------------------------
# The look
# ---------------------------------------------------------------------------


SHARED_HOSTS = {"explorer", "applicationframehost"}


class Observer:
    """Created before the action, asked for the result after it."""

    def __init__(self, mode: str, hwnd: int | None, *, visual: bool, clock: Stopwatch, host: dict[str, Any] | None = None) -> None:
        self.mode, self.hwnd, self.visual, self.clock, self.host = mode, hwnd, visual, clock, host or {}
        self.outline: dict[str, Any] | None = None
        self.before: Any = None
        self.burst: capture.Burst | None = None
        self.pid = 0
        if not hwnd or mode == "none":
            return
        self.pid = wa.window_pid(hwnd)
        try:
            if wb.is_own_chat(wa.identity(hwnd)):
                return
            wants_controls = mode == "accessibility" or (mode in ("auto", LIGHT) and not visual)
            if wants_controls:
                self.outline = self._tree(hwnd)
            if not wants_controls or (mode == "auto" and not self._structured(self.outline)):
                self.burst = capture.Burst()
                self.before = self._grab(hwnd)
        except Exception:
            pass  # without a picture from before, the result says what is there but not what changed
        clock.lap("before")

    def close(self) -> None:
        if self.burst:
            self.burst.close()

    def _grab(self, hwnd: int) -> Any:
        return capture.capture_window(hwnd, burst=self.burst)[0]

    @staticmethod
    def _tree(hwnd: int, against: list[Any] | None = None) -> dict[str, Any]:
        import uia

        return uia.service.outline(hwnd, max_elements=120, against=against, budget_s=1.5)

    @staticmethod
    def _structured(tree: dict[str, Any] | None) -> bool:
        return bool(tree) and len(tree["states"]) >= MIN_CONTROLS

    def _same_app(self, front: int) -> bool:
        """Explorer and the frame host run windows of different apps in one process, so the process alone says little."""
        import scope

        there = bool(self.hwnd and wa.is_window(self.hwnd))
        if not (there and wa.same_window_family(front, self.hwnd)) and not (self.pid and wa.window_pid(front) == self.pid):
            return False
        if not there:
            return Path(wa.identity(front)["process"]).stem.lower() not in SHARED_HOSTS
        try:
            return scope.window_app(front)["key"] == scope.window_app(self.hwnd)["key"]
        except Exception:
            return False

    def _target(self) -> tuple[int | None, dict[str, Any]]:
        """The window to look at now: the same one, or a dialog of the same app that came to the front."""
        front = wa.foreground()
        notes: dict[str, Any] = {}
        hwnd = self.hwnd
        if front and front != hwnd:
            if wa.is_visible(front) and not wa.is_minimized(front) and wa.title(front) and self._same_app(front):
                notes["window_changed"] = True
                hwnd = front
            elif not (hwnd and wa.is_window(hwnd) and wa.foreground() == hwnd):
                # another program's window: say which, never show it
                info = wa.identity(front)
                notes["in_front"] = {"hwnd": front, "title": wb._truncate(info["title"], 60), "process": info["process"]}
        if not hwnd or not wa.is_window(hwnd):
            notes["window_closed"] = True
            return None, notes
        return hwnd, notes

    def look(self, hwnd: int | None = None) -> tuple[dict[str, Any], str | None]:
        """(what is there now, JPEG as base64 or None). hwnd: the window the action itself reported."""
        if hwnd and not self.hwnd:
            self.hwnd, self.pid = hwnd, wa.window_pid(hwnd)
        try:
            target, notes = self._target()
            if target is None:
                return notes, None
            if wb.is_own_chat(wa.identity(target)):
                return {**notes, "error": "permission_denied", "message": "The chat window is not shown."}, None
            return self._look_at(target, notes)
        except Exception as exc:
            import server

            problem = server._describe_error(exc)
            return {
                "error": problem["error"], "message": problem.get("message", ""),
                "next": "The action itself was done. Do not repeat it. Look with computer_screenshot or computer_find_elements.",
            }, None  # fmt: skip
        finally:
            self.close()

    def _look_at(self, hwnd: int, notes: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        same_window = hwnd == self.hwnd
        if self.mode == "accessibility" or (self.mode in ("auto", LIGHT) and not self.visual):
            old = self.outline if same_window else None
            tree = self._wait_for_controls(hwnd, old["states"] if old else None)
            self.clock.lap("controls")
            if self.mode != "auto" or self._structured(tree):
                return {**notes, **self._controls(tree, old is not None)}, None
            if not self.burst:
                self.burst = capture.Burst()
        if self.mode == LIGHT and not self.visual:
            return notes, None
        return self._picture(hwnd, notes, self.before if same_window else None)

    def _wait_for_controls(self, hwnd: int, before: list[Any] | None) -> dict[str, Any]:
        """Read until the reaction shows and two reads agree, for about a second."""
        end = time.monotonic() + 1.2
        first = time.monotonic() + FIRST_CHANGE_S
        time.sleep(SAMPLE_S)
        tree = self._tree(hwnd, before)
        while time.monotonic() < end:
            time.sleep(0.1)
            again = self._tree(hwnd, before)
            rests, tree = again["states"] == tree["states"], again
            if rests and (before is None or tree["states"] != before or time.monotonic() > first):
                break
        return tree

    @staticmethod
    def _controls(tree: dict[str, Any], compared: bool) -> dict[str, Any]:
        out = {k: v for k, v in tree.items() if k not in ("states", "elements", "element_count", "changes_only", "truncated")}
        rows = []
        for item in tree["elements"][:MAX_CONTROLS]:
            rows.append({k: v for k, v in item.items() if k not in ("center_norm", "hwnd")})
        out["changed_controls" if compared else "controls"] = rows
        if len(tree["elements"]) > MAX_CONTROLS or tree.get("truncated"):
            out["more"] = True
        if compared and not rows and not tree.get("removed"):
            out["next"] = "No control changed. If a change was expected: it may have missed, or the app does not allow it here, like an illegal move in a game. Check the target and the rules; do not retry the same thing with other input methods."
        return out

    def _picture(self, hwnd: int, notes: dict[str, Any], before: Any) -> tuple[dict[str, Any], str | None]:
        info: dict[str, Any] = {}

        def grab() -> Any:
            img, details = capture.capture_window(hwnd, burst=self.burst)
            info.update(details)
            return img

        precise = bool(self.host.get("precise"))
        img, rested = settle(grab, before, limit=SETTLE_S * 2 if precise else SETTLE_S)
        self.clock.lap("settle")
        out = dict(notes)
        if not rested:
            out["still_changing"] = True
        areas = changed_areas(before, img) if before is not None else None
        if areas is not None:
            out["changed"] = bool(areas)
            if areas:
                out["changed_areas"] = _norm_areas(areas, img.size)
        self.clock.lap("compare")
        run = self.host.get("run")
        seen = None if precise else _same_as_shown(run, hwnd, img)
        meta, jpeg = wb.window_picture(wb._describe_window(hwnd), img, info, max_pixels=self.host.get("max_pixels"),
                                       quality=self.host.get("quality"), encode=seen is None, clock=self.clock)  # fmt: skip
        out.update(meta)
        if areas == []:
            out["next"] = "Nothing visible changed. It may have missed, or the app does not allow it here, like an illegal move in a game. Check the target and the rules; do not retry the same thing with other input methods."
        if seen:
            # compared with a picture taken just now, so the new id is as good as a new screenshot
            out["same_as"] = seen
            out["note"] = f"Checked now: the window looks exactly like capture {seen}, so no new image is attached."
        else:
            remember_shown(run, hwnd, img, out["capture_id"])
        return out, jpeg
