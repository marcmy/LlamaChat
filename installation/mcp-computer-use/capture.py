"""Window-specific capture: Windows Graphics Capture first, PrintWindow second.

No window is being captured between calls. The Direct3D device is kept for a few seconds, because making one takes
longer than the capture itself. A failed window capture is reported as a failure;
it only falls back to desktop pixels when no other window covers the target.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import queue
import sys
import threading
import time
from typing import Any

from cu_errors import ToolError
from uia_driver import COM_IMPORT_LOCK
import winapi as wa

FRAME_TIMEOUT_S = 1.5
WORKER_TIMEOUT_S = 6.0
MAX_STUCK = 2
IDLE_S = 10.0  # then the Direct3D device and its thread are gone too

_stuck: list[threading.Thread] = []


class CaptureFailed(RuntimeError):
    """One capture method did not produce a usable image."""


def _bounded(fn: Any, timeout: float, name: str) -> Any:
    """Run fn on its own thread, so an unresponsive app cannot block the server."""
    _stuck[:] = [t for t in _stuck if t.is_alive()]
    if len(_stuck) >= MAX_STUCK:
        raise CaptureFailed("earlier captures are still blocked by an unresponsive app")
    box: dict[str, Any] = {}

    def body() -> None:
        try:
            box["ok"] = fn()
        except BaseException as exc:
            box["err"] = exc

    t = threading.Thread(target=body, name=name, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        _stuck.append(t)
        raise CaptureFailed(f"{name} timed out")
    if "err" in box:
        exc = box["err"]
        raise exc if isinstance(exc, CaptureFailed) else CaptureFailed(f"{type(exc).__name__}: {exc}")
    return box["ok"]


# ---------------------------------------------------------------------------
# Windows Graphics Capture
# ---------------------------------------------------------------------------


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]


_IID_IDXGIDEVICE = _GUID(0x54EC77FA, 0x1377, 0x44E6, (ctypes.c_ubyte * 8)(0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C))


def _vcall(ptr: Any, index: int, restype: Any, *argtypes: Any) -> Any:
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])


def _release(ptr: Any) -> None:
    if ptr:
        _vcall(ptr, 2, ctypes.c_ulong)(ptr)


class D3DDevice:
    """Direct3D 11 device exposed to WinRT."""

    def __init__(self) -> None:
        from winrt.windows.graphics.directx.direct3d11.interop import create_direct3d11_device_from_dxgi_device

        self.native = ctypes.c_void_p()
        create = ctypes.WinDLL("d3d11").D3D11CreateDevice
        create.restype = ctypes.c_long
        create.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]  # fmt: skip
        for driver in (1, 5):  # hardware, then the software rasterizer
            hr = create(None, driver, None, 0x20, None, 0, 7, ctypes.byref(self.native), None, None)
            if hr >= 0:
                break
        else:
            raise CaptureFailed(f"Direct3D device creation failed ({hr & 0xFFFFFFFF:#x})")
        dxgi = ctypes.c_void_p()
        hr = _vcall(self.native, 0, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(
            self.native, ctypes.byref(_IID_IDXGIDEVICE), ctypes.byref(dxgi)
        )
        if hr < 0:
            _release(self.native)
            raise CaptureFailed("Direct3D device has no DXGI interface")
        try:
            self.winrt = create_direct3d11_device_from_dxgi_device(dxgi.value)
        finally:
            _release(dxgi)

    def close(self) -> None:
        try:
            self.winrt.close()
        except Exception:
            pass
        self.winrt = None
        _release(self.native)
        self.native = None


def surface_to_image(surface: Any) -> Any:
    from PIL import Image
    from winrt.windows.graphics.imaging import SoftwareBitmap

    bmp = SoftwareBitmap.create_copy_from_surface_async(surface).get()
    try:
        w, h = bmp.pixel_width, bmp.pixel_height
        raw = bytearray(w * h * 4)
        bmp.copy_to_buffer(raw)
    finally:
        bmp.close()
    return Image.frombuffer("RGB", (w, h), raw, "raw", "BGRX", 0, 1)


class _Session:
    """Windows Graphics Capture of one window. Lives on the worker thread."""

    def __init__(self, device: D3DDevice, make_item: Any, cursor: bool) -> None:
        from winrt.windows.graphics.capture import Direct3D11CaptureFramePool
        from winrt.windows.graphics.directx import DirectXPixelFormat

        self.device, self.format = device, DirectXPixelFormat.B8_G8_R8_A8_UINT_NORMALIZED
        self.pool = self.session = self.last = None
        self.item = make_item()
        self.size = (self.item.size.width, self.item.size.height)
        if min(self.size) <= 0:
            raise CaptureFailed("the window has no capturable surface")
        self.pool = Direct3D11CaptureFramePool.create_free_threaded(device.winrt, self.format, 2, self.item.size)
        try:
            self.session = self.pool.create_capture_session(self.item)
            for attr, val in (("is_cursor_capture_enabled", cursor), ("is_border_required", False)):
                try:
                    setattr(self.session, attr, val)
                except Exception:
                    pass  # older Windows builds lack the property
            self.session.start_capture()
        except BaseException:
            self.close()
            raise

    def grab(self) -> Any:
        """The window as it is now. Windows sends a frame per change, so no new one means the last still holds."""
        end = time.monotonic() + FRAME_TIMEOUT_S
        while True:
            newest = None
            while (frame := self.pool.try_get_next_frame()) is not None:
                if newest is not None:
                    newest.close()
                newest = frame
            if newest is not None:
                try:
                    size = newest.content_size
                    if (size.width, size.height) != self.size and min(size.width, size.height) > 0:
                        # resized: this frame was cut to the old size, so wait for one of the new
                        self.size, self.last = (size.width, size.height), None
                        self.pool.recreate(self.device.winrt, self.format, 2, size)
                        continue
                    img = surface_to_image(newest.surface)
                    self.last = img.crop((0, 0, min(img.width, size.width), min(img.height, size.height)))
                finally:
                    newest.close()
            if self.last is not None:
                return self.last
            if time.monotonic() > end:
                raise CaptureFailed("the window delivered no frame")
            time.sleep(0.004)

    def close(self) -> None:
        for obj in (self.session, self.pool):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self.session = self.pool = self.item = self.last = None


class _Worker:
    """The one thread that owns the Direct3D device. It ends by itself when idle."""

    def __init__(self) -> None:
        self.jobs: queue.SimpleQueue[tuple[Any, dict[str, Any], threading.Event]] = queue.SimpleQueue()
        self.device: D3DDevice | None = None
        self.alive = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name="Windows Graphics Capture", daemon=True)
        self.thread.start()

    def submit(self, fn: Any) -> tuple[dict[str, Any], threading.Event] | None:
        box: dict[str, Any] = {}
        done = threading.Event()
        with self.lock:
            if not self.alive:
                return None
            self.jobs.put((fn, box, done))
        return box, done

    def the_device(self) -> D3DDevice:
        if self.device is None:
            self.device = D3DDevice()
        return self.device

    def drop_device(self) -> None:
        if self.device is not None:
            self.device.close()
            self.device = None

    def _run(self) -> None:
        from winrt.runtime import ApartmentType, init_apartment, uninit_apartment

        init_apartment(ApartmentType.MULTI_THREADED)
        try:
            while True:
                try:
                    fn, box, done = self.jobs.get(timeout=IDLE_S)
                except queue.Empty:
                    with self.lock:
                        if self.jobs.empty():
                            self.alive = False
                            return
                    continue
                try:
                    box["ok"] = fn(self)
                except BaseException as exc:
                    box["err"] = exc
                    self.drop_device()  # a lost device would fail every later capture as well
                done.set()
                del fn, box, done
                if not self.alive:
                    return
        finally:
            self.alive = False
            self.drop_device()
            uninit_apartment()


_worker: _Worker | None = None
_worker_lock = threading.Lock()


def _on_worker(fn: Any) -> Any:
    global _worker
    with _worker_lock:
        _stuck[:] = [t for t in _stuck if t.is_alive()]
        if len(_stuck) >= MAX_STUCK:
            raise CaptureFailed("earlier captures are still blocked by an unresponsive app")
        job = _worker.submit(fn) if _worker else None
        if job is None:
            _worker = _Worker()
            job = _worker.submit(fn)
        worker = _worker
    assert job is not None
    box, done = job
    if not done.wait(WORKER_TIMEOUT_S):
        with _worker_lock:
            worker.alive = False
            if _worker is worker:
                _worker = None
                _stuck.append(worker.thread)
        raise CaptureFailed("Windows Graphics Capture timed out")
    if "err" in box:
        exc = box["err"]
        raise exc if isinstance(exc, CaptureFailed) else CaptureFailed(f"{type(exc).__name__}: {exc}")
    return box["ok"]


class Burst:
    """Several pictures of one window in a row, over one capture session. Close it when done."""

    def __init__(self, item_factory: Any = None) -> None:
        self.hwnd = 0
        self.session: _Session | None = None
        self.owner: _Worker | None = None
        self.item_factory = item_factory

    def grab(self, hwnd: int, cursor: bool = False) -> Any:
        make_item = self.item_factory or _item_maker(hwnd)

        def work(worker: _Worker) -> Any:
            from winrt.windows.graphics.capture import GraphicsCaptureSession

            if self.session is None or self.hwnd != hwnd or self.owner is not worker:
                self._end()
                if not GraphicsCaptureSession.is_supported():
                    raise CaptureFailed("Windows Graphics Capture is not supported here")
                self.session, self.hwnd, self.owner = _Session(worker.the_device(), make_item, cursor), hwnd, worker
            try:
                return self.session.grab()
            except BaseException:
                self._end()
                raise

        return _on_worker(work)

    def _end(self) -> None:
        session, self.session = self.session, None
        if session is not None:
            session.close()

    def close(self) -> None:
        if self.session is not None:
            try:
                _on_worker(lambda _worker: self._end())
            except CaptureFailed:
                pass


def _item_maker(hwnd: int) -> Any:
    try:
        with COM_IMPORT_LOCK:
            sys.coinit_flags = 0  # type: ignore[attr-defined]
            import winrt.windows.foundation  # noqa: F401
            import winrt.windows.graphics  # noqa: F401
            import winrt.windows.graphics.directx  # noqa: F401
            from winrt.windows.graphics.capture.interop import create_for_window
    except ImportError as exc:
        raise CaptureFailed(f"Windows Graphics Capture packages are missing ({exc.name})") from exc
    return lambda: create_for_window(hwnd)


def grab_wgc(hwnd: int, cursor: bool, item_factory: Any = None) -> Any:
    burst = Burst(item_factory)
    try:
        return burst.grab(hwnd, cursor)
    finally:
        burst.close()


# ---------------------------------------------------------------------------
# PrintWindow
# ---------------------------------------------------------------------------


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]  # fmt: skip


def grab_printwindow(hwnd: int) -> Any:
    """Ask the window to draw itself, then crop the invisible resize border."""
    from PIL import Image

    if wa.is_hung(hwnd):
        raise CaptureFailed("the window is not responding")
    user32, gdi32 = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
    user32.GetDC.restype = wintypes.HDC
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
    ]  # fmt: skip
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]

    outer = wa.window_rect(hwnd)
    w, h = outer["width"], outer["height"]
    if w <= 0 or h <= 0:
        raise CaptureFailed("the window has no size")

    def work() -> Any:
        screen = user32.GetDC(None)
        dc = gdi32.CreateCompatibleDC(screen)
        hdr = _BITMAPINFOHEADER(ctypes.sizeof(_BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        bits = ctypes.c_void_p()
        bmp = gdi32.CreateDIBSection(dc, ctypes.byref(hdr), 0, ctypes.byref(bits), None, 0)
        try:
            if not bmp or not bits:
                raise CaptureFailed("no memory for the image")
            old = gdi32.SelectObject(dc, bmp)
            ok = user32.PrintWindow(hwnd, dc, 2)  # PW_RENDERFULLCONTENT
            gdi32.GdiFlush()
            data = ctypes.string_at(bits, w * h * 4)
            gdi32.SelectObject(dc, old)
            if not ok:
                raise CaptureFailed("PrintWindow was refused")
            return Image.frombuffer("RGB", (w, h), data, "raw", "BGRX", 0, 1)
        finally:
            if bmp:
                gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(dc)
            user32.ReleaseDC(None, screen)

    img = _bounded(work, 4.0, "PrintWindow")
    frame = wa.frame_bounds(hwnd)
    dx, dy = frame["left"] - outer["left"], frame["top"] - outer["top"]
    if 0 <= dx < w and 0 <= dy < h:
        img = img.crop((dx, dy, min(w, dx + frame["width"]), min(h, dy + frame["height"])))
    return img


# ---------------------------------------------------------------------------
# Window capture policy
# ---------------------------------------------------------------------------


def is_blank(img: Any) -> bool:
    """True for a uniform black image, which is how blocked surfaces come back."""
    lo_hi = img.convert("RGB").resize((64, 64)).getextrema()
    return all(hi <= 4 for _, hi in lo_hi)


def is_flat(img: Any, hwnd: int) -> bool:
    """True when the client area is one single colour.

    PrintWindow reports success but returns an unpainted client area for some
    hardware-rendered windows, so a flat result is not trusted.
    """
    frame, client = wa.frame_bounds(hwnd), wa.client_bounds(hwnd)
    x, y = client["left"] - frame["left"], client["top"] - frame["top"]
    area = img.crop((max(0, x) + 2, max(0, y) + 2, min(img.width, x + client["width"]) - 2, min(img.height, y + client["height"]) - 2))
    if area.width < 8 or area.height < 8:
        return False
    return all(lo == hi for lo, hi in area.getextrema())


def covering_windows(hwnd: int) -> bool:
    """True when any visible window above hwnd overlaps it."""
    t = wa.frame_bounds(hwnd)
    above, hops = wa.window_above(hwnd), 0
    while above and hops < 2000:
        if wa.is_visible(above) and not wa.is_cloaked(above) and not wa.is_minimized(above):
            b = wa.frame_bounds(above)
            if (
                b["left"] < t["left"] + t["width"]
                and t["left"] < b["left"] + b["width"]
                and b["top"] < t["top"] + t["height"]
                and t["top"] < b["top"] + b["height"]
            ):
                return True
        above, hops = wa.window_above(above), hops + 1
    return False


def _grab_desktop(bounds: dict[str, int]) -> Any:
    import mss
    from PIL import Image

    with mss.mss() as sct:
        shot = sct.grab(bounds)
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def capture_window(hwnd: int, *, method: str = "auto", cursor: bool = False, burst: Burst | None = None) -> tuple[Any, dict[str, Any]]:
    """Return (image, details). The image covers details['source_bounds_px'] exactly."""
    if method not in ("auto", "wgc", "printwindow", "desktop"):
        raise ToolError("invalid_argument", f"Unknown capture method {method!r}.")
    if not wa.is_window(hwnd):
        raise ToolError("window_unavailable", f"Window {hwnd} no longer exists.")
    if wa.is_minimized(hwnd):
        raise ToolError("window_unavailable", "The window is minimized, so it has no current image.", reason="minimized",
                        next_step="Read it with computer_ui_tree, or restore it with computer_focus_window if the user allows that.")  # fmt: skip
    if not wa.is_visible(hwnd) or wa.is_cloaked(hwnd):
        raise ToolError("window_unavailable", "The window is hidden or on another virtual desktop.", reason="hidden")
    if wa.display_affinity(hwnd):
        raise ToolError("capture_unsupported", "The app protects this window from capture.", reason="protected")

    fg = wa.foreground()
    covered = covering_windows(hwnd)
    order = {"auto": ["wgc", "printwindow", "desktop"]}.get(method, [method])
    failures: list[str] = []
    for how in order:
        before = wa.frame_bounds(hwnd)
        try:
            if how == "wgc":
                img = burst.grab(hwnd, cursor) if burst else grab_wgc(hwnd, cursor)
            elif how == "printwindow":
                img = grab_printwindow(hwnd)
            else:
                # Desktop pixels are acceptable only while nothing covers the window.
                if covering_windows(hwnd):
                    raise CaptureFailed("another window covers it, so desktop pixels would show other apps")
                try:
                    img = _grab_desktop(before)
                except Exception as exc:
                    raise CaptureFailed(f"{type(exc).__name__}: {exc}") from exc
                if covering_windows(hwnd):
                    raise CaptureFailed("another window appeared over it during capture")
            if is_blank(img):
                raise CaptureFailed("the result was completely black")
            if how == "printwindow" and is_flat(img, hwnd):
                raise CaptureFailed("the app returned an unpainted window")
        except CaptureFailed as exc:
            failures.append(f"{how}: {exc}")
            continue
        if not wa.is_window(hwnd):
            raise ToolError("window_unavailable", "The window closed during capture.")
        after = wa.frame_bounds(hwnd)
        if after != before or abs(img.width - after["width"]) > 2 or abs(img.height - after["height"]) > 2:
            if (after["width"], after["height"]) != (before["width"], before["height"]) or after == before:
                failures.append(f"{how}: the window was resized during capture")
                continue
        info: dict[str, Any] = {
            "requested_method": method,
            "method": how,
            "source_bounds_px": after,
            "occluded": covered,
            "activated": wa.foreground() != fg and wa.foreground() == hwnd,
        }
        if failures:
            info["fallback_reason"] = "; ".join(failures)
        return img, info
    raise ToolError("capture_unsupported", "No usable image of this window. " + "; ".join(failures), occluded=covered)
