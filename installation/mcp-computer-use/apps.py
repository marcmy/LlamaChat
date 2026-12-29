"""Find installed or running applications and launch them safely.

Only entries discovered here can be launched. The caller never supplies a path, a
command line or arguments, and nothing is ever started with elevation.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import threading
import time
from typing import Any, Callable

from cu_errors import ToolError
from uia_driver import COM_IMPORT_LOCK
import win32_backend as wb
import winapi as wa

CACHE_TTL_S = 300.0
CONFIG_PATH = Path(os.environ.get("COMPUTER_APPS_CONFIG") or Path(__file__).with_name("computer-apps.json"))

_PACKAGED = re.compile(r"^[\w.\-]+_[a-z0-9]{13}![\w.\-]+$")
_NOISE = re.compile(
    r"\b(uninstall|uninstaller|deinstall\w*|remove|readme|read me|release notes|changelog|license|help|manual|documentation"
    r"|website|web site|homepage|report a? ?(bug|problem)|faq|support)\b",
    re.I,
)
# Interpreters, shells and system tools that run commands. Matched on the file name and
# on the original file name stored in the executable, so a renamed copy is caught too.
_BLOCKED_EXE = re.compile(
    r"^(cmd|command|powershell(_ise)?|pwsh|wt|windowsterminal|openconsole|conhost|wsl(g|host)?|bash|sh|zsh|git-bash|git-cmd|mintty"
    r"|ubuntu.*|debian|kali|wscript|cscript|mshta|rundll32|regsvr32|regsvcs|regasm|msiexec|installutil|regedit|regedt32|reg|mmc"
    r"|python[\d.]*w?|pyw?|pythonw?[\d.]*|idle|node|deno|bun|ruby|rubyw|irb|perl|wperl|php|java|javaw|javaws|lua|tclsh|wish[\d.]*"
    r"|schtasks|at|sc|net1?|wmic|bitsadmin|certutil|forfiles|psexec(64)?|runas|hh|autohotkey.*|alacritty|wezterm(-gui)?|conemu.*|hyper|tabby|putty|kitty)$",
    re.I,
)
_BLOCKED_PACKAGE = re.compile(r"terminal|powershell|python|ubuntu|debian|kali|suse|fedora|linuxsubsystem|desktopappinstaller", re.I)
_UNTRUSTED_DIRS = re.compile(r"\\(downloads|temp|tmp|inetcache|temporary internet files|\$recycle\.bin)\\", re.I)
_INTERIM_TITLE = re.compile(r"\b(splash|loading|starting|updat(e|er|ing)|install(er|ing)|please wait|checking for)\b", re.I)
_BUILTIN_ALIASES = {
    "calc": "calculator",
    "file manager": "file explorer",
    "explorer": "file explorer",
    "windows explorer": "file explorer",
    "vscode": "visual studio code",
    "vs code": "visual studio code",
    "snip": "snipping tool",
    "windows settings": "settings",
    "ms paint": "paint",
    "text editor": "notepad",
}

_lock = threading.Lock()
_cache: tuple[float, list[dict[str, Any]], list[str]] | None = None


# ---------------------------------------------------------------------------
# COM on a dedicated STA thread
# ---------------------------------------------------------------------------


def _sta(fn: Callable[[], Any], timeout: float) -> Any:
    """Run shell COM work on its own apartment thread with a time limit."""
    box: dict[str, Any] = {}

    def body() -> None:
        with COM_IMPORT_LOCK:
            sys.coinit_flags = 2  # type: ignore[attr-defined]
            import pythoncom
        pythoncom.CoInitializeEx(2)
        try:
            box["ok"] = fn()
        except BaseException as exc:
            box["err"] = exc
        finally:
            pythoncom.CoUninitialize()

    t = threading.Thread(target=body, name="apps-shell", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise ToolError("operation_timeout", "Windows did not finish the application request in time.")
    if "err" in box:
        raise box["err"]
    return box["ok"]


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def _expand(path: str) -> str:
    return os.path.normpath(os.path.expandvars(path.strip().strip('"'))) if path else ""


def _msi_target(lnk: str) -> str:
    """Resolve an installer-advertised shortcut without triggering a repair."""
    try:
        msi = ctypes.WinDLL("msi")
        product, feature, component = (ctypes.create_unicode_buffer(n) for n in (39, 39, 39))
        if msi.MsiGetShortcutTargetW(lnk, product, feature, component) != 0:
            return ""
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        state = msi.MsiGetComponentPathW(product, component, buf, ctypes.byref(size))
        return buf.value if state == 3 else ""  # INSTALLSTATE_LOCAL
    except OSError:
        return ""


def _shortcuts() -> list[dict[str, Any]]:
    import pythoncom
    from win32com.shell import shell

    roots = [
        os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs"),
        os.path.expandvars(r"%ProgramData%\Microsoft\Windows\Start Menu\Programs"),
    ]
    out = []
    for root in roots:
        for folder, _dirs, files in os.walk(root):
            if os.path.relpath(folder, root).lower().startswith("startup"):
                continue
            for name in files:
                if not name.lower().endswith(".lnk"):
                    continue
                lnk = os.path.join(folder, name)
                try:
                    link = pythoncom.CoCreateInstance(shell.CLSID_ShellLink, None, 1, shell.IID_IShellLink)
                    link.QueryInterface(pythoncom.IID_IPersistFile).Load(lnk, 0)
                    target = _expand(link.GetPath(4)[0])  # SLGP_RAWPATH: never searches or prompts
                    if not target.lower().endswith(".exe") or "\\installer\\{" in target.lower():
                        target = _expand(_msi_target(lnk)) or target
                    flags = link.QueryInterface(shell.IID_IShellLinkDataList).GetFlags()
                    out.append(
                        {
                            "name": name[:-4],
                            "exe": target,
                            "args": link.GetArguments() or "",
                            "cwd": _expand(link.GetWorkingDirectory() or ""),
                            "runas": bool(flags & 0x2000),
                            "source": "start_menu",
                        }
                    )
                except Exception:
                    continue
    return out


def _apps_folder() -> list[tuple[str, str]]:
    """(display name, AppUserModelID) for everything Windows lists under All apps."""
    from win32com.shell import shell, shellcon

    pidl = shell.SHParseDisplayName("shell:AppsFolder", 0)[0]
    folder = shell.SHGetDesktopFolder().BindToObject(pidl, None, shell.IID_IShellFolder)
    out = []
    for item in folder.EnumObjects(0, shellcon.SHCONTF_NONFOLDERS):
        aumid = folder.GetDisplayNameOf(item, shellcon.SHGDN_FORPARSING | shellcon.SHGDN_INFOLDER)
        out.append((folder.GetDisplayNameOf(item, 0), aumid))
    return out


def _app_paths() -> list[dict[str, Any]]:
    import winreg

    out = []
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for base in (r"Software\Microsoft\Windows\CurrentVersion\App Paths", r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths"):
            try:
                key = winreg.OpenKey(hive, base)
            except OSError:
                continue
            with key:
                for i in range(winreg.QueryInfoKey(key)[0]):
                    try:
                        exe = _expand(winreg.QueryValue(key, winreg.EnumKey(key, i)) or "")
                    except OSError:
                        continue
                    if exe.lower().endswith(".exe"):
                        out.append({"name": _file_title(exe), "exe": exe, "args": "", "cwd": "", "runas": False, "source": "app_paths"})
    return out


def _load_config() -> dict[str, Any]:
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}


def _portable(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Executables inside folders the user listed. Nothing outside them is scanned."""
    out: list[dict[str, Any]] = []

    def add(name: str, exe: str) -> None:
        out.append({"name": name, "exe": exe, "args": "", "cwd": os.path.dirname(exe), "runas": False, "source": "portable"})

    for item in config.get("apps") or []:
        if isinstance(item, dict) and str(item.get("path", "")).lower().endswith(".exe"):
            exe = _expand(str(item["path"]))
            add(str(item.get("name") or _file_title(exe)), exe)
    for root in config.get("portable_dirs") or []:
        base = _expand(str(root))
        if len(Path(base).parts) < 2 or not os.path.isdir(base):
            continue  # a bare drive root would be a scan of the whole disk
        for folder, dirs, files in os.walk(base):
            if len(Path(folder).relative_to(base).parts) >= 2:
                dirs[:] = []
            for f in sorted(files):
                exe = os.path.join(folder, f)
                if f.lower().endswith(".exe") and len(out) < 300 and _pe_subsystem(exe) == 2:
                    add(_file_title(exe), exe)
    return out


# ---------------------------------------------------------------------------
# Executable checks
# ---------------------------------------------------------------------------


def _pe_subsystem(path: str) -> int:
    """2 = windowed, 3 = console, 0 = not a usable executable."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
            if head[:2] != b"MZ":
                return 0
            off = struct.unpack_from("<I", head, 0x3C)[0]
            fh.seek(off)
            pe = fh.read(96)
        return struct.unpack_from("<H", pe, 24 + 68)[0] if pe[:4] == b"PE\0\0" else 0
    except (OSError, struct.error):
        return 0


def _version_strings(path: str) -> dict[str, str]:
    import win32api

    try:
        lang, page = win32api.GetFileVersionInfo(path, r"\VarFileInfo\Translation")[0]
        base = rf"\StringFileInfo\{lang:04X}{page:04X}" + "\\"
        return {k: str(win32api.GetFileVersionInfo(path, base + k) or "").strip() for k in ("FileDescription", "OriginalFilename")}
    except Exception:
        return {}


def _file_title(exe: str) -> str:
    return _version_strings(exe).get("FileDescription") or Path(exe).stem


def launch_block_reason(app: dict[str, Any]) -> str | None:
    """Why this entry must not be started, or None when it may be."""
    if app["type"] == "running":
        return "only seen running; it has no installed-app entry"
    if app["type"] == "packaged":
        return "command shell or interpreter" if _BLOCKED_PACKAGE.search(app["aumid"].split("!")[0]) else None
    exe = app["exe"]
    if not exe.lower().endswith(".exe") or not re.match(r"^[A-Za-z]:\\", exe):
        return "not a local program file"
    if app.get("runas"):
        return "configured to run as administrator"
    if _BLOCKED_EXE.match(Path(exe).stem):
        return "command shell or interpreter"
    if _UNTRUSTED_DIRS.search(exe):
        return "located in a download or temporary folder"
    if not os.path.isfile(exe):
        return "the program file is missing"
    return None


def _deep_block_reason(app: dict[str, Any]) -> str | None:
    """Checks that read the file. Done right before launch, not for every listing."""
    reason = launch_block_reason(app)
    if reason or app["type"] == "packaged":
        return reason
    exe = os.path.realpath(app["exe"])
    # CU-006: block network shares including \\?\UNC\ extended syntax
    if exe.upper().startswith("\\\\?\\UNC\\") or (exe.startswith("\\\\") and not exe.startswith("\\\\?\\")):
        return "located on a network share"
    if _UNTRUSTED_DIRS.search(exe) or _BLOCKED_EXE.match(Path(exe).stem):
        return "resolves to a blocked program"
    cwd = str(app.get("cwd") or "").strip()
    if cwd and _UNTRUSTED_DIRS.search(cwd):
        return "working directory is in a download or temporary folder"
    original = Path(_version_strings(exe).get("OriginalFilename", "")).name
    if original and _BLOCKED_EXE.match(re.sub(r"\.(?:exe|mui|dll)$", "", original, flags=re.I)):
        return "command shell or interpreter"
    if _pe_subsystem(exe) != 2:
        return "a console program, not a desktop application"
    try:
        with open(exe + ":Zone.Identifier", encoding="utf-8", errors="replace") as fh:
            if re.search(r"ZoneId\s*=\s*[34]", fh.read(4096)):
                return "marked as downloaded from the internet"
    except OSError:
        pass
    return None


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w+#]+", " ", (text or "").casefold()).split())


def _same(path: str) -> str:
    return os.path.normcase(os.path.normpath(path)) if path else ""


def _app_id(name: str, key: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:28] or "app"
    return f"{slug}~{hashlib.sha1(key.encode('utf-8', 'replace')).hexdigest()[:6]}"


def _build() -> tuple[list[dict[str, Any]], list[str]]:
    apps: dict[str, dict[str, Any]] = {}
    problems: list[str] = []

    def source(label: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            problems.append(f"{label}: {type(exc).__name__}")
            return []

    folder = source("installed apps", _apps_folder)
    aumid_by_name = {_norm(n): a for n, a in folder if not _PACKAGED.match(a)}
    for name, aumid in folder:
        if _PACKAGED.match(aumid) and name and not name.startswith("ms-resource:"):
            key = aumid.lower()
            apps.setdefault(key, {"name": name, "type": "packaged", "aumid": aumid, "exe": "", "args": "", "source": "store", "id": _app_id(name, key)})

    store_names = {_norm(a["name"]) for a in apps.values()}

    config = source("computer-apps.json", _load_config) or {}
    explorer = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "explorer.exe")
    desktop = [
        *source("start menu", _shortcuts),
        *source("portable apps", lambda: _portable(config)),
        {"name": "File Explorer", "exe": explorer, "args": "", "cwd": "", "runas": False, "source": "system"},
        *source("app paths", _app_paths),
    ]
    by_exe: set[str] = set()
    for item in desktop:
        exe = item["exe"]
        if not exe.lower().endswith(".exe") or _NOISE.search(item["name"]) or re.match(r"unins\d*\.exe$", os.path.basename(exe), re.I):
            continue
        same_exe = _same(exe)
        # App Paths repeats Start menu programs and the redirectors of Store apps.
        if item["source"] == "app_paths" and (same_exe in by_exe or "\\windowsapps\\" in same_exe or _norm(item["name"]) in store_names):
            continue
        key = f"{same_exe}|{item['args'].strip().lower()}"
        if key in apps:
            continue
        by_exe.add(same_exe)
        apps[key] = {
            **item,
            "type": "portable" if item["source"] == "portable" else "desktop",
            "aumid": aumid_by_name.get(_norm(item["name"]), ""),
            "id": _app_id(item["name"], key),
        }
    aliases = {_norm(str(k)): _norm(str(v)) for k, v in (config.get("aliases") or {}).items()}
    result = sorted(apps.values(), key=lambda a: (_norm(a["name"]), a["type"], a["id"]))
    for app in result:
        n = _norm(app["name"])
        app["aliases"] = sorted(k for k, v in {**_BUILTIN_ALIASES, **aliases}.items() if v == n)
    return result, problems


def catalog(refresh: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    global _cache
    with _lock:
        if refresh or _cache is None or time.monotonic() - _cache[0] > CACHE_TTL_S:
            apps, problems = _sta(_build, 20.0)
            _cache = (time.monotonic(), apps, problems)
        return _cache[1], _cache[2]


# ---------------------------------------------------------------------------
# Running windows
# ---------------------------------------------------------------------------


def _process_aumid(pid: int) -> str:
    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.restype = wintypes.HANDLE
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.GetApplicationUserModelId.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.UINT), wintypes.LPWSTR]
    h = k.OpenProcess(0x1000, False, pid)
    if not h:
        return ""
    try:
        size = wintypes.UINT(256)
        buf = ctypes.create_unicode_buffer(256)
        return buf.value if k.GetApplicationUserModelId(h, ctypes.byref(size), buf) == 0 else ""
    finally:
        k.CloseHandle(h)


def _window_aumid(hwnd: int) -> str:
    from win32com.propsys import propsys, pscon

    try:
        store = propsys.SHGetPropertyStoreForWindow(hwnd, propsys.IID_IPropertyStore)
        return str(store.GetValue(pscon.PKEY_AppUserModel_ID).GetValue() or "")
    except Exception:
        return ""


def _is_app_window(hwnd: int) -> bool:
    if not wa.is_visible(hwnd) or wa.is_cloaked(hwnd) or wa.ex_style(hwnd) & wa.WS_EX_TOOLWINDOW:
        return False
    if wa.owner(hwnd) and wa.is_visible(wa.owner(hwnd)):
        return False
    rect = wa.window_rect(hwnd)
    return bool(wa.title(hwnd).strip()) and rect["width"] > 1 and rect["height"] > 1


def running_windows() -> list[dict[str, Any]]:
    """Top-level application windows in z-order, front first."""

    def work() -> list[dict[str, Any]]:
        out = []
        for hwnd in wa.top_level_windows():
            if not _is_app_window(hwnd):
                continue
            info = wa.identity(hwnd)
            if info["class"] in ("Progman", "WorkerW", "Shell_TrayWnd"):
                continue
            info["aumid"] = _window_aumid(hwnd) or _process_aumid(info["pid"])
            out.append(info)
        return out

    return _sta(work, 8.0)


def _belongs(app: dict[str, Any], win: dict[str, Any]) -> bool:
    if app["aumid"] and win["aumid"].lower() == app["aumid"].lower():
        return True
    if app["type"] == "packaged" or not win["path"]:
        return False
    exe, path = _same(app["exe"]), _same(win["path"])
    args = app.get("args", "")
    if exe == path:
        # "browser.exe --app-id=..." is its own app, not every window of that browser.
        return "--app" not in args
    starter = re.search(r"--processStart[ =]\"?([^\" ]+\.exe)", args, re.I)
    if starter:  # Squirrel-style updaters start the real program from a versioned folder
        return path.startswith(os.path.dirname(exe) + os.sep) and os.path.basename(path) == starter.group(1).lower()
    return False


def _brief(win: dict[str, Any]) -> dict[str, Any]:
    out = {"hwnd": win["hwnd"], "title": wb._truncate(win["title"], 80), "pid": win["pid"], "process": win["process"]}
    if wa.is_minimized(win["hwnd"]):
        out["minimized"] = True
    return out


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def score(app: dict[str, Any], query: str) -> float:
    q = _norm(query)
    if not q:
        return 1.0
    q = _norm(re.sub(r"\b(the|app|application|program|window)\b", " ", q)) or q
    name = _norm(app["name"])
    stem = _norm(Path(app["exe"]).stem) if app["exe"] else ""
    package = _norm(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", app["aumid"].split("_")[0].split(".")[-1])) if app["type"] == "packaged" else ""
    if q == name:
        return 100.0
    if q in app.get("aliases", ()):
        return 95.0
    if q in (stem, package):
        return 90.0
    words, tokens = name.split(), q.split()
    if name.startswith(q):
        return 82.0
    if all(any(w.startswith(t) for w in words) for t in tokens):
        return 72.0
    if q in name:
        return 55.0
    if len(q) >= 3 and (q in stem or q in package):
        return 45.0
    ratio = max(difflib.SequenceMatcher(None, q, c).ratio() for c in [name, stem or name, *words])
    return 40.0 * ratio if ratio >= 0.78 and len(q) >= 4 else 0.0


def _with_windows(refresh: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    apps, problems = catalog(refresh)
    wins = running_windows()
    used: set[int] = set()
    out = []
    for app in apps:
        mine = [w for w in wins if _belongs(app, w)]
        used.update(w["hwnd"] for w in mine)
        out.append({**app, "windows": mine})
    others: dict[str, dict[str, Any]] = {}
    for w in wins:
        if w["hwnd"] in used:
            continue
        key = w["aumid"] or w["path"] or w["process"]
        name = Path(w["process"]).stem or w["title"]
        entry = others.setdefault(
            key,
            {"name": name, "type": "running", "aumid": w["aumid"], "exe": w["path"], "args": "", "aliases": [], "windows": [],
             "source": "running", "id": _app_id(name, "running|" + key.lower())},
        )  # fmt: skip
        entry["windows"].append(w)
    return out + list(others.values()), problems


def _public(app: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"id": app["id"], "name": app["name"], "type": app["type"], "running": bool(app["windows"])}
    if app["windows"]:
        out["windows"] = [_brief(w) for w in app["windows"][:3]]
        if len(app["windows"]) > 3:
            out["more_windows"] = len(app["windows"]) - 3
    reason = launch_block_reason(app)
    if reason:
        out["launchable"], out["reason"] = False, reason
    return out


def _ranked(query: str, apps: list[dict[str, Any]]) -> list[tuple[float, dict[str, Any]]]:
    query = re.sub(r"\.exe$", "", (query or "").strip(), flags=re.I)  # calc.exe means calc
    scored = [(score(a, query), a) for a in apps]
    if query:
        for i, (s, a) in enumerate(scored):  # a window title also identifies a running app
            if s < 50 and any(_norm(query) in _norm(w["title"]) for w in a["windows"]):
                scored[i] = (50.0, a)
    hits = [x for x in scored if x[0] > 0]
    hits.sort(key=lambda x: (-x[0], not x[1]["windows"], launch_block_reason(x[1]) is not None, len(x[1]["name"]), _norm(x[1]["name"]), x[1]["id"]))
    return hits


def find_apps(query: str = "", *, offset: int = 0, limit: int = 10, running_only: bool = False, refresh: bool = False) -> dict[str, Any]:
    apps, problems = _with_windows(refresh)
    hits = [a for _, a in _ranked(query, apps) if a["windows"] or not running_only]
    start, count = max(0, int(offset)), int(wb.clamp(limit, 1, 50))
    out: dict[str, Any] = {"total": len(hits), "apps": [_public(a) for a in hits[start : start + count]]}
    if start + count < len(hits):
        out["next_offset"] = start + count
    if problems:
        out["incomplete_sources"] = problems
    if not hits:
        out["next"] = "Try another name or refresh=true. Portable apps must be listed by the user in computer-apps.json."
    return out


def _resolve(ref: str) -> dict[str, Any]:
    ref = (ref or "").strip()
    if not ref:
        raise ToolError("invalid_argument", "Give the app id or name.")
    apps, _ = _with_windows()
    for app in apps:
        if app["id"] == ref:
            return app
    if re.search(r'[\\/:*?"<>|]|\.exe\s', ref) or "~" in ref:
        raise ToolError("app_not_found", "Only an id or name from computer_find_apps can be launched, not a path or command.")
    hits = _ranked(ref, apps)
    if not hits or hits[0][0] < 70:
        raise ToolError("app_not_found", f"No installed app clearly matches {ref!r}.", candidates=[_public(a) for _, a in hits[:4]] or None)
    best = hits[0][0]
    top = [a for s, a in hits if s == best]
    if len(top) > 1 and len([a for a in top if launch_block_reason(a) is None]) == 1:
        top = [a for a in top if launch_block_reason(a) is None]
    if len(top) > 1 or (best < 90 and len([1 for s, _ in hits if s >= 70]) > 1):
        raise ToolError("target_ambiguous", f"Several apps match {ref!r}.", candidates=[_public(a) for s, a in hits[:5] if s >= 55])
    return top[0]


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------


def _user_environment() -> Any:
    """A fresh user environment, so nothing from this server's own environment leaks."""
    import win32api
    import win32profile
    import win32security

    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY | win32security.TOKEN_DUPLICATE)
    try:
        return win32profile.CreateEnvironmentBlock(token, False)
    finally:
        token.Close()


def _start_exe(app: dict[str, Any], show: bool) -> int:
    import pywintypes
    import win32process

    exe = app["exe"]
    si = win32process.STARTUPINFO()
    si.dwFlags = 1  # STARTF_USESHOWWINDOW
    si.wShowWindow = 1 if show else 4  # SW_SHOWNORMAL / SW_SHOWNOACTIVATE
    # The arguments come only from the installed shortcut, never from the caller.
    cmd = f'"{exe}" {app["args"]}'.rstrip()
    cwd = app.get("cwd") if app.get("cwd") and os.path.isdir(app["cwd"]) else os.path.dirname(exe)
    env = _user_environment()
    for flags in (0x01000000, 0):  # leave this server's job if allowed, so the app outlives it
        try:
            hp, ht, pid, _ = win32process.CreateProcess(exe, cmd, None, None, False, flags | 0x400, env, cwd, si)
            ht.Close()
            hp.Close()
            return pid
        except pywintypes.error as exc:
            if exc.winerror == 5 and flags:
                continue
            if exc.winerror == 740:
                raise ToolError("permission_denied", f"{app['name']} needs administrator rights.",
                                next_step="Ask the user to start it. Do not try another way.") from exc  # fmt: skip
            raise ToolError("launch_failed", f"Windows could not start {app['name']}: {exc.strerror}") from exc
    raise ToolError("launch_failed", f"Windows could not start {app['name']}.")


def _activate_package(aumid: str) -> int:
    def work() -> int:
        import pywintypes

        class GUID(ctypes.Structure):
            _fields_ = [("raw", ctypes.c_ubyte * 16)]

            def __init__(self, text: str) -> None:
                super().__init__((ctypes.c_ubyte * 16)(*bytes(memoryview(pywintypes.IID(text)))))

        ole32 = ctypes.WinDLL("ole32")
        clsid, iid = GUID("{45BA127D-10A8-46EA-8AB7-56EA9078943C}"), GUID("{2E941141-7F97-4756-BA1D-9DECDE894A3D}")
        mgr = ctypes.c_void_p()
        ole32.CoCreateInstance.restype = ctypes.c_long
        hr = ole32.CoCreateInstance(ctypes.byref(clsid), None, 4, ctypes.byref(iid), ctypes.byref(mgr))
        if hr < 0:
            raise ToolError("launch_failed", f"App activation is unavailable ({hr & 0xFFFFFFFF:#x}).")
        vtbl = ctypes.cast(mgr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        try:
            pid = wintypes.DWORD()
            activate = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.DWORD))(vtbl[3])
            hr = activate(mgr, aumid, None, 0, ctypes.byref(pid))
            if hr < 0:
                raise ToolError("launch_failed", f"Windows could not start this app ({hr & 0xFFFFFFFF:#x}).")
            return pid.value
        finally:
            ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])(mgr)

    return _sta(work, 12.0)


def _child_pids(root: int) -> set[int]:
    """root and every process started below it."""

    class ENTRY(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("pid", wintypes.DWORD), ("heap", ctypes.c_size_t),
            ("module", wintypes.DWORD), ("threads", wintypes.DWORD), ("parent", wintypes.DWORD), ("pri", ctypes.c_long),
            ("flags", wintypes.DWORD), ("exe", ctypes.c_wchar * 260),
        ]  # fmt: skip

    k = ctypes.WinDLL("kernel32")
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ENTRY)]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    snap = k.CreateToolhelp32Snapshot(2, 0)
    pairs = []
    e = ENTRY(dwSize=ctypes.sizeof(ENTRY))
    ok = k.Process32FirstW(snap, ctypes.byref(e))
    while ok:
        pairs.append((e.pid, e.parent))
        ok = k.Process32NextW(snap, ctypes.byref(e))
    k.CloseHandle(snap)
    found = {root}
    for _ in range(6):
        more = {p for p, parent in pairs if parent in found} - found
        if not more:
            break
        found |= more
    return found


def window_kind(win: dict[str, Any]) -> str:
    """main, dialog, interim (splash screen, updater) or maybe_interim (a normal frame with such a title)."""
    hwnd = win["hwnd"]
    style = wa.style(hwnd)
    framed = style & wa.WS_CAPTION == wa.WS_CAPTION or style & wa.WS_THICKFRAME
    rect = wa.window_rect(hwnd)
    if _INTERIM_TITLE.search(win["title"]):
        return "maybe_interim" if framed else "interim"
    if not framed and rect["width"] < 720 and rect["height"] < 520:
        return "interim"
    return "dialog" if win["class"] == "#32770" else "main"


def launch(ref: str, *, new_instance: bool = False, focus: bool = False, timeout: float = 15.0) -> dict[str, Any]:
    wb.check_emergency_stop()
    wb.check_failsafe()
    app = _resolve(ref)
    base = {"app": app["id"], "name": app["name"]}

    def finish(status: str, win: dict[str, Any], **extra: Any) -> dict[str, Any]:
        out = {"ok": True, "status": status, **base, "window": _brief(win), **extra}
        if focus:
            wb.check_emergency_stop()
            try:
                wb.focus_window(hwnd=win["hwnd"])
            except Exception as exc:
                out["focus_error"] = str(exc)
        out["foreground"] = wa.foreground() == win["hwnd"]
        return out

    if app["windows"] and not new_instance:
        extra = {"other_windows": [_brief(w) for w in app["windows"][1:4]]} if len(app["windows"]) > 1 else {}
        return finish("already_running", app["windows"][0], **extra)
    reason = _deep_block_reason(app)
    if reason:
        raise ToolError("permission_denied", f"{app['name']} cannot be launched: {reason}.",
                        next_step="Ask the user to open it if they want it. Do not try another way.")  # fmt: skip

    wait_s = wb.clamp(timeout, 2.0, 40.0)
    before = {w["hwnd"] for w in running_windows()}
    wb.check_emergency_stop()
    wb.check_failsafe()
    pid = _activate_package(app["aumid"]) if app["type"] == "packaged" else _start_exe(app, focus)
    started = time.monotonic()
    stable: dict[int, float] = {}  # hwnd -> when it first looked usable
    interim: dict[str, Any] | None = None
    while True:
        wb.check_emergency_stop()
        wins = running_windows()
        pids = _child_pids(pid)
        mine = [w for w in wins if w["pid"] in pids or _belongs(app, w)]
        fresh = [w for w in mine if w["hwnd"] not in before]
        for w in fresh:
            kind = window_kind(w)
            if kind == "interim" or wa.is_hung(w["hwnd"]):
                interim = w
                stable.pop(w["hwnd"], None)
                continue
            seen_at = stable.setdefault(w["hwnd"], time.monotonic())
            if time.monotonic() - seen_at >= (4.0 if kind == "maybe_interim" else 0.5):
                extra = {"kind": kind} if kind != "main" else {}
                return finish("launched", w, waited_seconds=round(time.monotonic() - started, 1), **extra)
        elapsed = time.monotonic() - started
        running = _running_pids()
        alive = pid in running
        # Single-instance apps hand over to the window that was already open.
        if not alive and not fresh and mine and elapsed > 2.0:
            return finish("existing_instance", mine[0], note="The app reused its existing window.")
        if elapsed > wait_s or (elapsed > 5.0 and app["type"] != "packaged" and not fresh and not pids & running):
            break  # out of time, or everything that was started has already exited
        time.sleep(0.25)
    out = {"ok": False, "status": "started_no_window", **base, "pid": pid, "process_running": alive, "waited_seconds": round(elapsed, 1),
           "next": "It was started once. Do not launch it again. Use computer_wait until=window, or check computer_find_apps."}  # fmt: skip
    if not pids & running and app["type"] != "packaged":
        out.update(status="exited_no_window", next="The program ended without showing a window. Tell the user. Do not launch it repeatedly.")
    if interim and wa.is_window(interim["hwnd"]):
        out.update(status="still_starting", window=_brief(interim), note="Only a splash screen or updater window has appeared.")
    return out


def _running_pids() -> set[int]:
    arr = (wintypes.DWORD * 8192)()
    needed = wintypes.DWORD()
    ctypes.WinDLL("psapi").EnumProcesses(arr, ctypes.sizeof(arr), ctypes.byref(needed))
    return set(arr[: needed.value // 4])
