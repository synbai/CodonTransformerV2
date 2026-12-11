"""Process-local Windows runtime preparation, deferred until CT2 is requested.

Some Python distributions include an older C++ runtime beside python.exe.
Preloading the system copy avoids that conflict without changing any files.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import threading


_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800
_RUNTIME_NAMES = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")
_RUNTIME_HANDLES = {}
_RUNTIME_LOCK = threading.Lock()
_RUNTIME_RECOVERY = (
    "Install or repair the Microsoft Visual C++ x64 Redistributable, "
    "then restart CodonTransformer Robot. No DLL files were copied or replaced."
)


def system_directory():
    """Obtain the trusted system directory from Windows, never from PATH."""
    if sys.platform != "win32":
        raise RuntimeError("The Windows system directory is available only on Windows.")
    kernel32 = ctypes.WinDLL("kernel32.dll", winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32,
                            use_last_error=True)
    get_directory = kernel32.GetSystemDirectoryW
    get_directory.argtypes = (ctypes.POINTER(ctypes.c_wchar), ctypes.c_uint)
    get_directory.restype = ctypes.c_uint
    buffer = ctypes.create_unicode_buffer(32768)
    count = get_directory(buffer, len(buffer))
    if not count:
        raise ctypes.WinError(ctypes.get_last_error())
    if count >= len(buffer):
        raise RuntimeError("Windows returned an unexpectedly long system directory.")
    directory = Path(buffer.value)
    if not directory.is_absolute():
        raise RuntimeError("Windows did not return an absolute system directory.")
    return directory


def preload_windows_runtime():
    """Load the genuine system C++ runtime once; do nothing outside Windows.

    Handles are retained for the process lifetime, including after a partial
    failure. A later call retries the remaining DLLs without reloading them.
    """
    if sys.platform != "win32":
        return
    with _RUNTIME_LOCK:
        if all(name in _RUNTIME_HANDLES for name in _RUNTIME_NAMES):
            return
        try:
            directory = system_directory()
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"CT2 could not locate the Windows system runtime: {exc}. {_RUNTIME_RECOVERY}"
            ) from exc
        for name in _RUNTIME_NAMES:
            if name in _RUNTIME_HANDLES:
                continue
            path = directory / name
            if not path.is_file():
                raise RuntimeError(
                    f"CT2 cannot find the Windows system runtime DLL {path}. {_RUNTIME_RECOVERY}"
                )
            try:
                handle = ctypes.WinDLL(str(path), winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32,
                                       use_last_error=True)
            except OSError as exc:
                raise RuntimeError(
                    f"CT2 could not load the Windows system runtime DLL {path}: {exc}. "
                    + _RUNTIME_RECOVERY
                ) from exc
            _RUNTIME_HANDLES[name] = handle
