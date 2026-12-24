"""Shared/exclusive advisory locks on an open file, on POSIX and Windows.

The OS drops the lock when the descriptor closes or the process dies, so a crash
never leaves one behind.
"""

from __future__ import annotations

import os

if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _LOCKFILE_FAIL_IMMEDIATELY = 0x1
    _LOCKFILE_EXCLUSIVE_LOCK = 0x2
    _ERROR_LOCK_VIOLATION = 33

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.LockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_Overlapped),
    ]
    _kernel32.LockFileEx.restype = wintypes.BOOL

    # msvcrt.locking has no shared mode, hence LockFileEx.
    def _lock(fd: int, flags: int) -> None:
        handle = msvcrt.get_osfhandle(fd)
        if _kernel32.LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(_Overlapped())):
            return
        error_code = ctypes.get_last_error()
        if error_code == _ERROR_LOCK_VIOLATION:
            raise BlockingIOError(error_code, "file is locked by another process")
        raise ctypes.WinError(error_code)

    def lock_shared(fd: int) -> None:
        """Block until a shared lock is held."""
        _lock(fd, 0)

    def try_lock_exclusive(fd: int) -> None:
        """Take an exclusive lock or raise ``BlockingIOError`` at once."""
        _lock(fd, _LOCKFILE_EXCLUSIVE_LOCK | _LOCKFILE_FAIL_IMMEDIATELY)

else:
    import fcntl

    def lock_shared(fd: int) -> None:
        """Block until a shared lock is held."""
        fcntl.flock(fd, fcntl.LOCK_SH)

    def try_lock_exclusive(fd: int) -> None:
        """Take an exclusive lock or raise ``BlockingIOError`` at once."""
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
